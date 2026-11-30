"""
Fused gather + dequantize for the MHATokenToKVPoolINT4New row layout.

Reads `num_out_tokens` packed-int4 rows from a per-layer K or V buffer at
slot ids `kv_indices` and writes a contiguous bf16/fp16 tensor of shape
`(num_out_tokens, num_kv_heads, head_dim)`.

Row layout (per (token, kv_head)) — see
`KVINT4QuantizeUtil.batched_quantize_fp16_packed`:

    [pack_g0(16B) | pack_g1(16B) | ... | pack_g{G-1}(16B) |
     (scale_fp16, zp_fp16)_g0(4B) | ... | (scale, zp)_g{G-1}(4B)]

where G = head_dim / group_size and each `pack_gN` packs 32 INT4 values
into 16 uint8 nibble pairs (low nibble = elem[2i], high nibble = elem[2i+1]).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_dequant_int4_packed_fp16_kernel(
    kv_indices_ptr,         # *i64,  shape (num_out_tokens,)
    src_buf_ptr,            # *u8,   shape (pool_size, num_kv_heads, row_bytes)
    src_buf_i32_ptr,        # *i32,  view of src_buf, last dim = row_bytes // 4
    out_ptr,                # *out_dtype, shape (num_out_tokens, num_kv_heads, head_dim)
    num_out_tokens: tl.int32,
    src_stride_bs,
    src_stride_h,
    src_stride_bs_i32,
    src_stride_h_i32,
    out_stride_bs,
    out_stride_h,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PACK_BYTES: tl.constexpr,    # NUM_GROUPS * (GROUP_SIZE // 2) — first half of row
    HALF_HEAD: tl.constexpr,     # HEAD_DIM // 2
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < num_out_tokens

    # Slot ids for this tile of output tokens.
    slot_ids = tl.load(kv_indices_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)

    # ---- Load packed nibbles: BLOCK_N rows of HALF_HEAD bytes each. ----
    offs_pack = tl.arange(0, HALF_HEAD)  # 0..63 for head_dim=128
    pack_off = (
        slot_ids[:, None] * src_stride_bs
        + pid_h * src_stride_h
        + offs_pack[None, :]
    )
    packed = tl.load(
        src_buf_ptr + pack_off,
        mask=mask_n[:, None],
        other=tl.zeros((), dtype=tl.uint8),
    )  # (BLOCK_N, HALF_HEAD) uint8

    # ---- Load scale/zp: NUM_GROUPS int32 per row, each (scale_fp16 | zp_fp16). ----
    offs_szp = tl.arange(0, NUM_GROUPS)
    szp_off = (
        slot_ids[:, None] * src_stride_bs_i32
        + pid_h * src_stride_h_i32
        + (PACK_BYTES // 4)
        + offs_szp[None, :]
    )
    scale_zp = tl.load(
        src_buf_i32_ptr + szp_off,
        mask=mask_n[:, None],
        other=0,
    )  # (BLOCK_N, NUM_GROUPS) int32

    scale = (scale_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    zp = ((scale_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)

    # ---- Dequant low and high nibbles separately, then interleave. ----
    low = (packed & 0xF).to(tl.float16)
    high = ((packed >> 4) & 0xF).to(tl.float16)

    # Broadcast scale/zp from (BLOCK_N, NUM_GROUPS) to (BLOCK_N, HALF_HEAD).
    # Each group of 16 packed bytes shares one (scale, zp).
    scale_b = tl.reshape(scale, [BLOCK_N, NUM_GROUPS, 1])
    scale_b = tl.broadcast_to(scale_b, [BLOCK_N, NUM_GROUPS, GROUP_SIZE // 2])
    scale_b = tl.reshape(scale_b, [BLOCK_N, HALF_HEAD])

    zp_b = tl.reshape(zp, [BLOCK_N, NUM_GROUPS, 1])
    zp_b = tl.broadcast_to(zp_b, [BLOCK_N, NUM_GROUPS, GROUP_SIZE // 2])
    zp_b = tl.reshape(zp_b, [BLOCK_N, HALF_HEAD])

    low_dq = low * scale_b + zp_b
    high_dq = high * scale_b + zp_b

    # Interleave low and high to recover the original head_dim ordering:
    # within each group, the byte at position i contains
    #   low_nibble = elem[2*i], high_nibble = elem[2*i+1]
    # so the dequanted output at position 2k uses low[k], at 2k+1 uses high[k].
    deq = tl.interleave(low_dq, high_dq)  # (BLOCK_N, HEAD_DIM) fp16

    # ---- Store. ----
    offs_d = tl.arange(0, HEAD_DIM)
    out_off = (
        offs_n[:, None] * out_stride_bs
        + pid_h * out_stride_h
        + offs_d[None, :]
    )
    tl.store(
        out_ptr + out_off,
        deq.to(out_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )


def gather_dequant_int4_packed_fp16(
    src_buffer: torch.Tensor,
    kv_indices: torch.Tensor,
    head_dim: int,
    group_size: int = 32,
    out_dtype: torch.dtype = torch.bfloat16,
    block_n: int = 64,
) -> torch.Tensor:
    """
    Gather + dequant `kv_indices` rows from `src_buffer` into a contiguous
    bf16/fp16 tensor.

    Args:
        src_buffer: (pool_size, num_kv_heads, row_bytes) uint8.
        kv_indices: (num_out_tokens,) int64 — slot ids in the pool.
        head_dim, group_size: matching the layout used by
            `MHATokenToKVPoolINT4New`.
        out_dtype: target dtype for the dequanted tensor.

    Returns:
        Tensor of shape (num_out_tokens, num_kv_heads, head_dim) in
        `out_dtype`, contiguous on the last two dims.
    """
    assert src_buffer.dtype == torch.uint8
    assert kv_indices.dtype in (torch.int64, torch.int32)
    if kv_indices.dtype != torch.int64:
        kv_indices = kv_indices.to(torch.int64)

    pool_size, num_kv_heads, row_bytes = src_buffer.shape
    num_groups = head_dim // group_size
    pack_bytes = num_groups * (group_size // 2)
    expected_row_bytes = num_groups * (group_size // 2 + 4)
    assert row_bytes == expected_row_bytes, (
        f"row_bytes mismatch: got {row_bytes}, expected {expected_row_bytes}"
    )

    num_out_tokens = kv_indices.shape[0]
    out = torch.empty(
        (num_out_tokens, num_kv_heads, head_dim),
        dtype=out_dtype,
        device=src_buffer.device,
    )

    src_buf_i32 = src_buffer.view(torch.int32)
    grid = (triton.cdiv(num_out_tokens, block_n), num_kv_heads)

    _gather_dequant_int4_packed_fp16_kernel[grid](
        kv_indices,
        src_buffer,
        src_buf_i32,
        out,
        num_out_tokens,
        src_buffer.stride(0),
        src_buffer.stride(1),
        src_buf_i32.stride(0),
        src_buf_i32.stride(1),
        out.stride(0),
        out.stride(1),
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        NUM_GROUPS=num_groups,
        PACK_BYTES=pack_bytes,
        HALF_HEAD=head_dim // 2,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
