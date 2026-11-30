"""
Fused gather + dequant for the MixedBitwidthKVPool layout.

The mixed-bitwidth pool stores prefix tokens in two sub-pools:

  * INT2 sub-pool — `MHATokenToKVPoolINT2` with `per_channel_keys=True`.
      - K layout: packed uint8 buffer of shape
        (num_pages, n_kv_heads, head_dim // 4, page_size) (transposed per-page)
        and an int32 scale/zp buffer of shape (num_pages, n_kv_heads, head_dim).
        Each page (32 tokens) shares one (scale_fp16, zp_fp16) per channel.
      - V layout: packed uint8 buffer of shape (m, n_kv_heads, head_dim // 4)
        and an int32 scale/zp buffer of shape (m, n_kv_heads, head_dim // group_size).
        Each (token, group) carries its own (scale_fp16, zp_fp16).

  * INT4 sub-pool — `MHATokenToKVPoolINT4`.
      - K and V both use packed uint8 buffers of shape
        (m, n_kv_heads, head_dim // 2) and per-token int32 scale/zp buffers
        of shape (m, n_kv_heads, head_dim // group_size).

For the hybrid prefill path we materialize a single contiguous bf16/fp16
``(num_prefix_tokens, n_kv_heads, head_dim)`` K (and V) tensor where each row
corresponds to one entry in the per-request `kv_indices` slice. The layout
matches what FlashInfer's ragged prefill wrapper expects.

`kv_indices` is split per-request as ``[int2 slots, int4 slots]`` (the parent
mixed-bw backend reorders it via `_partition_kv_indices_by_bitwidth`). Each of
this module's two kernels reads the full `kv_indices` directly and self-filters
to its own bitwidth (slot < virt_offset → INT2, else INT4), writing each token
to output row == its position in `kv_indices`. No precomputed slot/out_pos
routing lists are needed, so the caller requires no nonzero() sync to size the
launch grid (it launches over the full prefix; off-bitwidth blocks early-out).

The dequant logic mirrors the kernels in `decode_attention_mixed_bw.py` so the
prefill path stays bit-exact with the mixed-bw decode kernel on shared inputs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_dequant_int2_kv_kernel(
    KV_Indices_ptr,      # *i64,  shape (num_prefix,) — full partitioned kv_indices
    K2_Buffer_ptr,
    K2_ScaleZp_ptr,
    V2_Buffer_ptr,
    V2_ScaleZp_ptr,
    K_out_ptr,
    V_out_ptr,
    L: tl.int32,         # num_prefix
    VIRT_OFFSET: tl.int64,
    stride_k2_page, stride_k2_h,
    stride_k2sz_pg, stride_k2sz_h,
    stride_v2_bs, stride_v2_h,
    stride_v2sz_bs, stride_v2sz_h,
    stride_kout_bs, stride_kout_h,
    stride_vout_bs, stride_vout_h,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    QUARTER_D: tl.constexpr,
    NUM_GROUPS_V: tl.constexpr,
    GROUP_HALF_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Self-filtering INT2 gather: reads kv_indices directly, processes only the
    lanes whose slot is in the INT2 range (slot < VIRT_OFFSET), and writes to
    output row == global token index. No precomputed slot/out_pos lists, so the
    caller needs no nonzero() sync to size the grid."""
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_range = offs_n < L
    slot_raw = tl.load(KV_Indices_ptr + offs_n, mask=in_range, other=0).to(tl.int64)
    # INT2 slots live below the virtual offset; everything else is INT4 and is
    # handled by the INT4 kernel. mask_n is the per-lane work predicate used by
    # every load/store below.
    mask_n = in_range & (slot_raw < VIRT_OFFSET)
    if tl.sum(mask_n.to(tl.int32)) == 0:
        return  # whole block is INT4 (or out of range) → nothing to do
    slot = tl.where(mask_n, slot_raw, 0)  # clamp so masked lanes form no wild addr
    out_pos = offs_n.to(tl.int64)         # output row IS the kv_indices position

    page_id = slot // PAGE_SIZE
    intra_page = (slot % PAGE_SIZE).to(tl.int32)

    offs_pack = tl.arange(0, QUARTER_D)
    offs_k2 = (
        page_id[:, None] * stride_k2_page
        + pid_h * stride_k2_h
        + offs_pack[None, :] * PAGE_SIZE
        + intra_page[:, None]
    )
    k2_packed = tl.load(
        K2_Buffer_ptr + offs_k2,
        mask=mask_n[:, None],
        other=tl.zeros((), dtype=tl.uint8),
    )

    k0 = (k2_packed & 0x03).to(tl.float16)
    k1 = ((k2_packed >> 2) & 0x03).to(tl.float16)
    k2v = ((k2_packed >> 4) & 0x03).to(tl.float16)
    k3 = ((k2_packed >> 6) & 0x03).to(tl.float16)

    offs_quarter = tl.arange(0, QUARTER_D)
    k2sz_base = page_id[:, None] * stride_k2sz_pg + pid_h * stride_k2sz_h
    k_sc_zp_0 = tl.load(K2_ScaleZp_ptr + k2sz_base + 0 * QUARTER_D + offs_quarter[None, :], mask=mask_n[:, None], other=0)
    k_sc_zp_1 = tl.load(K2_ScaleZp_ptr + k2sz_base + 1 * QUARTER_D + offs_quarter[None, :], mask=mask_n[:, None], other=0)
    k_sc_zp_2 = tl.load(K2_ScaleZp_ptr + k2sz_base + 2 * QUARTER_D + offs_quarter[None, :], mask=mask_n[:, None], other=0)
    k_sc_zp_3 = tl.load(K2_ScaleZp_ptr + k2sz_base + 3 * QUARTER_D + offs_quarter[None, :], mask=mask_n[:, None], other=0)
    k_s0 = (k_sc_zp_0 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_z0 = ((k_sc_zp_0 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_s1 = (k_sc_zp_1 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_z1 = ((k_sc_zp_1 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_s2 = (k_sc_zp_2 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_z2 = ((k_sc_zp_2 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_s3 = (k_sc_zp_3 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_z3 = ((k_sc_zp_3 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)

    k0_dq = k0 * k_s0 + k_z0
    k1_dq = k1 * k_s1 + k_z1
    k2_dq = k2v * k_s2 + k_z2
    k3_dq = k3 * k_s3 + k_z3
    k_even = tl.interleave(k0_dq, k2_dq)
    k_odd = tl.interleave(k1_dq, k3_dq)
    k_dequant = tl.interleave(k_even, k_odd)

    offs_d = tl.arange(0, HEAD_DIM)
    offs_k_out = (
        out_pos[:, None] * stride_kout_bs
        + pid_h * stride_kout_h
        + offs_d[None, :]
    )
    tl.store(
        K_out_ptr + offs_k_out,
        k_dequant.to(K_out_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )

    offs_v2 = (
        slot[:, None] * stride_v2_bs
        + pid_h * stride_v2_h
        + offs_pack[None, :]
    )
    v2_packed = tl.load(
        V2_Buffer_ptr + offs_v2,
        mask=mask_n[:, None],
        other=tl.zeros((), dtype=tl.uint8),
    )

    offs_groups_v = tl.arange(0, NUM_GROUPS_V)
    offs_v2sz = (
        slot[:, None] * stride_v2sz_bs
        + pid_h * stride_v2sz_h
        + offs_groups_v[None, :]
    )
    v_sc_zp = tl.load(
        V2_ScaleZp_ptr + offs_v2sz, mask=mask_n[:, None], other=0
    )
    v_scale = (v_sc_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    v_zp = ((v_sc_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)

    v0 = (v2_packed & 0x03).to(tl.float16)
    v1 = ((v2_packed >> 2) & 0x03).to(tl.float16)
    v2v = ((v2_packed >> 4) & 0x03).to(tl.float16)
    v3 = ((v2_packed >> 6) & 0x03).to(tl.float16)
    v_low = tl.interleave(v0, v2v)
    v_high = tl.interleave(v1, v3)

    v_s = tl.reshape(
        tl.broadcast_to(
            tl.reshape(v_scale, [BLOCK_N, NUM_GROUPS_V, 1]),
            [BLOCK_N, NUM_GROUPS_V, GROUP_HALF_V],
        ),
        [BLOCK_N, HALF_D],
    )
    v_z = tl.reshape(
        tl.broadcast_to(
            tl.reshape(v_zp, [BLOCK_N, NUM_GROUPS_V, 1]),
            [BLOCK_N, NUM_GROUPS_V, GROUP_HALF_V],
        ),
        [BLOCK_N, HALF_D],
    )
    v_low_dq = v_low * v_s + v_z
    v_high_dq = v_high * v_s + v_z
    v_dequant = tl.interleave(v_low_dq, v_high_dq)

    offs_v_out = (
        out_pos[:, None] * stride_vout_bs
        + pid_h * stride_vout_h
        + offs_d[None, :]
    )
    tl.store(
        V_out_ptr + offs_v_out,
        v_dequant.to(V_out_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )


@triton.jit
def _gather_dequant_int4_kv_kernel(
    KV_Indices_ptr,      # *i64,  shape (num_prefix,) — full partitioned kv_indices
    K4_Buffer_ptr,
    K4_ScaleZp_ptr,
    V4_Buffer_ptr,
    V4_ScaleZp_ptr,
    K_out_ptr,
    V_out_ptr,
    L: tl.int32,         # num_prefix
    VIRT_OFFSET: tl.int64,
    stride_k4_bs, stride_k4_h,
    stride_k4sz_bs, stride_k4sz_h,
    stride_v4_bs, stride_v4_h,
    stride_v4sz_bs, stride_v4sz_h,
    stride_kout_bs, stride_kout_h,
    stride_vout_bs, stride_vout_h,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUP_HALF: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Self-filtering INT4 gather: mirror of the INT2 full kernel for the INT4
    range (slot >= VIRT_OFFSET); physical slot is slot_raw - VIRT_OFFSET."""
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_range = offs_n < L
    slot_raw = tl.load(KV_Indices_ptr + offs_n, mask=in_range, other=0).to(tl.int64)
    mask_n = in_range & (slot_raw >= VIRT_OFFSET)
    if tl.sum(mask_n.to(tl.int32)) == 0:
        return  # whole block is INT2 (or out of range) → nothing to do
    slot = tl.where(mask_n, slot_raw - VIRT_OFFSET, 0)
    out_pos = offs_n.to(tl.int64)

    offs_pack = tl.arange(0, HALF_D)
    offs_groups = tl.arange(0, NUM_GROUPS)
    offs_d = tl.arange(0, HEAD_DIM)

    offs_k4 = (
        slot[:, None] * stride_k4_bs
        + pid_h * stride_k4_h
        + offs_pack[None, :]
    )
    k4_packed = tl.load(
        K4_Buffer_ptr + offs_k4,
        mask=mask_n[:, None],
        other=tl.zeros((), dtype=tl.uint8),
    )

    offs_k4sz = (
        slot[:, None] * stride_k4sz_bs
        + pid_h * stride_k4sz_h
        + offs_groups[None, :]
    )
    k_sc_zp = tl.load(
        K4_ScaleZp_ptr + offs_k4sz, mask=mask_n[:, None], other=0
    )
    k_scale = (k_sc_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    k_zp = ((k_sc_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)

    k_low = (k4_packed & 0xF).to(tl.float16)
    k_high = ((k4_packed >> 4) & 0xF).to(tl.float16)

    k_s = tl.reshape(
        tl.broadcast_to(
            tl.reshape(k_scale, [BLOCK_N, NUM_GROUPS, 1]),
            [BLOCK_N, NUM_GROUPS, GROUP_HALF],
        ),
        [BLOCK_N, HALF_D],
    )
    k_z = tl.reshape(
        tl.broadcast_to(
            tl.reshape(k_zp, [BLOCK_N, NUM_GROUPS, 1]),
            [BLOCK_N, NUM_GROUPS, GROUP_HALF],
        ),
        [BLOCK_N, HALF_D],
    )
    k_low_dq = k_low * k_s + k_z
    k_high_dq = k_high * k_s + k_z
    k_dequant = tl.interleave(k_low_dq, k_high_dq)

    offs_k_out = (
        out_pos[:, None] * stride_kout_bs
        + pid_h * stride_kout_h
        + offs_d[None, :]
    )
    tl.store(
        K_out_ptr + offs_k_out,
        k_dequant.to(K_out_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )

    offs_v4 = (
        slot[:, None] * stride_v4_bs
        + pid_h * stride_v4_h
        + offs_pack[None, :]
    )
    v4_packed = tl.load(
        V4_Buffer_ptr + offs_v4,
        mask=mask_n[:, None],
        other=tl.zeros((), dtype=tl.uint8),
    )

    offs_v4sz = (
        slot[:, None] * stride_v4sz_bs
        + pid_h * stride_v4sz_h
        + offs_groups[None, :]
    )
    v_sc_zp = tl.load(
        V4_ScaleZp_ptr + offs_v4sz, mask=mask_n[:, None], other=0
    )
    v_scale = (v_sc_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    v_zp = ((v_sc_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)

    v_low = (v4_packed & 0xF).to(tl.float16)
    v_high = ((v4_packed >> 4) & 0xF).to(tl.float16)

    v_s = tl.reshape(
        tl.broadcast_to(
            tl.reshape(v_scale, [BLOCK_N, NUM_GROUPS, 1]),
            [BLOCK_N, NUM_GROUPS, GROUP_HALF],
        ),
        [BLOCK_N, HALF_D],
    )
    v_z = tl.reshape(
        tl.broadcast_to(
            tl.reshape(v_zp, [BLOCK_N, NUM_GROUPS, 1]),
            [BLOCK_N, NUM_GROUPS, GROUP_HALF],
        ),
        [BLOCK_N, HALF_D],
    )
    v_low_dq = v_low * v_s + v_z
    v_high_dq = v_high * v_s + v_z
    v_dequant = tl.interleave(v_low_dq, v_high_dq)

    offs_v_out = (
        out_pos[:, None] * stride_vout_bs
        + pid_h * stride_vout_h
        + offs_d[None, :]
    )
    tl.store(
        V_out_ptr + offs_v_out,
        v_dequant.to(V_out_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )


def _ensure_int64(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.int64 else x.to(torch.int64)


def gather_dequant_int2_kv(
    kv_indices: torch.Tensor,
    virt_offset: int,
    num_prefix: int,
    k2_buffer: torch.Tensor,
    k2_scale_zp: torch.Tensor,
    v2_buffer: torch.Tensor,
    v2_scale_zp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    page_size: int,
    head_dim: int,
    quant_group_size: int = 32,
    block_n: int = 32,
):
    """Gather + dequant the INT2 prefix slots straight from the full partitioned
    ``kv_indices`` (no precomputed slot/out_pos lists, hence no nonzero sync).
    The kernel self-filters to lanes with ``slot < virt_offset``."""
    if num_prefix == 0:
        return
    assert k2_buffer.dtype == torch.uint8
    assert v2_buffer.dtype == torch.uint8
    assert k2_scale_zp.dtype == torch.int32
    assert v2_scale_zp.dtype == torch.int32

    kv_indices = _ensure_int64(kv_indices)
    n_kv_heads = k_out.shape[1]
    grid = (triton.cdiv(num_prefix, block_n), n_kv_heads)

    _gather_dequant_int2_kv_kernel[grid](
        kv_indices,
        k2_buffer,
        k2_scale_zp,
        v2_buffer,
        v2_scale_zp,
        k_out,
        v_out,
        num_prefix,
        virt_offset,
        k2_buffer.stride(0), k2_buffer.stride(1),
        k2_scale_zp.stride(0), k2_scale_zp.stride(1),
        v2_buffer.stride(0), v2_buffer.stride(1),
        v2_scale_zp.stride(0), v2_scale_zp.stride(1),
        k_out.stride(0), k_out.stride(1),
        v_out.stride(0), v_out.stride(1),
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        HALF_D=head_dim // 2,
        QUARTER_D=head_dim // 4,
        NUM_GROUPS_V=head_dim // quant_group_size,
        GROUP_HALF_V=(head_dim // 2) // (head_dim // quant_group_size),
        BLOCK_N=block_n,
        num_warps=4,
    )


def gather_dequant_int4_kv(
    kv_indices: torch.Tensor,
    virt_offset: int,
    num_prefix: int,
    k4_buffer: torch.Tensor,
    k4_scale_zp: torch.Tensor,
    v4_buffer: torch.Tensor,
    v4_scale_zp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    head_dim: int,
    quant_group_size: int = 32,
    block_n: int = 64,
):
    """Gather + dequant the INT4 prefix slots straight from the full partitioned
    ``kv_indices``. The kernel self-filters to lanes with ``slot >= virt_offset``
    and subtracts ``virt_offset`` to get the physical INT4 slot."""
    if num_prefix == 0:
        return
    assert k4_buffer.dtype == torch.uint8
    assert v4_buffer.dtype == torch.uint8
    assert k4_scale_zp.dtype == torch.int32
    assert v4_scale_zp.dtype == torch.int32

    kv_indices = _ensure_int64(kv_indices)
    n_kv_heads = k_out.shape[1]
    grid = (triton.cdiv(num_prefix, block_n), n_kv_heads)

    _gather_dequant_int4_kv_kernel[grid](
        kv_indices,
        k4_buffer,
        k4_scale_zp,
        v4_buffer,
        v4_scale_zp,
        k_out,
        v_out,
        num_prefix,
        virt_offset,
        k4_buffer.stride(0), k4_buffer.stride(1),
        k4_scale_zp.stride(0), k4_scale_zp.stride(1),
        v4_buffer.stride(0), v4_buffer.stride(1),
        v4_scale_zp.stride(0), v4_scale_zp.stride(1),
        k_out.stride(0), k_out.stride(1),
        v_out.stride(0), v_out.stride(1),
        HEAD_DIM=head_dim,
        HALF_D=head_dim // 2,
        NUM_GROUPS=head_dim // quant_group_size,
        GROUP_HALF=(head_dim // 2) // (head_dim // quant_group_size),
        BLOCK_N=block_n,
        num_warps=4,
    )
