"""Fused Triton quantise + scatter kernels for the mixed-bitwidth KV pool.

Each kernel reads fp16/bf16 K/V, does the min/max reduction, asymmetric
quantisation and byte-packing in one launch, and writes packed uint8 data plus
int32 (fp16 scale | fp16 zp << 16) words straight into the pool buffers:

  * INT4 K+V, per-token groups.
  * INT2 per-token groups (V, or K when per-channel keys are off).
  * INT2 fused per-channel K (paged ``[num_pages, heads, dim//4, page_size]``
    layout) + per-token-group V.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

import torch


# =====================================================================
# Fused quantise + scatter variants  (tiled: BLOCK_N tokens / program)
#
# Write directly to pool buffers at loc[] indices — zero temp allocation,
# single kernel launch per K or V.  Also folds the optional 1/scale
# multiply so set_kv_buffer never needs clone+div.
#
# Each program handles a [BLOCK_N, D] tile of tokens, shrinking the grid
# by BLOCK_N× and keeping per-program work large enough to amortise
# launch / scheduling overhead at long sequence lengths.
#
# Optional tok_idx indirection: when HAS_TOK_IDX=True, source data is
# loaded from src[tok_idx[i]] instead of src[i].  This lets set_kv_buffer
# skip the expensive boolean-indexed copies of cache_k / cache_v.
# =====================================================================

_BLOCK_N = 16  # tokens per program for per-token kernels


# ── INT4 fused K+V quantise + scatter (decode hot path) ─────────────

@triton.jit
def _int4_group_quant_scatter_kv_kernel(
    k_src_ptr, v_src_ptr,
    loc_ptr,
    tok_idx_ptr,
    k_dst_packed_ptr, k_dst_sz_ptr,
    v_dst_packed_ptr, v_dst_sz_ptr,
    H,
    num_tokens,
    inv_k_scale,
    inv_v_scale,
    stride_src_n, stride_src_h,
    stride_vsrc_n, stride_vsrc_h,
    stride_dst_n, stride_dst_h,
    stride_dsz_n, stride_dsz_h,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_TOK_IDX: tl.constexpr,
):
    """INT4 per-token-group K+V quantise + scatter. Loads each group as a
    contiguous [BLOCK_N, GROUP_SIZE] tile (coalesced along channels) and splits
    the even/odd nibbles in registers. Shared by decode set_kv (no tok_idx) and
    the prefill int4 branch (tok_idx)."""
    pid = tl.program_id(0)
    block_id = pid // H
    head_id = pid % H

    tok_start = block_id * BLOCK_N
    tok_offs = tl.arange(0, BLOCK_N)
    tok_ids = tok_start + tok_offs
    tok_mask = tok_ids < num_tokens

    dests = tl.load(loc_ptr + tok_ids, mask=tok_mask, other=0).to(tl.int64)
    if HAS_TOK_IDX:
        src_ids = tl.load(tok_idx_ptr + tok_ids, mask=tok_mask, other=0).to(tl.int64)
    else:
        src_ids = tok_ids

    HALF_G: tl.constexpr = GROUP_SIZE // 2
    NUM_GROUPS: tl.constexpr = D // GROUP_SIZE
    ch = tl.arange(0, GROUP_SIZE)
    hbyte = tl.arange(0, HALF_G)
    m = tok_mask[:, None]

    for g in tl.static_range(NUM_GROUPS):
        src_offs = (
            src_ids[:, None] * stride_src_n
            + head_id * stride_src_h
            + g * GROUP_SIZE + ch[None, :]
        )
        # V may have different source strides than K (e.g. Qwen3.5 passes V as
        # a strided narrow view of the fused QKV projection while K is a fresh
        # contiguous tensor from the norm+RoPE kernel).
        v_src_offs = (
            src_ids[:, None] * stride_vsrc_n
            + head_id * stride_vsrc_h
            + g * GROUP_SIZE + ch[None, :]
        )
        dst_offs = (
            dests[:, None] * stride_dst_n
            + head_id * stride_dst_h
            + g * HALF_G + hbyte[None, :]
        )
        sz_offs = dests * stride_dsz_n + head_id * stride_dsz_h + g

        # ── K ──
        k_tile = tl.load(k_src_ptr + src_offs, mask=m, other=0.0).to(tl.float32) * inv_k_scale
        k_min = tl.min(k_tile, axis=1)
        k_max = tl.max(k_tile, axis=1)
        k_scale = tl.maximum((k_max - k_min) / 15.0, 1e-5)
        kq = tl.minimum(
            tl.maximum(libdevice.rint((k_tile - k_min[:, None]) / k_scale[:, None]), 0.0),
            15.0,
        ).to(tl.uint8)  # [BLOCK_N, GROUP_SIZE]
        # byte k ← channels {2k (low nibble), 2k+1 (high nibble)}
        k_lo, k_hi = tl.split(tl.reshape(kq, [BLOCK_N, HALF_G, 2]))
        tl.store(k_dst_packed_ptr + dst_offs, k_lo | (k_hi << 4), mask=m)
        k_sc_i = k_scale.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        k_zp_i = k_min.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        tl.store(k_dst_sz_ptr + sz_offs, k_sc_i | (k_zp_i << 16), mask=tok_mask)

        # ── V ──
        v_tile = tl.load(v_src_ptr + v_src_offs, mask=m, other=0.0).to(tl.float32) * inv_v_scale
        v_min = tl.min(v_tile, axis=1)
        v_max = tl.max(v_tile, axis=1)
        v_scale = tl.maximum((v_max - v_min) / 15.0, 1e-5)
        vq = tl.minimum(
            tl.maximum(libdevice.rint((v_tile - v_min[:, None]) / v_scale[:, None]), 0.0),
            15.0,
        ).to(tl.uint8)
        v_lo, v_hi = tl.split(tl.reshape(vq, [BLOCK_N, HALF_G, 2]))
        tl.store(v_dst_packed_ptr + dst_offs, v_lo | (v_hi << 4), mask=m)
        v_sc_i = v_scale.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        v_zp_i = v_min.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        tl.store(v_dst_sz_ptr + sz_offs, v_sc_i | (v_zp_i << 16), mask=tok_mask)


def triton_quantize_int4_scatter_kv(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    loc: torch.Tensor,
    k_dst_packed: torch.Tensor,
    k_dst_scale_zp: torch.Tensor,
    v_dst_packed: torch.Tensor,
    v_dst_scale_zp: torch.Tensor,
    group_size: int = 32,
    inv_k_scale: float = 1.0,
    inv_v_scale: float = 1.0,
    tok_idx: torch.Tensor = None,
    block_n: int = _BLOCK_N,
):
    """Quantise K and V to INT4 and scatter them into the pool at ``loc``."""
    assert k_src.shape == v_src.shape and k_src.ndim == 3
    assert k_dst_packed.stride() == v_dst_packed.stride()
    assert k_dst_scale_zp.stride() == v_dst_scale_zp.stride()
    _, H, D = k_src.shape
    assert D % group_size == 0

    has_tok_idx = tok_idx is not None
    num_tokens = tok_idx.shape[0] if has_tok_idx else k_src.shape[0]

    grid = (triton.cdiv(num_tokens, block_n) * H,)
    _int4_group_quant_scatter_kv_kernel[grid](
        k_src, v_src, loc,
        tok_idx if has_tok_idx else loc,
        k_dst_packed, k_dst_scale_zp,
        v_dst_packed, v_dst_scale_zp,
        H, num_tokens, inv_k_scale, inv_v_scale,
        k_src.stride(0), k_src.stride(1),
        v_src.stride(0), v_src.stride(1),
        k_dst_packed.stride(0), k_dst_packed.stride(1),
        k_dst_scale_zp.stride(0), k_dst_scale_zp.stride(1),
        D=D, GROUP_SIZE=group_size, BLOCK_N=block_n,
        HAS_TOK_IDX=has_tok_idx,
    )


# ── INT2 fused quantise + scatter ────────────────────────────────────

@triton.jit
def _int2_group_quant_scatter_kernel(
    src_ptr,
    loc_ptr,
    tok_idx_ptr,
    dst_packed_ptr,
    dst_sz_ptr,
    H,
    num_tokens,
    inv_scale,
    stride_src_n, stride_src_h,
    stride_dst_n, stride_dst_h,
    stride_dsz_n, stride_dsz_h,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_TOK_IDX: tl.constexpr,
):
    """INT2 per-token-group quantise + scatter. Loads each group as a
    contiguous [BLOCK_N, GROUP_SIZE] tile (coalesced along channels) and packs
    the 4 cosets in registers."""
    pid = tl.program_id(0)
    block_id = pid // H
    head_id = pid % H

    tok_start = block_id * BLOCK_N
    tok_offs = tl.arange(0, BLOCK_N)
    tok_ids = tok_start + tok_offs
    tok_mask = tok_ids < num_tokens

    dests = tl.load(loc_ptr + tok_ids, mask=tok_mask, other=0).to(tl.int64)
    if HAS_TOK_IDX:
        src_ids = tl.load(tok_idx_ptr + tok_ids, mask=tok_mask, other=0).to(tl.int64)
    else:
        src_ids = tok_ids

    QUARTER_G: tl.constexpr = GROUP_SIZE // 4
    NUM_GROUPS: tl.constexpr = D // GROUP_SIZE
    ch = tl.arange(0, GROUP_SIZE)
    qbyte = tl.arange(0, QUARTER_G)
    m = tok_mask[:, None]

    for g in tl.static_range(NUM_GROUPS):
        # Contiguous [BLOCK_N, GROUP_SIZE] load — channel dim coalesces.
        src_offs = (
            src_ids[:, None] * stride_src_n
            + head_id * stride_src_h
            + g * GROUP_SIZE + ch[None, :]
        )
        tile = tl.load(src_ptr + src_offs, mask=m, other=0.0).to(tl.float32) * inv_scale

        g_min = tl.min(tile, axis=1)  # [BLOCK_N]
        g_max = tl.max(tile, axis=1)
        scale = tl.maximum((g_max - g_min) / 3.0, 1e-5)

        q = tl.minimum(
            tl.maximum(libdevice.rint((tile - g_min[:, None]) / scale[:, None]), 0.0),
            3.0,
        ).to(tl.uint8)  # [BLOCK_N, GROUP_SIZE]

        # Pack 4 consecutive channels per byte (byte k ← channels 4k..4k+3).
        q4 = tl.reshape(q, [BLOCK_N, QUARTER_G, 2, 2])
        a, b = tl.split(q4)     # a: c in {0,2}; b: c in {1,3}
        c0, c2 = tl.split(a)
        c1, c3 = tl.split(b)
        packed = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)  # [BLOCK_N, QUARTER_G]

        dst_offs = (
            dests[:, None] * stride_dst_n
            + head_id * stride_dst_h
            + g * QUARTER_G + qbyte[None, :]
        )
        tl.store(dst_packed_ptr + dst_offs, packed, mask=m)

        sc_i32 = scale.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        zp_i32 = g_min.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        sz_offs = dests * stride_dsz_n + head_id * stride_dsz_h + g
        tl.store(dst_sz_ptr + sz_offs, sc_i32 | (zp_i32 << 16), mask=tok_mask)


def triton_quantize_int2_scatter(
    src: torch.Tensor,
    loc: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_scale_zp: torch.Tensor,
    group_size: int = 32,
    inv_scale: float = 1.0,
    tok_idx: torch.Tensor = None,
    block_n: int = _BLOCK_N,
):
    """Quantise ``src`` to INT2 (per-token groups) and scatter it into the pool at ``loc``."""
    assert src.ndim == 3
    _, H, D = src.shape
    assert D % group_size == 0

    has_tok_idx = tok_idx is not None
    num_tokens = tok_idx.shape[0] if has_tok_idx else src.shape[0]

    grid = (triton.cdiv(num_tokens, block_n) * H,)
    _int2_group_quant_scatter_kernel[grid](
        src, loc,
        tok_idx if has_tok_idx else loc,
        dst_packed, dst_scale_zp,
        H, num_tokens, inv_scale,
        src.stride(0), src.stride(1),
        dst_packed.stride(0), dst_packed.stride(1),
        dst_scale_zp.stride(0), dst_scale_zp.stride(1),
        D=D, GROUP_SIZE=group_size, BLOCK_N=block_n,
        HAS_TOK_IDX=has_tok_idx,
    )


# =====================================================================
# INT2 fused V (per-token group) + K (per-channel) quantise + scatter
#   A program owns a whole (page, head), loads both the K and V tiles for that page's PAGE_SIZE tokens, and writes
#   the per-channel K (paged/transposed) and per-token-group V outputs.
#   Used by set_kv with per_channel_keys=True.
# =====================================================================

@triton.jit
def _int2_fused_kv_quant_scatter_kernel(
    k_src_ptr, v_src_ptr,
    tok_idx_ptr,       # [n_2bit] source rows in cache_k / cache_v
    page_ids_ptr,      # [num_groups] K dest page per page-group
    loc_ptr,           # [n_2bit] V dest slot per token
    k_dst_packed_ptr, k_dst_sz_ptr,   # K paged transposed + coset-major scale/zp
    v_dst_packed_ptr, v_dst_sz_ptr,   # V per-token packed + per-group scale/zp
    H,
    inv_k_scale,
    inv_v_scale,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    stride_src_n, stride_src_h,
    stride_vsrc_n, stride_vsrc_h,
    stride_kdst_page, stride_kdst_h, stride_kdst_d4,
    stride_ksz_page, stride_ksz_h,
    stride_vdst_n, stride_vdst_h,
    stride_vsz_n, stride_vsz_h,
):
    pid = tl.program_id(0)
    head_id = pid % H
    group_id = pid // H

    DIM4: tl.constexpr = D // 4
    NUM_GROUPS: tl.constexpr = D // GROUP_SIZE

    tok_offs = tl.arange(0, PAGE_SIZE)
    d_offs = tl.arange(0, D)
    d4_offs = tl.arange(0, DIM4)

    tok_base = group_id * PAGE_SIZE
    src_ids = tl.load(tok_idx_ptr + tok_base + tok_offs).to(tl.int64)   # [PS]
    dest_page = tl.load(page_ids_ptr + group_id).to(tl.int64)          # scalar
    v_dests = tl.load(loc_ptr + tok_base + tok_offs).to(tl.int64)      # [PS]

    # [PAGE_SIZE, D] source addressing — channel dim contiguous (coalesced).
    # K and V carry separate source strides: V can be a strided narrow view of
    # the fused QKV projection (e.g. Qwen3.5) while K is contiguous.
    src_offs = (
        src_ids[:, None] * stride_src_n
        + head_id * stride_src_h
        + d_offs[None, :]
    )
    v_src_offs = (
        src_ids[:, None] * stride_vsrc_n
        + head_id * stride_vsrc_h
        + d_offs[None, :]
    )

    # ── K: per-channel quant (reduce over the PAGE_SIZE tokens) ──
    k_tile = tl.load(k_src_ptr + src_offs).to(tl.float32) * inv_k_scale  # [PS, D]
    kmin = tl.min(k_tile, axis=0)  # [D]
    kmax = tl.max(k_tile, axis=0)
    kscale = tl.maximum((kmax - kmin) / 3.0, 1e-5)
    kq = tl.minimum(
        tl.maximum(libdevice.rint((k_tile - kmin[None, :]) / kscale[None, :]), 0.0), 3.0
    ).to(tl.uint8)  # [PS, D]
    kq4 = tl.reshape(kq, [PAGE_SIZE, DIM4, 2, 2])
    ka, kb = tl.split(kq4)
    kc0, kc2 = tl.split(ka)
    kc1, kc3 = tl.split(kb)
    kpacked = kc0 | (kc1 << 2) | (kc2 << 4) | (kc3 << 6)  # [PS, DIM4]
    kpacked_T = tl.trans(kpacked)  # [DIM4, PS] → paged layout (token dim inner)
    kpack_base = dest_page * stride_kdst_page + head_id * stride_kdst_h
    tl.store(
        k_dst_packed_ptr + kpack_base + d4_offs[:, None] * stride_kdst_d4 + tok_offs[None, :],
        kpacked_T,
    )
    ksc = kscale.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    kzp = kmin.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    ksz_cm = tl.reshape(tl.trans(tl.reshape(ksc | (kzp << 16), [DIM4, 4])), [D])
    ksz_base = dest_page * stride_ksz_page + head_id * stride_ksz_h
    tl.store(k_dst_sz_ptr + ksz_base + d_offs, ksz_cm)

    # ── V: per-token-group quant (reduce over each group's GROUP_SIZE chans) ──
    v_tile = tl.load(v_src_ptr + v_src_offs).to(tl.float32) * inv_v_scale  # [PS, D]
    v_g = tl.reshape(v_tile, [PAGE_SIZE, NUM_GROUPS, GROUP_SIZE])
    vmin = tl.min(v_g, axis=2)  # [PS, NUM_GROUPS]
    vmax = tl.max(v_g, axis=2)
    vscale = tl.maximum((vmax - vmin) / 3.0, 1e-5)  # [PS, NUM_GROUPS]
    # broadcast per-group scale/zp back over channels → [PS, D]
    vmin_b = tl.reshape(
        tl.broadcast_to(tl.reshape(vmin, [PAGE_SIZE, NUM_GROUPS, 1]),
                        [PAGE_SIZE, NUM_GROUPS, GROUP_SIZE]),
        [PAGE_SIZE, D],
    )
    vscale_b = tl.reshape(
        tl.broadcast_to(tl.reshape(vscale, [PAGE_SIZE, NUM_GROUPS, 1]),
                        [PAGE_SIZE, NUM_GROUPS, GROUP_SIZE]),
        [PAGE_SIZE, D],
    )
    vq = tl.minimum(
        tl.maximum(libdevice.rint((v_tile - vmin_b) / vscale_b), 0.0), 3.0
    ).to(tl.uint8)  # [PS, D]
    vq4 = tl.reshape(vq, [PAGE_SIZE, DIM4, 2, 2])
    va, vb = tl.split(vq4)
    vc0, vc2 = tl.split(va)
    vc1, vc3 = tl.split(vb)
    vpacked = vc0 | (vc1 << 2) | (vc2 << 4) | (vc3 << 6)  # [PS, DIM4]
    tl.store(
        v_dst_packed_ptr + v_dests[:, None] * stride_vdst_n + head_id * stride_vdst_h + d4_offs[None, :],
        vpacked,
    )
    g_offs = tl.arange(0, NUM_GROUPS)
    vsc = vscale.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    vzp = vmin.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    tl.store(
        v_dst_sz_ptr + v_dests[:, None] * stride_vsz_n + head_id * stride_vsz_h + g_offs[None, :],
        vsc | (vzp << 16),
    )


def triton_quantize_int2_fused_kv_scatter(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    tok_idx: torch.Tensor,
    page_ids: torch.Tensor,
    loc: torch.Tensor,
    k_dst_packed: torch.Tensor,
    k_dst_scale_zp: torch.Tensor,
    v_dst_packed: torch.Tensor,
    v_dst_scale_zp: torch.Tensor,
    page_size: int = 32,
    group_size: int = 32,
    inv_k_scale: float = 1.0,
    inv_v_scale: float = 1.0,
    num_warps: int = 4,
):
    """Single-launch INT2 V (per-token group) + per-channel K quantise+scatter.

    V is quantised exactly as ``triton_quantize_int2_scatter`` would; K is
    quantised per channel over each page of ``page_size`` tokens.
    """
    assert k_src.shape == v_src.shape and k_src.ndim == 3
    n_2bit = tok_idx.shape[0]
    _, heads, dim = k_src.shape
    assert n_2bit % page_size == 0
    assert dim % 4 == 0 and dim % group_size == 0
    num_groups = n_2bit // page_size

    grid = (num_groups * heads,)
    _int2_fused_kv_quant_scatter_kernel[grid](
        k_src, v_src, tok_idx, page_ids, loc,
        k_dst_packed, k_dst_scale_zp,
        v_dst_packed, v_dst_scale_zp,
        heads, inv_k_scale, inv_v_scale,
        PAGE_SIZE=page_size,
        D=dim,
        GROUP_SIZE=group_size,
        stride_src_n=k_src.stride(0),
        stride_src_h=k_src.stride(1),
        stride_vsrc_n=v_src.stride(0),
        stride_vsrc_h=v_src.stride(1),
        stride_kdst_page=k_dst_packed.stride(0),
        stride_kdst_h=k_dst_packed.stride(1),
        stride_kdst_d4=k_dst_packed.stride(2),
        stride_ksz_page=k_dst_scale_zp.stride(0),
        stride_ksz_h=k_dst_scale_zp.stride(1),
        stride_vdst_n=v_dst_packed.stride(0),
        stride_vdst_h=v_dst_packed.stride(1),
        stride_vsz_n=v_dst_scale_zp.stride(0),
        stride_vsz_h=v_dst_scale_zp.stride(1),
        num_warps=num_warps,
    )

