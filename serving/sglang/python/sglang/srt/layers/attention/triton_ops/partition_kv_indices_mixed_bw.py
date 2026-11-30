"""Mixed-bitwidth kv_indices partition kernel + split-count emission.

These module-level Triton utilities build / reorder kv_indices into
``[2-bit | 4-bit]`` per-request order (and, fused, emit the per-bitwidth KV
split counts). They are consumed by ``TritonAttnBackendMixedBWHybrid`` and
covered directly by ``test_mixed_bw_partition.py``.
"""
from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.triton_ops.decode_attention_mixed_bw import (
    _SPLIT_WEIGHT_2BIT,
    _SPLIT_WEIGHT_4BIT,
    _alloc_bitwidth_splits,
)


@triton.jit
def _partition_kernel(
    src_ptr,                # GATHER: req_to_token [max_bs, stride0]; else: kv_indices [total]
    dst_ptr,                # GATHER: kv_indices (final out); else: scratch [total]
    req_pool_indices_ptr,   # [bs] — used iff GATHER (else pass any tensor; never read)
    seq_lens_ptr,           # [bs] — used iff GATHER (else pass any tensor; never read)
    kv_indptr_ptr,          # [bs+1], cumulative segment offsets into dst (and src if !GATHER)
    n_2bit_per_req_ptr,     # [bs], int32 — OUT: authoritative 2-bit count for THIS segment
    out_2bit_ptr,           # [bs], int32 — OUT: 2-bit split count (iff COMPUTE_SPLITS; else dummy)
    out_4bit_ptr,           # [bs], int32 — OUT: 4-bit split count (iff COMPUTE_SPLITS; else dummy)
    src_stride0,            # used iff GATHER (else pass 0)
    virt_offset,
    grid_rows,              # batch * head_groups for adaptive split totals (0 = legacy)
    GATHER: tl.constexpr,   # True: build from req_to_token; False: reorder existing kv_indices
    COPYBACK: tl.constexpr,  # True: copy partitioned dst back into src (in-place reorder)
    COMPUTE_SPLITS: tl.constexpr,  # True: also emit per-bitwidth KV split counts
    MAX_KV_SPLITS: tl.constexpr,   # total splits to share across both bitwidths
    WEIGHT_2BIT: tl.constexpr,     # per-token work weight for 2-bit (bits/bytes loaded)
    WEIGHT_4BIT: tl.constexpr,     # per-token work weight for 4-bit
    BLOCK: tl.constexpr,
):
    """Partition one request's slots into [2-bit (val < virt_offset) | 4-bit] order.

    One program per request. 2-bit entries go to the front of the segment in
    token order; 4-bit entries go to the back in reverse order (decode/extend
    attention is order-invariant within a bitwidth). The authoritative 2-bit
    count is derived from the data (NOT trusted from any input) and written to
    n_2bit_per_req — robust to chunked prefill, radix-cache dedupe, page-aligned
    truncation, and overlap scheduling.

    Two modes, specialized at compile time via constexpr (no runtime branch):
      * GATHER=True  (create): read req_to_token[req_pool_idx, :seq_len] and
        write the partitioned result straight into dst (kv_indices). One pass.
      * GATHER=False (reorder): read an existing kv_indices segment, write the
        partitioned result into dst (scratch); COPYBACK then copies it back into
        src so the reorder is in-place. Two passes — scratch is required because
        src and the final buffer alias.

    When COMPUTE_SPLITS is set, the kernel also emits the per-bitwidth KV split
    counts (out_2bit/out_4bit) for THIS request, derived from the same seen_2 /
    seqlen it just computed — folding what was a separate
    _compute_mixed_bw_splits_kernel launch into this one pass.

    All work is local to one request's segment, so there is no inter-program
    communication; the kernel is memory-bandwidth bound.
    """
    req = tl.program_id(0)
    seg_start = tl.load(kv_indptr_ptr + req).to(tl.int64)
    if GATHER:
        seqlen = tl.load(seq_lens_ptr + req).to(tl.int64)
    else:
        seqlen = tl.load(kv_indptr_ptr + req + 1).to(tl.int64) - seg_start
    if seqlen <= 0:
        # Still write 0 so consumers reading n_2bit_per_req[req] are correct.
        tl.store(n_2bit_per_req_ptr + req, 0)
        if COMPUTE_SPLITS:
            tl.store(out_2bit_ptr + req, 0)
            tl.store(out_4bit_ptr + req, 0)
        return

    if GATHER:
        req_pool_idx = tl.load(req_pool_indices_ptr + req).to(tl.int64)
        src_base = src_ptr + req_pool_idx * src_stride0
    else:
        src_base = src_ptr + seg_start
    dst_base = dst_ptr + seg_start

    seen_2 = tl.zeros((), dtype=tl.int32)  # running count of 2-bit entries seen
    seen_4 = tl.zeros((), dtype=tl.int32)  # running count of 4-bit entries seen
    for block_start in range(0, seqlen, BLOCK):
        offs = block_start + tl.arange(0, BLOCK)
        mask = offs < seqlen
        vals = tl.load(src_base + offs, mask=mask, other=virt_offset)
        is_2 = (vals < virt_offset) & mask
        is_4 = (vals >= virt_offset) & mask
        # Inclusive cumsum gives 1-indexed positions; subtract 1 for 0-indexed.
        local_2 = tl.cumsum(is_2.to(tl.int32), axis=0) - 1
        local_4 = tl.cumsum(is_4.to(tl.int32), axis=0) - 1
        pos_2 = (seen_2 + local_2).to(tl.int64)
        # 4-bit goes to the tail: seq_len - 1 - rank-from-back.
        pos_4 = seqlen - 1 - (seen_4 + local_4).to(tl.int64)
        tl.store(dst_base + pos_2, vals, mask=is_2)
        tl.store(dst_base + pos_4, vals, mask=is_4)
        seen_2 += tl.sum(is_2.to(tl.int32))
        seen_4 += tl.sum(is_4.to(tl.int32))

    # Write authoritative count back so decode kernel + split-balancer see
    # the correct boundary. Single int32 store per request.
    tl.store(n_2bit_per_req_ptr + req, seen_2)

    if COMPUTE_SPLITS:
        # Fused split allocation via the shared device helper (single source of
        # truth with _compute_mixed_bw_splits_kernel). Uses seen_2 / seqlen
        # straight from registers — no global round-trip through n_2bit_per_req.
        s2, s4 = _alloc_bitwidth_splits(
            seen_2, seqlen, MAX_KV_SPLITS, WEIGHT_2BIT, WEIGHT_4BIT, grid_rows
        )
        tl.store(out_2bit_ptr + req, s2)
        tl.store(out_4bit_ptr + req, s4)

    if COPYBACK:
        # Reorder was written into dst (scratch); copy it back into src (the
        # original kv_indices) to complete the in-place partition.
        for block_start in range(0, seqlen, BLOCK):
            offs = block_start + tl.arange(0, BLOCK)
            mask = offs < seqlen
            vals = tl.load(dst_base + offs, mask=mask)
            tl.store(src_base + offs, vals, mask=mask)


def _create_partitioned_kv_indices(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    n_2bit_per_req: torch.Tensor,
    kv_indices: torch.Tensor,
    virt_offset: int,
    bs: int,
    out_2bit: Optional[torch.Tensor] = None,
    out_4bit: Optional[torch.Tensor] = None,
    max_kv_splits: int = 0,
    grid_rows: int = 0,
):
    """Single-pass fused replacement for create_flashinfer_kv_indices +
    _partition_kv_indices_by_bitwidth on the decode path. Builds kv_indices in
    bitwidth-partitioned order directly from req_to_token (GATHER mode).

    If ``out_2bit``/``out_4bit`` are provided (both int32 [bs]), the kernel also
    emits the per-bitwidth KV split counts in the same pass — folding the
    separate compute_mixed_bw_splits launch into this one. ``max_kv_splits`` is
    then the total split budget.
    """
    if bs == 0:
        return
    compute_splits = out_2bit is not None
    _partition_kernel[(bs,)](
        req_to_token,            # src (gathered per req_pool_idx)
        kv_indices,              # dst (final output)
        req_pool_indices,
        seq_lens,
        kv_indptr,
        n_2bit_per_req,
        out_2bit if compute_splits else n_2bit_per_req,  # dummy when unused
        out_4bit if compute_splits else n_2bit_per_req,
        req_to_token.stride(0),
        virt_offset,
        grid_rows,
        GATHER=True,
        COPYBACK=False,
        COMPUTE_SPLITS=compute_splits,
        MAX_KV_SPLITS=max_kv_splits if compute_splits else 1,
        WEIGHT_2BIT=_SPLIT_WEIGHT_2BIT,
        WEIGHT_4BIT=_SPLIT_WEIGHT_4BIT,
        BLOCK=1024,
        num_warps=4,
    )


def _partition_kv_indices_by_bitwidth(
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    n_2bit_per_req: Optional[torch.Tensor],
    virt_offset: int,
    bs: int,
    scratch: Optional[torch.Tensor] = None,
    out_2bit: Optional[torch.Tensor] = None,
    out_4bit: Optional[torch.Tensor] = None,
    max_kv_splits: int = 0,
    grid_rows: int = 0,
    dst: Optional[torch.Tensor] = None,
):
    """Reorder kv_indices so 2-bit entries (< virt_offset) come first per request.

    The mixed-bitwidth decode and extend kernels expect kv_indices to be grouped
    by bitwidth: [2-bit locations, then 4-bit locations] within each request.
    But req_to_token stores entries in token position order. This function
    partitions each request's kv_indices segment in-place using a single Triton
    kernel (one program per request): it writes the partitioned result into
    ``scratch`` and copies it back into ``kv_indices`` (COPYBACK), two passes
    over the segment. At bs=247/sl=4742 on B200 this is ~30x faster than an
    argsort+repeat_interleave implementation (2 ms -> ~60 us), and
    fully avoids the host-side `.item()` sync.

    Also writes the authoritative per-request 2-bit count for THIS kv_indices
    into ``n_2bit_per_req``. If None (e.g. flashinfer autotune dummy run), a
    throwaway buffer is allocated locally; the partition runs identically.

    `scratch` is an optional pre-allocated temp buffer of the same shape/dtype
    as kv_indices. If not provided, one is allocated per call.

    If ``out_2bit``/``out_4bit`` are provided (both int32 [bs]), the per-bitwidth
    KV split counts are emitted in the same pass (``max_kv_splits`` is the total
    budget), folding the separate compute_mixed_bw_splits launch into this one.

    If ``dst`` is provided, the partitioned result is written into ``dst``
    (which may have a different dtype — e.g. an int32 buffer for the decode
    kernel) and ``kv_indices`` is left untouched (no copy-back, one pass).
    """
    if bs == 0:
        return
    if dst is None:
        if scratch is None:
            scratch = torch.empty_like(kv_indices)
        dst = scratch
        copyback = True
    else:
        copyback = False
    if n_2bit_per_req is None:
        n_2bit_per_req = torch.empty(bs, dtype=torch.int32, device=kv_indices.device)
    compute_splits = out_2bit is not None
    _partition_kernel[(bs,)](
        kv_indices,              # src (existing, token order) + copy-back dest
        dst,                     # dst (partitioned result)
        kv_indptr,               # req_pool_indices placeholder — unused (GATHER=False)
        kv_indptr,               # seq_lens placeholder — unused (GATHER=False)
        kv_indptr,
        n_2bit_per_req,
        out_2bit if compute_splits else n_2bit_per_req,  # dummy when unused
        out_4bit if compute_splits else n_2bit_per_req,
        0,                       # src_stride0 placeholder — unused (GATHER=False)
        virt_offset,
        grid_rows,
        GATHER=False,
        COPYBACK=copyback,
        COMPUTE_SPLITS=compute_splits,
        MAX_KV_SPLITS=max_kv_splits if compute_splits else 1,
        WEIGHT_2BIT=_SPLIT_WEIGHT_2BIT,
        WEIGHT_4BIT=_SPLIT_WEIGHT_4BIT,
        BLOCK=1024,
        num_warps=4,
    )
