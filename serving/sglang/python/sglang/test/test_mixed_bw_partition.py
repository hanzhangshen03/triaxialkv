#!/usr/bin/env python3
"""Correctness tests for the unified mixed-bitwidth kv_indices partition kernel.

Covers both modes of ``_partition_kernel`` via its wrappers:
  * ``_create_partitioned_kv_indices`` (GATHER=True): build partitioned
    kv_indices directly from req_to_token (the decode fast path).
  * ``_partition_kv_indices_by_bitwidth`` (GATHER=False): reorder an existing,
    token-ordered kv_indices in place (the extend / fallback path).

Each is checked against a pure-PyTorch reference: per request the segment must be
``[2-bit slots in token order | 4-bit slots]`` with the authoritative 2-bit count,
and the global multiset of slots must be preserved (no drops/dups). The 4-bit
region is order-invariant for attention, so it is compared as a set.
"""
import pytest
import torch

from sglang.srt.layers.attention.triton_ops.partition_kv_indices_mixed_bw import (
    _create_partitioned_kv_indices,
    _partition_kv_indices_by_bitwidth,
)
from sglang.srt.layers.attention.triton_ops.decode_attention_mixed_bw import (
    _SPLIT_WEIGHT_2BIT,
    _SPLIT_WEIGHT_4BIT,
    compute_mixed_bw_splits,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel tests"
)

DEV = "cuda"
VIRT = 50_000_000  # 2-bit slots < VIRT, 4-bit slots >= VIRT


def _compute_mixed_bw_splits_ref(n_2bit_per_req, kv_indptr, batch, max_kv_splits):
    """Host reference for the full-budget (grid_rows == 0) split allocation."""
    seq_lens = kv_indptr[1:batch + 1] - kv_indptr[:batch]
    n_2bit = n_2bit_per_req[:batch].to(torch.int64)
    n_4bit = seq_lens - n_2bit
    has_2bit = (n_2bit > 0).to(torch.int32)
    has_4bit = (n_4bit > 0).to(torch.int32)
    w_2bit = n_2bit * _SPLIT_WEIGHT_2BIT
    w_4bit = n_4bit * _SPLIT_WEIGHT_4BIT
    ratio_2bit = w_2bit.float() / (w_2bit + w_4bit).float().clamp(min=1)
    s2 = (ratio_2bit * max_kv_splits).round().to(torch.int32)
    s2 = s2.clamp(min=has_2bit, max=max_kv_splits - has_4bit)
    s4 = (max_kv_splits - s2) * has_4bit
    return s2 * has_2bit, s4


def _build_case(seq_lens, frac_2bit, seed):
    """Random req_to_token with globally-distinct slot values.

    Returns (req_to_token, req_pool_indices, seq_lens, kv_indptr, token_order_kv).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    bs = len(seq_lens)
    max_seq = max(seq_lens) if seq_lens else 1
    pool = torch.randperm(bs + 5, generator=g)[:bs].to(torch.int64).to(DEV)
    max_bs = int(pool.max().item()) + 1 if bs else 1
    req_to_token = torch.zeros((max_bs, max_seq), dtype=torch.int32, device=DEV)

    c2 = c4 = 0
    segs = []
    for i, sl in enumerate(seq_lens):
        if sl == 0:
            segs.append(torch.empty(0, dtype=torch.int64, device=DEV))
            continue
        is2 = torch.rand(sl, generator=g) < frac_2bit
        vals = torch.empty(sl, dtype=torch.int64)
        for t in range(sl):
            if is2[t]:
                vals[t] = c2
                c2 += 1
            else:
                vals[t] = VIRT + c4
                c4 += 1
        assert c2 < VIRT, "test 2-bit counter overflowed virt_offset"
        seg = vals.to(DEV)
        req_to_token[pool[i].item(), :sl] = seg.to(torch.int32)
        segs.append(seg)

    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int64, device=DEV)
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int64, device=DEV)
    if bs:
        kv_indptr[1:] = torch.cumsum(seq_lens_t, dim=0)
    tok = torch.cat(segs) if segs else torch.empty(0, dtype=torch.int64, device=DEV)
    return req_to_token, pool, seq_lens_t, kv_indptr, tok


def _assert_partitioned(kv, n2, kv_indptr, token_order_kv):
    """Reference invariants, independent of the kernel implementation."""
    assert torch.equal(
        torch.sort(kv).values, torch.sort(token_order_kv).values
    ), "global slot multiset changed (drop/dup)"
    for i in range(n2.numel()):
        a, b = int(kv_indptr[i]), int(kv_indptr[i + 1])
        seg = token_order_kv[a:b]
        ref_two = seg[seg < VIRT]                      # token order
        ref_four = torch.sort(seg[seg >= VIRT]).values  # as a set
        n2i = int(n2[i])
        assert n2i == ref_two.numel(), f"req{i}: n2={n2i} != {ref_two.numel()}"
        assert torch.all(kv[a : a + n2i] < VIRT), f"req{i}: 4-bit slot in 2-bit region"
        assert torch.all(kv[a + n2i : b] >= VIRT), f"req{i}: 2-bit slot in 4-bit region"
        assert torch.equal(kv[a : a + n2i], ref_two), f"req{i}: 2-bit order not preserved"
        assert torch.equal(
            torch.sort(kv[a + n2i : b]).values, ref_four
        ), f"req{i}: 4-bit set wrong"


SHAPES = {
    "uniform": [64, 64, 64, 64],
    "exactly_block": [1024, 1024],
    "multiblock_skew": [4742, 100, 3000, 17, 2049],
    "with_empty": [0, 128, 0, 512],
    "single_long": [9001],
    "tiny": [1],
    "big_batch": [4742] * 20 + [123] * 20,
}


@pytest.mark.parametrize("shape_name", list(SHAPES))
@pytest.mark.parametrize("frac_2bit", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_create_partitioned(shape_name, frac_2bit, seed):
    seq_lens = SHAPES[shape_name]
    bs = len(seq_lens)
    r2t, pool, sl, kvp, tok = _build_case(seq_lens, frac_2bit, seed)
    total = int(kvp[-1])
    kv = torch.empty(total, dtype=torch.int64, device=DEV)
    n2 = torch.empty(bs, dtype=torch.int32, device=DEV)
    _create_partitioned_kv_indices(r2t, pool, sl, kvp, n2, kv, VIRT, bs)
    _assert_partitioned(kv, n2, kvp, tok)


@pytest.mark.parametrize("shape_name", list(SHAPES))
@pytest.mark.parametrize("frac_2bit", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("use_scratch", [False, True])
def test_partition_in_place(shape_name, frac_2bit, use_scratch):
    seq_lens = SHAPES[shape_name]
    bs = len(seq_lens)
    r2t, pool, sl, kvp, tok = _build_case(seq_lens, frac_2bit, seed=0)
    kv = tok.clone()  # token-order input (as the parent's create kernel produces)
    n2 = torch.empty(bs, dtype=torch.int32, device=DEV)
    scratch = torch.empty_like(kv) if use_scratch else None
    _partition_kv_indices_by_bitwidth(kv, kvp, n2, VIRT, bs, scratch=scratch)
    _assert_partitioned(kv, n2, kvp, tok)


def test_create_and_partition_agree():
    """The two entry points must produce the same partition (2-bit region + 4-bit set)."""
    seq_lens = SHAPES["multiblock_skew"]
    bs = len(seq_lens)
    r2t, pool, sl, kvp, tok = _build_case(seq_lens, 0.5, seed=3)
    total = int(kvp[-1])

    kv_c = torch.empty(total, dtype=torch.int64, device=DEV)
    n2_c = torch.empty(bs, dtype=torch.int32, device=DEV)
    _create_partitioned_kv_indices(r2t, pool, sl, kvp, n2_c, kv_c, VIRT, bs)

    kv_p = tok.clone()
    n2_p = torch.empty(bs, dtype=torch.int32, device=DEV)
    _partition_kv_indices_by_bitwidth(kv_p, kvp, n2_p, VIRT, bs)

    assert torch.equal(n2_c, n2_p)
    for i in range(bs):
        a, b = int(kvp[i]), int(kvp[i + 1])
        n2 = int(n2_c[i])
        assert torch.equal(kv_c[a : a + n2], kv_p[a : a + n2])  # 2-bit token order
        assert torch.equal(
            torch.sort(kv_c[a + n2 : b]).values, torch.sort(kv_p[a + n2 : b]).values
        )


# ---------------------------------------------------------------------------
# Fused split-count emission (COMPUTE_SPLITS path of _partition_kernel)
# ---------------------------------------------------------------------------
# The partition kernel can also emit the per-bitwidth KV split counts in the
# same pass, replacing the standalone compute_mixed_bw_splits launch. These
# tests pin that the fused output is bit-for-bit identical to both the standalone
# Triton kernel and the pure-PyTorch reference, AND that fusing does not perturb
# the partition itself (kv_indices / n_2bit).

MAX_SPLITS = [1, 2, 4, 8, 16, 32]


@pytest.mark.parametrize("shape_name", list(SHAPES))
@pytest.mark.parametrize("frac_2bit", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("max_kv_splits", MAX_SPLITS)
def test_create_fused_splits_match(shape_name, frac_2bit, max_kv_splits):
    """GATHER=True wrapper: fused splits == standalone kernel == host reference,
    and the partition is unchanged vs. the non-fused create."""
    seq_lens = SHAPES[shape_name]
    bs = len(seq_lens)
    r2t, pool, sl, kvp, tok = _build_case(seq_lens, frac_2bit, seed=0)
    total = int(kvp[-1])

    # Non-fused reference partition (splits computed separately).
    kv_ref = torch.empty(total, dtype=torch.int64, device=DEV)
    n2_ref = torch.empty(bs, dtype=torch.int32, device=DEV)
    _create_partitioned_kv_indices(r2t, pool, sl, kvp, n2_ref, kv_ref, VIRT, bs)

    # Fused: partition + splits in one pass.
    kv = torch.empty(total, dtype=torch.int64, device=DEV)
    n2 = torch.empty(bs, dtype=torch.int32, device=DEV)
    s2 = torch.empty(bs, dtype=torch.int32, device=DEV)
    s4 = torch.empty(bs, dtype=torch.int32, device=DEV)
    _create_partitioned_kv_indices(
        r2t, pool, sl, kvp, n2, kv, VIRT, bs,
        out_2bit=s2, out_4bit=s4, max_kv_splits=max_kv_splits,
    )

    # Partition must be unchanged by fusing the split emission in.
    _assert_partitioned(kv, n2, kvp, tok)
    assert torch.equal(n2, n2_ref)
    assert torch.equal(kv, kv_ref)

    # Splits must match the standalone Triton kernel and the host reference,
    # exactly (split allocation is integer + round-half-even — no tolerance).
    ks2, ks4 = compute_mixed_bw_splits(n2, kvp, bs, max_kv_splits)
    rs2, rs4 = _compute_mixed_bw_splits_ref(n2, kvp, bs, max_kv_splits)
    assert torch.equal(s2, ks2), f"2bit fused!=kernel\n{s2}\n{ks2}"
    assert torch.equal(s4, ks4), f"4bit fused!=kernel\n{s4}\n{ks4}"
    assert torch.equal(s2, rs2), f"2bit fused!=ref\n{s2}\n{rs2}"
    assert torch.equal(s4, rs4), f"4bit fused!=ref\n{s4}\n{rs4}"

    # Invariants of the allocation itself. Note: the "≥1 split per present
    # bitwidth" guarantee only holds when the budget can afford it — with
    # max_kv_splits=1 and both bitwidths present, 4-bit wins the single split
    # and 2-bit gets 0. So only the zero⇒zero direction and the budget/total
    # bounds are universal.
    n4 = (kvp[1:] - kvp[:-1]).to(torch.int32) - n2
    for i in range(bs):
        seqlen = int(n2[i]) + int(n4[i])
        if int(n2[i]) == 0:
            assert int(s2[i]) == 0, f"req{i}: n2=0 but s2={int(s2[i])}"
        if int(n4[i]) == 0:
            assert int(s4[i]) == 0, f"req{i}: n4=0 but s4={int(s4[i])}"
        assert int(s2[i]) + int(s4[i]) <= max_kv_splits
        # Any request with tokens must get at least one split total.
        if seqlen > 0:
            assert int(s2[i]) + int(s4[i]) >= 1, f"req{i}: tokens but 0 splits"


@pytest.mark.parametrize("shape_name", list(SHAPES))
@pytest.mark.parametrize("frac_2bit", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("max_kv_splits", [1, 4, 16])
def test_reorder_fused_splits_match(shape_name, frac_2bit, max_kv_splits):
    """GATHER=False wrapper: fused splits == host reference, partition intact."""
    seq_lens = SHAPES[shape_name]
    bs = len(seq_lens)
    r2t, pool, sl, kvp, tok = _build_case(seq_lens, frac_2bit, seed=1)

    kv = tok.clone()
    n2 = torch.empty(bs, dtype=torch.int32, device=DEV)
    s2 = torch.empty(bs, dtype=torch.int32, device=DEV)
    s4 = torch.empty(bs, dtype=torch.int32, device=DEV)
    _partition_kv_indices_by_bitwidth(
        kv, kvp, n2, VIRT, bs,
        out_2bit=s2, out_4bit=s4, max_kv_splits=max_kv_splits,
    )

    _assert_partitioned(kv, n2, kvp, tok)
    rs2, rs4 = _compute_mixed_bw_splits_ref(n2, kvp, bs, max_kv_splits)
    assert torch.equal(s2, rs2), f"2bit fused!=ref\n{s2}\n{rs2}"
    assert torch.equal(s4, rs4), f"4bit fused!=ref\n{s4}\n{rs4}"


def test_fused_splits_optional_is_noop():
    """Omitting out_2bit/out_4bit must reproduce the old partition exactly
    (no split buffers touched, no behavioral change)."""
    seq_lens = SHAPES["multiblock_skew"]
    bs = len(seq_lens)
    r2t, pool, sl, kvp, tok = _build_case(seq_lens, 0.5, seed=2)
    total = int(kvp[-1])

    kv = torch.empty(total, dtype=torch.int64, device=DEV)
    n2 = torch.empty(bs, dtype=torch.int32, device=DEV)
    _create_partitioned_kv_indices(r2t, pool, sl, kvp, n2, kv, VIRT, bs)
    _assert_partitioned(kv, n2, kvp, tok)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
