#!/usr/bin/env python3
"""Kernel-level accuracy tests for the mixed-bitwidth hybrid prefill path.

Validates two things:

  1. The fused gather+dequant kernels in
     `triton_ops/gather_dequant_mixed_bw.py` produce a dense FP16 prefix
     tensor that matches `pool.get_kv_buffer(layer_id)[kv_indices]` (the
     authoritative FP16 dequant path used elsewhere in the test suite).

  2. The full hybrid prefill path (gather+dequant → FlashInfer ragged
     prefix attention + ragged new-tokens self-attention → `merge_state`)
     produces an attention output that matches a torch reference computed
     on the same dequantized prefix.
"""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.merge_state import merge_state
from sglang.srt.layers.attention.triton_ops.gather_dequant_mixed_bw import (
    gather_dequant_int2_kv,
    gather_dequant_int4_kv,
)
from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import MixedBitwidthKVPool

import os

NUM_Q_HEADS = int(os.environ.get("MIXED_BW_TEST_Q_HEADS", "16"))
NUM_KV_HEADS = int(os.environ.get("MIXED_BW_TEST_KV_HEADS", "4"))
HEAD_DIM = int(os.environ.get("MIXED_BW_TEST_HEAD_DIM", "128"))
PAGE_SIZE = 32


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for hybrid prefill kernel tests",
)


def _flashinfer_available() -> bool:
    try:
        import flashinfer  # noqa: F401

        return True
    except ImportError:
        return False


def _make_pool(size_2bit: int, size_4bit: int) -> MixedBitwidthKVPool:
    return MixedBitwidthKVPool(
        size_2bit=size_2bit,
        size_4bit=size_4bit,
        page_size=PAGE_SIZE,
        dtype=torch.float16,
        head_num=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        layer_num=1,
        device="cuda",
        per_channel_keys=True,
    )


def _build_mixed_locs(pool: MixedBitwidthKVPool, batch: int, prefix_len: int):
    """First PAGE_SIZE tokens per request go to INT2, the rest to INT4."""
    int2_per_seq = PAGE_SIZE
    int4_per_seq = prefix_len - int2_per_seq
    assert int4_per_seq > 0

    locs = []
    next_2 = 0
    next_4 = 0
    for _ in range(batch):
        seq_2 = torch.arange(
            next_2, next_2 + int2_per_seq, dtype=torch.int64, device="cuda"
        )
        seq_4 = pool.virt_offset + torch.arange(
            next_4, next_4 + int4_per_seq, dtype=torch.int64, device="cuda"
        )
        locs.append(torch.cat([seq_2, seq_4], dim=0))
        next_2 += int2_per_seq
        next_4 += int4_per_seq

    return torch.cat(locs, dim=0)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a2 = a.float().reshape(-1, a.shape[-1])
    b2 = b.float().reshape(-1, b.shape[-1])
    return torch.nn.functional.cosine_similarity(a2, b2, dim=-1).mean().item()


def _populate_mixed_prefix(
    pool: MixedBitwidthKVPool,
    layer,
    batch: int,
    prefix_len: int,
    seed: int,
):
    """Allocate locations + write a random prefix into the mixed-bw pool.

    Returns the kv_indices (in the mixed-bw virtual index space) and the
    raw FP16 K/V that were stored (caller can use these only as ground
    truth — the pool quantizes them on write).
    """
    torch.manual_seed(seed)
    total_prefix = batch * prefix_len

    kv_indices = _build_mixed_locs(pool, batch, prefix_len)

    k_prefix = torch.randn(
        total_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    v_prefix = torch.randn(
        total_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )

    pool.set_kv_buffer(
        layer,
        kv_indices,
        k_prefix,
        v_prefix,
        bitwidth_mask=torch.ones(
            total_prefix, dtype=torch.int32, device="cuda"
        ),
    )
    return kv_indices, k_prefix, v_prefix


def _gather_prefix_via_hybrid_kernels(
    pool: MixedBitwidthKVPool,
    layer_id: int,
    kv_indices: torch.Tensor,
):
    """Run the same gather+dequant call sequence the hybrid backend uses."""
    num_prefix = int(kv_indices.shape[0])
    k_out = torch.empty(
        (num_prefix, NUM_KV_HEADS, HEAD_DIM),
        dtype=torch.float16,
        device="cuda",
    )
    v_out = torch.empty(
        (num_prefix, NUM_KV_HEADS, HEAD_DIM),
        dtype=torch.float16,
        device="cuda",
    )

    (
        k2_buf,
        k2_scale_zp,
        v2_buf,
        v2_scale_zp,
        k4_buf,
        k4_scale_zp,
        v4_buf,
        v4_scale_zp,
    ) = pool.get_raw_kv_buffers(layer_id)

    # Self-filtering gather: each kernel reads the full partitioned kv_indices
    # and processes only its own bitwidth, writing to row == kv_indices position.
    gather_dequant_int2_kv(
        kv_indices,
        pool.virt_offset,
        num_prefix,
        k2_buf,
        k2_scale_zp,
        v2_buf,
        v2_scale_zp,
        k_out,
        v_out,
        page_size=pool.page_size,
        head_dim=HEAD_DIM,
    )
    gather_dequant_int4_kv(
        kv_indices,
        pool.virt_offset,
        num_prefix,
        k4_buf,
        k4_scale_zp,
        v4_buf,
        v4_scale_zp,
        k_out,
        v_out,
        head_dim=HEAD_DIM,
    )
    return k_out, v_out


def test_hybrid_gather_dequant_matches_fp16_fallback():
    """The fused gather+dequant kernels must match `pool.get_kv_buffer`.

    `pool.get_kv_buffer` is the authoritative FP16 dequant path used by
    every other backend test in this file, so anything bit-exact-ish to
    that is correct.
    """
    batch_size = 2
    prefix_len = 96  # 32 INT2 + 64 INT4 per request

    pool = _make_pool(size_2bit=256, size_4bit=512)
    layer = SimpleNamespace(layer_id=0)

    kv_indices, _, _ = _populate_mixed_prefix(
        pool, layer, batch_size, prefix_len, seed=17
    )

    k_hybrid, v_hybrid = _gather_prefix_via_hybrid_kernels(
        pool, layer.layer_id, kv_indices
    )

    k_fp16, v_fp16 = pool.get_kv_buffer(layer.layer_id)
    k_ref = k_fp16[kv_indices]
    v_ref = v_fp16[kv_indices]

    k_max_err = (k_hybrid.float() - k_ref.float()).abs().max().item()
    v_max_err = (v_hybrid.float() - v_ref.float()).abs().max().item()
    k_cos = _cos_sim(k_hybrid, k_ref)
    v_cos = _cos_sim(v_hybrid, v_ref)

    # The hybrid kernels and `pool.get_kv_buffer` both dequant the same
    # quantized buffers — the result should be bit-exact (or nearly so).
    assert k_max_err < 1e-3, f"K hybrid vs fp16 fallback max err: {k_max_err}"
    assert v_max_err < 1e-3, f"V hybrid vs fp16 fallback max err: {v_max_err}"
    assert k_cos > 0.999, f"K cos sim too low: {k_cos}"
    assert v_cos > 0.999, f"V cos sim too low: {v_cos}"


def test_hybrid_gather_dequant_int2_only():
    """All-INT2 prefix: int4 gather is a no-op, only int2 path runs."""
    batch_size = 2
    prefix_len = 64  # 64 INT2 tokens per request, no INT4
    int2_per_seq = prefix_len  # all int2
    total_prefix = batch_size * prefix_len

    pool = _make_pool(size_2bit=256, size_4bit=128)
    layer = SimpleNamespace(layer_id=0)

    torch.manual_seed(31)
    locs_list = []
    next_2 = 0
    for _ in range(batch_size):
        locs_list.append(
            torch.arange(
                next_2, next_2 + int2_per_seq, dtype=torch.int64, device="cuda"
            )
        )
        next_2 += int2_per_seq
    kv_indices = torch.cat(locs_list)

    k_prefix = torch.randn(
        total_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    v_prefix = torch.randn(
        total_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    pool.set_kv_buffer(
        layer,
        kv_indices,
        k_prefix,
        v_prefix,
        bitwidth_mask=torch.ones(
            total_prefix, dtype=torch.int32, device="cuda"
        ),
    )

    k_hybrid, v_hybrid = _gather_prefix_via_hybrid_kernels(
        pool, layer.layer_id, kv_indices
    )

    k_fp16, v_fp16 = pool.get_kv_buffer(layer.layer_id)
    k_ref = k_fp16[kv_indices]
    v_ref = v_fp16[kv_indices]

    assert (k_hybrid.float() - k_ref.float()).abs().max().item() < 1e-3
    assert (v_hybrid.float() - v_ref.float()).abs().max().item() < 1e-3


def test_hybrid_gather_dequant_int4_only():
    """All-INT4 prefix: int2 gather is a no-op, only int4 path runs."""
    batch_size = 2
    prefix_len = 96
    total_prefix = batch_size * prefix_len

    pool = _make_pool(size_2bit=64, size_4bit=512)
    layer = SimpleNamespace(layer_id=0)

    torch.manual_seed(53)
    locs_list = []
    next_4 = 0
    for _ in range(batch_size):
        locs_list.append(
            pool.virt_offset
            + torch.arange(
                next_4, next_4 + prefix_len, dtype=torch.int64, device="cuda"
            )
        )
        next_4 += prefix_len
    kv_indices = torch.cat(locs_list)

    k_prefix = torch.randn(
        total_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    v_prefix = torch.randn(
        total_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    pool.set_kv_buffer(
        layer,
        kv_indices,
        k_prefix,
        v_prefix,
        bitwidth_mask=torch.zeros(
            total_prefix, dtype=torch.int32, device="cuda"
        ),
    )

    k_hybrid, v_hybrid = _gather_prefix_via_hybrid_kernels(
        pool, layer.layer_id, kv_indices
    )

    k_fp16, v_fp16 = pool.get_kv_buffer(layer.layer_id)
    k_ref = k_fp16[kv_indices]
    v_ref = v_fp16[kv_indices]

    assert (k_hybrid.float() - k_ref.float()).abs().max().item() < 1e-3
    assert (v_hybrid.float() - v_ref.float()).abs().max().item() < 1e-3


def _run_hybrid_prefill(
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    sm_scale: float,
):
    """Replicate the hybrid backend forward_extend math against the given prefix.

    Two FlashInfer ragged calls (new-tokens causal self-attn + non-causal
    prefix attn) merged via `merge_state`. Same code path as
    `TritonAttnBackendMixedBWHybrid.forward_extend`.
    """
    from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper_new = BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
    wrapper_prefix = BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")

    wrapper_new.begin_forward(
        qo_indptr,
        qo_indptr,
        NUM_Q_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        q_data_type=torch.float16,
    )
    o_new, lse_new = wrapper_new.forward_return_lse(
        q_extend, k_extend, v_extend, causal=True, sm_scale=sm_scale
    )

    wrapper_prefix.begin_forward(
        qo_indptr,
        kv_indptr,
        NUM_Q_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        q_data_type=torch.float16,
    )
    o_prefix, lse_prefix = wrapper_prefix.forward_return_lse(
        q_extend, k_prefix, v_prefix, causal=False, sm_scale=sm_scale
    )

    o_hybrid, _ = merge_state(o_prefix, lse_prefix, o_new, lse_new)
    return o_hybrid


@pytest.mark.skipif(
    not _flashinfer_available(),
    reason="FlashInfer required for the hybrid prefill end-to-end test",
)
def test_hybrid_prefill_matches_torch_dequant_path():
    """The hybrid path with the Triton gather+dequant kernels must produce
    the *exact same* output as the same hybrid path with a torch-indexed
    FP16 prefix.

    This isolates correctness of the new gather+dequant kernels from any
    FlashInfer/Triton kernel-level numerical drift. If gather+dequant is
    correct, the two paths feed FlashInfer the same prefix and must agree
    bit-for-bit.
    """
    batch_size = 2
    prefix_len = 128  # 32 INT2 + 96 INT4 per request
    extend_len = 32
    total_extend = batch_size * extend_len
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    pool = _make_pool(size_2bit=256, size_4bit=512)
    layer = SimpleNamespace(layer_id=0)

    kv_indices, _, _ = _populate_mixed_prefix(
        pool, layer, batch_size, prefix_len, seed=23
    )

    torch.manual_seed(101)
    q_extend = torch.randn(
        total_extend, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    k_extend = torch.randn(
        total_extend, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    v_extend = torch.randn(
        total_extend, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )

    qo_indptr = torch.arange(
        0, (batch_size + 1) * extend_len, extend_len, dtype=torch.int32,
        device="cuda",
    )
    kv_indptr = torch.arange(
        0, (batch_size + 1) * prefix_len, prefix_len, dtype=torch.int32,
        device="cuda",
    )

    # Hybrid path with Triton gather+dequant.
    k_prefix_triton, v_prefix_triton = _gather_prefix_via_hybrid_kernels(
        pool, layer.layer_id, kv_indices
    )
    out_triton = _run_hybrid_prefill(
        k_prefix_triton, v_prefix_triton,
        q_extend, k_extend, v_extend,
        qo_indptr, kv_indptr, sm_scale,
    ).view(total_extend, NUM_Q_HEADS, HEAD_DIM)

    # Hybrid path with torch-indexed FP16 prefix (ground truth).
    k_fp16, v_fp16 = pool.get_kv_buffer(layer.layer_id)
    k_prefix_torch = k_fp16[kv_indices].contiguous()
    v_prefix_torch = v_fp16[kv_indices].contiguous()
    out_torch = _run_hybrid_prefill(
        k_prefix_torch, v_prefix_torch,
        q_extend, k_extend, v_extend,
        qo_indptr, kv_indptr, sm_scale,
    ).view(total_extend, NUM_Q_HEADS, HEAD_DIM)

    max_err = (out_triton.float() - out_torch.float()).abs().max().item()
    assert max_err < 1e-3, (
        f"hybrid path with Triton vs torch dequant disagrees: max_err={max_err}"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
