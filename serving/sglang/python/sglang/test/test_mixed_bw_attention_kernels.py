#!/usr/bin/env python3

import math
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd_grouped
from sglang.srt.layers.attention.triton_ops.decode_attention_mixed_bw import (
    decode_attention_fwd_mixed_bw,
)
from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import MixedBitwidthKVPool

import os

NUM_Q_HEADS = int(os.environ.get("MIXED_BW_TEST_Q_HEADS", "16"))
NUM_KV_HEADS = int(os.environ.get("MIXED_BW_TEST_KV_HEADS", "4"))
HEAD_DIM = int(os.environ.get("MIXED_BW_TEST_HEAD_DIM", "128"))
PAGE_SIZE = 32


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton kernel tests"
)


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


def _build_mixed_locs(pool: MixedBitwidthKVPool, batch: int, seq_len: int):
    # Per sequence: first 32 tokens INT2, remaining tokens INT4.
    # With BLOCK_N=64 this creates a mixed tile on CUDA.
    int2_per_seq = PAGE_SIZE
    int4_per_seq = seq_len - int2_per_seq
    assert int4_per_seq > 0

    locs = []
    next_2 = 0
    next_4 = 0
    for _ in range(batch):
        seq_2 = torch.arange(next_2, next_2 + int2_per_seq, dtype=torch.int64, device="cuda")
        seq_4 = pool.virt_offset + torch.arange(
            next_4, next_4 + int4_per_seq, dtype=torch.int64, device="cuda"
        )
        locs.append(torch.cat([seq_2, seq_4], dim=0))
        next_2 += int2_per_seq
        next_4 += int4_per_seq

    return torch.cat(locs, dim=0), int2_per_seq, int4_per_seq


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a2 = a.float().reshape(-1, a.shape[-1])
    b2 = b.float().reshape(-1, b.shape[-1])
    return torch.nn.functional.cosine_similarity(a2, b2, dim=-1).mean().item()


def test_mixed_bw_decode_matches_fp16_fallback():
    torch.manual_seed(7)

    batch_size = 2
    seq_len = 96
    total_tokens = batch_size * seq_len
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    pool = _make_pool(size_2bit=256, size_4bit=512)
    layer = SimpleNamespace(layer_id=0)

    kv_locs, _, _ = _build_mixed_locs(pool, batch_size, seq_len)

    k_cache = torch.randn(total_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    v_cache = torch.randn(total_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")

    # Force mixed routing path (INT2 + INT4)
    pool.set_kv_buffer(
        layer,
        kv_locs,
        k_cache,
        v_cache,
        bitwidth_mask=torch.ones(total_tokens, dtype=torch.int32, device="cuda"),
    )

    q = torch.randn(batch_size, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    kv_indptr = torch.arange(
        0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int32, device="cuda"
    )
    kv_indices = kv_locs

    max_kv_splits = 4
    num_kv_splits = torch.full((batch_size,), 1, dtype=torch.int32, device="cuda")

    # Mixed kernel
    (
        k2_buf,
        k2_scale_zp,
        v2_buf,
        v2_scale_zp,
        k4_buf,
        k4_scale_zp,
        v4_buf,
        v4_scale_zp,
    ) = pool.get_raw_kv_buffers(layer.layer_id)
    # Decode takes the fused uint8 V2 buffer (packed data + trailing scale/zp).
    v2_combined = pool.get_v2_combined_buffer(layer.layer_id)

    out_mixed = torch.empty(batch_size, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    attn_logits_m = torch.empty(
        batch_size, NUM_Q_HEADS, max_kv_splits, HEAD_DIM, dtype=torch.float32, device="cuda"
    )
    attn_lse_m = torch.empty(
        batch_size, NUM_Q_HEADS, max_kv_splits, dtype=torch.float32, device="cuda"
    )

    n_2bit_per_req = torch.full(
        (batch_size,), PAGE_SIZE, dtype=torch.int32, device="cuda"
    )

    decode_attention_fwd_mixed_bw(
        q,
        k2_buf,
        k2_scale_zp,
        v2_combined,
        k4_buf,
        k4_scale_zp,
        v4_buf,
        v4_scale_zp,
        out_mixed,
        kv_indptr,
        kv_indices,
        attn_logits_m,
        attn_lse_m,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        pool.virt_offset,
        pool.page_size,
        n_2bit_per_req=n_2bit_per_req,
    )

    # FP16 fallback path using dequantized shared buffers
    k_fp16, v_fp16 = pool.get_kv_buffer(layer.layer_id)
    out_ref = torch.empty_like(out_mixed)
    attn_logits_r = torch.empty_like(attn_logits_m)
    attn_lse_r = torch.empty_like(attn_lse_m)

    decode_attention_fwd_grouped(
        q,
        k_fp16,
        v_fp16,
        out_ref,
        kv_indptr,
        kv_indices,
        attn_logits_r,
        attn_lse_r,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        v_scale=1.0,
        logit_cap=0.0,
    )

    cos = _cos_sim(out_mixed, out_ref)
    max_err = (out_mixed.float() - out_ref.float()).abs().max().item()

    assert cos > 0.995, f"decode cosine similarity too low: {cos:.6f}"
    assert max_err < 0.06, f"decode max error too high: {max_err:.6f}"


def test_mixed_bw_decode_many_2bit_tokens():
    """Regression: many 2-bit tokens must not starve INT4 splits.

    With max_kv_splits=4 and 256 INT2 tokens (ceil(256/32)=8 > 4), a naive
    split assignment gives all 4 splits to INT2 and leaves 0 for INT4, so
    INT4 attention would be missing entirely → wrong output.
    """
    torch.manual_seed(42)

    batch_size = 2
    int2_per_seq = PAGE_SIZE * 4  # 128 tokens  (ceil(128/32)=4 splits wanted)
    int4_per_seq = PAGE_SIZE * 2  # 64 tokens
    seq_len = int2_per_seq + int4_per_seq
    total_tokens = batch_size * seq_len
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    pool = _make_pool(size_2bit=int2_per_seq * batch_size + 64,
                      size_4bit=int4_per_seq * batch_size + 64)
    layer = SimpleNamespace(layer_id=0)

    # Build locations: first int2_per_seq INT2, then int4_per_seq INT4
    locs_list = []
    next_2, next_4 = 0, 0
    for _ in range(batch_size):
        seq_2 = torch.arange(next_2, next_2 + int2_per_seq, dtype=torch.int64, device="cuda")
        seq_4 = pool.virt_offset + torch.arange(
            next_4, next_4 + int4_per_seq, dtype=torch.int64, device="cuda"
        )
        locs_list.append(torch.cat([seq_2, seq_4]))
        next_2 += int2_per_seq
        next_4 += int4_per_seq
    kv_locs = torch.cat(locs_list)

    k_cache = torch.randn(total_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    v_cache = torch.randn(total_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    pool.set_kv_buffer(
        layer, kv_locs, k_cache, v_cache,
        bitwidth_mask=torch.ones(total_tokens, dtype=torch.int32, device="cuda"),
    )

    q = torch.randn(batch_size, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    kv_indptr = torch.arange(
        0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int32, device="cuda"
    )

    max_kv_splits = 4  # Small budget — triggers the exhaustion bug
    num_kv_splits = torch.full((batch_size,), 1, dtype=torch.int32, device="cuda")
    n_2bit_per_req = torch.full(
        (batch_size,), int2_per_seq, dtype=torch.int32, device="cuda"
    )

    (
        k2_buf, k2_scale_zp, v2_buf, v2_scale_zp,
        k4_buf, k4_scale_zp, v4_buf, v4_scale_zp,
    ) = pool.get_raw_kv_buffers(layer.layer_id)
    # Decode takes the fused uint8 V2 buffer (packed data + trailing scale/zp).
    v2_combined = pool.get_v2_combined_buffer(layer.layer_id)

    out_mixed = torch.empty(batch_size, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    attn_logits = torch.empty(
        batch_size, NUM_Q_HEADS, max_kv_splits, HEAD_DIM, dtype=torch.float32, device="cuda"
    )
    attn_lse = torch.empty(
        batch_size, NUM_Q_HEADS, max_kv_splits, dtype=torch.float32, device="cuda"
    )

    decode_attention_fwd_mixed_bw(
        q,
        k2_buf, k2_scale_zp, v2_combined,
        k4_buf, k4_scale_zp, v4_buf, v4_scale_zp,
        out_mixed,
        kv_indptr, kv_locs,
        attn_logits, attn_lse,
        num_kv_splits, max_kv_splits,
        sm_scale,
        pool.virt_offset, pool.page_size,
        n_2bit_per_req=n_2bit_per_req,
    )

    # FP16 reference
    k_fp16, v_fp16 = pool.get_kv_buffer(layer.layer_id)
    out_ref = torch.empty_like(out_mixed)
    attn_logits_r = torch.empty_like(attn_logits)
    attn_lse_r = torch.empty_like(attn_lse)

    decode_attention_fwd_grouped(
        q, k_fp16, v_fp16, out_ref,
        kv_indptr, kv_locs,
        attn_logits_r, attn_lse_r,
        num_kv_splits, max_kv_splits,
        sm_scale, v_scale=1.0, logit_cap=0.0,
    )

    cos = _cos_sim(out_mixed, out_ref)
    max_err = (out_mixed.float() - out_ref.float()).abs().max().item()

    assert cos > 0.99, f"decode (many 2bit) cosine similarity too low: {cos:.6f}"
    assert max_err < 0.1, f"decode (many 2bit) max error too high: {max_err:.6f}"
