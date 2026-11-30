#!/usr/bin/env python3
"""
Test: batched_quantize_fp16_packed -> grouped decode attention kernel correctness.

Tests the full INT4 KV quantisation pipeline:
  1. Quantise FP16 KV using KVINT4QuantizeUtil.batched_quantize_fp16_packed
  2. Manually dequantise and verify roundtrip accuracy
  3. Run the grouped Triton decode attention kernel on the packed buffer
  4. Compare kernel output with FP16 reference attention (using dequantised KV)

Uses Qwen3-32B layer config:
  num_q_heads=64, num_kv_heads=8, head_dim=128, v_head_dim=128
  kv_group_num=8 (GQA)
"""

import math
import os

import torch
import triton

from sglang.srt.layers.attention.triton_ops.decode_attention_int4 import (
    decode_attention_fwd_grouped,
    decode_attention_fwd_int4,
    _decode_softmax_reducev_fwd,
)
from sglang.srt.layers.attention.triton_ops.decode_attention import (
    decode_attention_fwd_grouped as decode_attention_fwd_grouped_fp16,
    _decode_softmax_reducev_fwd as _decode_softmax_reducev_fwd_fp16,
)
from sglang.srt.layers.quantization.kvint4_utils import KVINT4QuantizeUtil

# ---------------------------------------------------------------------------
# Default: Qwen3-32B layer config. Override via env for other models, e.g.
# Qwen3.5-27B: KVINT4_TEST_Q_HEADS=24 KVINT4_TEST_KV_HEADS=4 KVINT4_TEST_HEAD_DIM=256
# ---------------------------------------------------------------------------
NUM_Q_HEADS = int(os.environ.get("KVINT4_TEST_Q_HEADS", "64"))
NUM_KV_HEADS = int(os.environ.get("KVINT4_TEST_KV_HEADS", "8"))
HEAD_DIM = int(os.environ.get("KVINT4_TEST_HEAD_DIM", "128"))
V_HEAD_DIM = int(os.environ.get("KVINT4_TEST_V_HEAD_DIM", str(HEAD_DIM)))
GROUP_SIZE = 32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def manual_dequant_fp16_packed(combined: torch.Tensor, group_size: int = GROUP_SIZE):
    """
    Manually dequantise the output of batched_quantize_fp16_packed.

    Layout per head (uint8):
      [packed_data : num_groups * (group_size // 2)]
      [scale_zp    : num_groups * 4]

    Scale/ZP are interleaved as fp16 pairs: [s0, z0, s1, z1, ...].
    Each int32 word contains scale (low 16 bits) and zp (high 16 bits).
    """
    b, m, total_bytes = combined.shape
    bytes_per_group = group_size // 2 + 4  # 16 + 4 = 20
    num_groups = total_bytes // bytes_per_group
    head_dim = num_groups * group_size
    packed_size = num_groups * (group_size // 2)

    # Split packed data and scale/zp regions
    packed_flat = combined[..., :packed_size]             # [B, M, 64]
    scale_zp_uint8 = combined[..., packed_size:]          # [B, M, 16]

    # Parse interleaved scale/zp: [s0, z0, s1, z1, ...] as fp16
    scale_zp_fp16 = scale_zp_uint8.contiguous().view(torch.float16)  # [B, M, 8]
    scales = scale_zp_fp16[..., 0::2]   # [B, M, num_groups]
    zps = scale_zp_fp16[..., 1::2]      # [B, M, num_groups]

    # Unpack two INT4 values from each uint8
    low = (packed_flat & 0x0F).to(torch.float16)           # even elements
    high = ((packed_flat >> 4) & 0x0F).to(torch.float16)   # odd elements

    # Interleave to recover original element ordering
    unpacked = torch.stack([low, high], dim=-1).reshape(b, m, head_dim)

    # Group-wise dequantisation: x = q_val * scale + zp
    unpacked_grouped = unpacked.view(b, m, num_groups, group_size)
    dequant = (
        unpacked_grouped.float()
        * scales.unsqueeze(-1).float()
        + zps.unsqueeze(-1).float()
    )
    return dequant.view(b, m, head_dim).to(torch.float16)


def fp16_reference_decode_attention(
    q: torch.Tensor,          # [batch, num_q_heads, head_dim]
    k: torch.Tensor,          # [total_tokens, num_kv_heads, head_dim]
    v: torch.Tensor,          # [total_tokens, num_kv_heads, v_head_dim]
    kv_indptr: torch.Tensor,  # [batch + 1]
    kv_indices: torch.Tensor, # [total_tokens]
    sm_scale: float,
):
    """Reference GQA decode attention computed in FP32."""
    batch = q.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    kv_group_num = num_q_heads // num_kv_heads
    v_head_dim = v.shape[2]

    o = torch.zeros(batch, num_q_heads, v_head_dim, dtype=torch.float32, device=q.device)

    for b in range(batch):
        start = kv_indptr[b].item()
        end = kv_indptr[b + 1].item()
        seq_idx = kv_indices[start:end]

        for h in range(num_q_heads):
            kv_h = h // kv_group_num
            q_vec = q[b, h].float()                    # [head_dim]
            k_seq = k[seq_idx, kv_h].float()           # [seq_len, head_dim]
            v_seq = v[seq_idx, kv_h].float()           # [seq_len, v_head_dim]

            scores = (q_vec @ k_seq.T) * sm_scale      # [seq_len]
            attn = torch.softmax(scores, dim=-1)        # [seq_len]
            o[b, h] = attn @ v_seq                      # [v_head_dim]

    return o.to(torch.float16)


def run_grouped_decode_kernel(
    q: torch.Tensor,          # [batch, num_q_heads, head_dim]
    k_packed: torch.Tensor,   # [total_tokens, num_kv_heads, packed_dim] uint8
    v_packed: torch.Tensor,   # [total_tokens, num_kv_heads, packed_dim] uint8
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
    group_size: int = GROUP_SIZE,
):
    """Run the two-stage grouped decode attention kernel."""
    batch = q.shape[0]
    num_q_heads = q.shape[1]
    seq_len = (kv_indptr[1] - kv_indptr[0]).item()  # assume uniform
    max_kv_splits = min(64, max(1, triton.cdiv(seq_len, 256)))

    Lv = (group_size * v_packed.shape[-1]) // (4 + group_size // 2)
    o = torch.empty(batch, num_q_heads, Lv, dtype=torch.float16, device=q.device)
    attn_logits = torch.empty(
        batch, num_q_heads, max_kv_splits, Lv,
        dtype=torch.float32, device=q.device,
    )
    attn_lse = torch.empty(
        batch, num_q_heads, max_kv_splits,
        dtype=torch.float32, device=q.device,
    )

    kv_splits_per_req = min(max_kv_splits, max(1, triton.cdiv(seq_len, 256)))
    num_kv_splits = torch.full(
        (batch,), kv_splits_per_req, dtype=torch.int32, device=q.device,
    )

    # Stage 1: grouped attention
    decode_attention_fwd_grouped(
        q,
        k_packed,
        k_packed.view(torch.int32),
        v_packed,
        v_packed.view(torch.int32),
        o,
        kv_indptr,
        kv_indices,
        attn_logits,
        attn_lse,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        logit_cap=0.0,
        quant_group_size=group_size,
    )

    # Stage 2: softmax reduce
    _decode_softmax_reducev_fwd(
        attn_logits,
        attn_lse,
        q,
        o,
        v_packed,
        kv_indptr,
        num_kv_splits,
        max_kv_splits,
        quant_group_size=group_size,
    )
    return o


def run_original_triton_decode_kernel(
    q: torch.Tensor,          # [batch, num_q_heads, head_dim]
    k_fp16: torch.Tensor,     # [total_tokens, num_kv_heads, head_dim] fp16
    v_fp16: torch.Tensor,     # [total_tokens, num_kv_heads, v_head_dim] fp16
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
):
    """Run the original FP16 Triton grouped decode attention kernel."""
    batch = q.shape[0]
    num_q_heads = q.shape[1]
    Lv = v_fp16.shape[-1]
    seq_len = (kv_indptr[1] - kv_indptr[0]).item()  # assume uniform
    max_kv_splits = min(64, max(1, triton.cdiv(seq_len, 256)))

    o = torch.empty(batch, num_q_heads, Lv, dtype=torch.float16, device=q.device)
    attn_logits = torch.empty(
        batch, num_q_heads, max_kv_splits, Lv,
        dtype=torch.float32, device=q.device,
    )
    attn_lse = torch.empty(
        batch, num_q_heads, max_kv_splits,
        dtype=torch.float32, device=q.device,
    )

    kv_splits_per_req = min(max_kv_splits, max(1, triton.cdiv(seq_len, 256)))
    num_kv_splits = torch.full(
        (batch,), kv_splits_per_req, dtype=torch.int32, device=q.device,
    )

    # Stage 1 + Stage 2 via the original FP16 grouped kernel
    decode_attention_fwd_grouped_fp16(
        q,
        k_fp16,
        v_fp16,
        o,
        kv_indptr,
        kv_indices,
        attn_logits,
        attn_lse,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        1.0,  # v_scale (fp16 reference: no dequant scale)
        logit_cap=0.0,
    )
    return o


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_quantize_dequantize_roundtrip():
    """
    Verify that batched_quantize_fp16_packed -> manual dequant
    preserves values within expected INT4 precision.
    """
    torch.manual_seed(42)
    total_tokens = 256

    k_fp16 = torch.randn(
        total_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda",
    )

    # Quantise
    k_packed = KVINT4QuantizeUtil.batched_quantize_fp16_packed(k_fp16, group_size=GROUP_SIZE)

    # Shape check
    expected_dim = (HEAD_DIM // GROUP_SIZE) * (GROUP_SIZE // 2 + 4)  # 4 * 20 = 80
    assert k_packed.shape == (total_tokens, NUM_KV_HEADS, expected_dim), (
        f"Expected shape {(total_tokens, NUM_KV_HEADS, expected_dim)}, got {k_packed.shape}"
    )

    # Dequantise
    k_dequant = manual_dequant_fp16_packed(k_packed, GROUP_SIZE)
    assert k_dequant.shape == k_fp16.shape

    # Accuracy metrics
    mse = torch.mean((k_fp16.float() - k_dequant.float()) ** 2).item()
    max_err = torch.max(torch.abs(k_fp16.float() - k_dequant.float())).item()
    cos_sim = (
        torch.nn.functional.cosine_similarity(
            k_fp16.float().reshape(-1, HEAD_DIM),
            k_dequant.float().reshape(-1, HEAD_DIM),
        )
        .mean()
        .item()
    )

    print(f"\n--- Quantise/Dequant roundtrip ---")
    print(f"  MSE:               {mse:.6f}")
    print(f"  Max error:         {max_err:.6f}")
    print(f"  Cosine similarity: {cos_sim:.6f}")

    assert cos_sim > 0.95, f"Cosine similarity too low: {cos_sim}"
    assert mse < 1.0, f"MSE too high: {mse}"


def test_decode_attention_correctness(
    batch_size: int = 4,
    seq_len: int = 128,
):
    """
    Compare the grouped decode attention kernel output with a pure-PyTorch
    FP16 reference computed on the manually-dequantised KV cache.

    Any deviation beyond FP16 rounding reveals a kernel bug.
    """
    torch.manual_seed(42)
    total_tokens = batch_size * seq_len
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    # Random data in FP16
    q = torch.randn(batch_size, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    k_fp16 = torch.randn(total_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    v_fp16 = torch.randn(total_tokens, NUM_KV_HEADS, V_HEAD_DIM, dtype=torch.float16, device="cuda")

    # Quantise
    k_packed = KVINT4QuantizeUtil.batched_quantize_fp16_packed(k_fp16, group_size=GROUP_SIZE)
    v_packed = KVINT4QuantizeUtil.batched_quantize_fp16_packed(v_fp16, group_size=GROUP_SIZE)

    # Dequantise for reference
    k_dequant = manual_dequant_fp16_packed(k_packed, GROUP_SIZE)
    v_dequant = manual_dequant_fp16_packed(v_packed, GROUP_SIZE)

    # Paging metadata (simple contiguous layout)
    kv_indptr = torch.arange(
        0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int32, device="cuda",
    )
    kv_indices = torch.arange(0, total_tokens, dtype=torch.int64, device="cuda")

    # --- Reference attention (dequantised FP16 KV) ---
    ref_out = fp16_reference_decode_attention(
        q, k_dequant, v_dequant, kv_indptr, kv_indices, sm_scale,
    )

    # --- Kernel attention (packed INT4 KV) ---
    kernel_out = run_grouped_decode_kernel(
        q, k_packed, v_packed, kv_indptr, kv_indices, sm_scale, GROUP_SIZE,
    )

    # --- Metrics ---
    diff = (ref_out.float() - kernel_out.float()).abs()
    mse = (diff ** 2).mean().item()
    max_err = diff.max().item()
    cos_sim = (
        torch.nn.functional.cosine_similarity(
            ref_out.float().reshape(-1, V_HEAD_DIM),
            kernel_out.float().reshape(-1, V_HEAD_DIM),
        )
        .mean()
        .item()
    )

    print(f"\n--- Decode attention: kernel vs dequant reference ---")
    print(f"  batch_size={batch_size}, seq_len={seq_len}")
    print(f"  MSE:               {mse:.6f}")
    print(f"  Max error:         {max_err:.6f}")
    print(f"  Cosine similarity: {cos_sim:.6f}")

    # --- Also compare with original FP16 (end-to-end pipeline accuracy) ---
    ref_out_fp16 = fp16_reference_decode_attention(
        q, k_fp16, v_fp16, kv_indptr, kv_indices, sm_scale,
    )
    diff_e2e = (ref_out_fp16.float() - kernel_out.float()).abs()
    mse_e2e = (diff_e2e ** 2).mean().item()
    cos_sim_e2e = (
        torch.nn.functional.cosine_similarity(
            ref_out_fp16.float().reshape(-1, V_HEAD_DIM),
            kernel_out.float().reshape(-1, V_HEAD_DIM),
        )
        .mean()
        .item()
    )

    print(f"\n--- End-to-end: kernel vs FP16 original ---")
    print(f"  MSE:               {mse_e2e:.6f}")
    print(f"  Cosine similarity: {cos_sim_e2e:.6f}")

    # The kernel-vs-dequant comparison should be very tight
    assert cos_sim > 0.99, (
        f"Kernel vs dequant-reference cosine sim too low: {cos_sim:.4f}. "
        f"This likely indicates a bug in the kernel's inline dequantisation."
    )
    # The end-to-end comparison includes quantisation loss
    assert cos_sim_e2e > 0.90, (
        f"End-to-end cosine sim too low: {cos_sim_e2e:.4f}"
    )


def test_decode_attention_mha(batch_size: int = 2, seq_len: int = 256, num_heads: int = 8):
    """decode_attention_fwd_int4 must handle MHA (kv_group_num == 1)."""
    torch.manual_seed(0)
    total_tokens = batch_size * seq_len
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    q = torch.randn(batch_size, num_heads, HEAD_DIM, dtype=torch.float16, device="cuda")
    k_packed = KVINT4QuantizeUtil.batched_quantize_fp16_packed(
        torch.randn(total_tokens, num_heads, HEAD_DIM, dtype=torch.float16, device="cuda"),
        group_size=GROUP_SIZE,
    )
    v_packed = KVINT4QuantizeUtil.batched_quantize_fp16_packed(
        torch.randn(total_tokens, num_heads, HEAD_DIM, dtype=torch.float16, device="cuda"),
        group_size=GROUP_SIZE,
    )
    kv_indptr = torch.arange(
        0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int32, device="cuda"
    )
    kv_indices = torch.arange(total_tokens, dtype=torch.int64, device="cuda")

    max_kv_splits = 2
    o = torch.empty(batch_size, num_heads, HEAD_DIM, dtype=torch.float16, device="cuda")
    attn_logits = torch.empty(
        batch_size, num_heads, max_kv_splits, HEAD_DIM, dtype=torch.float32, device="cuda"
    )
    attn_lse = torch.empty(
        batch_size, num_heads, max_kv_splits, dtype=torch.float32, device="cuda"
    )
    num_kv_splits = torch.full((batch_size,), max_kv_splits, dtype=torch.int32, device="cuda")
    decode_attention_fwd_int4(
        q, k_packed, k_packed.view(torch.int32), v_packed, v_packed.view(torch.int32),
        o, kv_indptr, kv_indices, attn_logits, attn_lse, num_kv_splits,
        max_kv_splits, sm_scale, quant_group_size=GROUP_SIZE,
    )

    ref = fp16_reference_decode_attention(
        q,
        manual_dequant_fp16_packed(k_packed, GROUP_SIZE),
        manual_dequant_fp16_packed(v_packed, GROUP_SIZE),
        kv_indptr,
        kv_indices,
        sm_scale,
    )
    torch.testing.assert_close(o, ref, atol=2e-2, rtol=2e-2)


def test_int4_vs_original_triton(
    batch_size: int = 4,
    seq_len: int = 128,
):
    """
    Compare the INT4 decode attention kernel against the original FP16 Triton
    decode attention kernel.

    Both kernels receive the same underlying data (the INT4 kernel gets the
    quantised/packed representation; the original Triton kernel gets the
    manually-dequantised FP16 tensors). Differences come from:
      1. INT4 quantisation noise (expected)
      2. Any kernel bugs (unexpected)

    We also compare the INT4 kernel against the original Triton kernel run on
    the *original* FP16 data (full end-to-end comparison).
    """
    torch.manual_seed(42)
    total_tokens = batch_size * seq_len
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    # Random data in FP16
    q = torch.randn(batch_size, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    k_fp16 = torch.randn(total_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    v_fp16 = torch.randn(total_tokens, NUM_KV_HEADS, V_HEAD_DIM, dtype=torch.float16, device="cuda")

    # Quantise
    k_packed = KVINT4QuantizeUtil.batched_quantize_fp16_packed(k_fp16, group_size=GROUP_SIZE)
    v_packed = KVINT4QuantizeUtil.batched_quantize_fp16_packed(v_fp16, group_size=GROUP_SIZE)

    # Dequantise for the original Triton kernel
    k_dequant = manual_dequant_fp16_packed(k_packed, GROUP_SIZE)
    v_dequant = manual_dequant_fp16_packed(v_packed, GROUP_SIZE)

    # Paging metadata (simple contiguous layout)
    kv_indptr = torch.arange(
        0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int32, device="cuda",
    )
    kv_indices = torch.arange(0, total_tokens, dtype=torch.int64, device="cuda")

    # --- Original Triton kernel on dequantised KV ---
    triton_dequant_out = run_original_triton_decode_kernel(
        q, k_dequant, v_dequant, kv_indptr, kv_indices, sm_scale,
    )

    # --- INT4 kernel on packed KV ---
    int4_out = run_grouped_decode_kernel(
        q, k_packed, v_packed, kv_indptr, kv_indices, sm_scale, GROUP_SIZE,
    )

    # --- Original Triton kernel on original FP16 KV ---
    triton_fp16_out = run_original_triton_decode_kernel(
        q, k_fp16, v_fp16, kv_indptr, kv_indices, sm_scale,
    )

    # --- Metrics: INT4 kernel vs original Triton on dequant KV ---
    diff_dq = (triton_dequant_out.float() - int4_out.float()).abs()
    mse_dq = (diff_dq ** 2).mean().item()
    max_err_dq = diff_dq.max().item()
    cos_sim_dq = (
        torch.nn.functional.cosine_similarity(
            triton_dequant_out.float().reshape(-1, V_HEAD_DIM),
            int4_out.float().reshape(-1, V_HEAD_DIM),
        )
        .mean()
        .item()
    )

    print(f"\n--- INT4 kernel vs original Triton (dequant KV) ---")
    print(f"  batch_size={batch_size}, seq_len={seq_len}")
    print(f"  MSE:               {mse_dq:.6f}")
    print(f"  Max error:         {max_err_dq:.6f}")
    print(f"  Cosine similarity: {cos_sim_dq:.6f}")

    # --- Metrics: INT4 kernel vs original Triton on original FP16 KV ---
    diff_e2e = (triton_fp16_out.float() - int4_out.float()).abs()
    mse_e2e = (diff_e2e ** 2).mean().item()
    max_err_e2e = diff_e2e.max().item()
    cos_sim_e2e = (
        torch.nn.functional.cosine_similarity(
            triton_fp16_out.float().reshape(-1, V_HEAD_DIM),
            int4_out.float().reshape(-1, V_HEAD_DIM),
        )
        .mean()
        .item()
    )

    print(f"\n--- INT4 kernel vs original Triton (FP16 KV, end-to-end) ---")
    print(f"  MSE:               {mse_e2e:.6f}")
    print(f"  Max error:         {max_err_e2e:.6f}")
    print(f"  Cosine similarity: {cos_sim_e2e:.6f}")

    # --- Bonus: original Triton on dequant vs original Triton on FP16 ---
    diff_quant = (triton_fp16_out.float() - triton_dequant_out.float()).abs()
    cos_sim_quant = (
        torch.nn.functional.cosine_similarity(
            triton_fp16_out.float().reshape(-1, V_HEAD_DIM),
            triton_dequant_out.float().reshape(-1, V_HEAD_DIM),
        )
        .mean()
        .item()
    )

    print(f"\n--- Quantisation-only loss (original Triton: FP16 vs dequant) ---")
    print(f"  MSE:               {(diff_quant ** 2).mean().item():.6f}")
    print(f"  Cosine similarity: {cos_sim_quant:.6f}")

    # The INT4 kernel vs original Triton on the same dequanted data should be tight.
    # Any large deviation means the INT4 kernel's inline dequant diverges.
    assert cos_sim_dq > 0.99, (
        f"INT4 kernel vs original Triton (dequant KV) cosine sim too low: {cos_sim_dq:.4f}. "
        f"This likely indicates a bug in the INT4 kernel's inline dequantisation."
    )
    # End-to-end includes quantisation loss
    assert cos_sim_e2e > 0.90, (
        f"INT4 kernel vs original Triton (FP16 KV) end-to-end cosine sim too low: {cos_sim_e2e:.4f}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Qwen3-32B INT4 KV decode attention correctness test")
    print(f"  num_q_heads={NUM_Q_HEADS}, num_kv_heads={NUM_KV_HEADS}")
    print(f"  head_dim={HEAD_DIM}, v_head_dim={V_HEAD_DIM}")
    print(f"  kv_group_num={NUM_Q_HEADS // NUM_KV_HEADS}")
    print(f"  group_size={GROUP_SIZE}")
    print("=" * 60)

    test_quantize_dequantize_roundtrip()
    print("\n[PASS] Quantise/dequant roundtrip test")

    test_decode_attention_correctness(batch_size=4, seq_len=128)
    print("\n[PASS] Decode attention correctness test (bs=4, seq=128)")

    test_decode_attention_correctness(batch_size=1, seq_len=512)
    print("\n[PASS] Decode attention correctness test (bs=1, seq=512)")

    test_int4_vs_original_triton(batch_size=4, seq_len=128)
    print("\n[PASS] INT4 vs original Triton test (bs=4, seq=128)")

    test_int4_vs_original_triton(batch_size=1, seq_len=512)
    print("\n[PASS] INT4 vs original Triton test (bs=1, seq=512)")

    print("\n" + "=" * 60)
    print("All tests passed.")
    print("=" * 60)
