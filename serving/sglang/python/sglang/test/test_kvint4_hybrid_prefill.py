"""Accuracy tests for the INT4 hybrid prefill path.

Covers the full ``TritonAttnBackendINT4Hybrid.forward_extend`` math:
quantize prefix into the packed pool -> ``gather_dequant_int4_packed_fp16``
-> FlashInfer ragged new-tokens self-attention (causal) + ragged prefix
attention (non-causal) -> ``merge_flashinfer_state``.

Unlike ``test_mixed_bw_hybrid_prefill``, the reference here is a *single*
torch softmax over [prefix ; new] computed independently of the hybrid
path, so errors that cancel between two hybrid runs (e.g. a log-base
mismatch between the LSEs being merged) are caught.

The dequant reference is written from the byte-layout spec with raw byte
ops, deliberately NOT reusing ``KVINT4QuantizeUtil`` on the read side.
"""

import math
import sys

import pytest
import torch

from sglang.srt.layers.attention.merge_state import merge_flashinfer_state
from sglang.srt.layers.attention.triton_ops.gather_dequant_int4 import (
    gather_dequant_int4_packed_fp16,
)
from sglang.srt.layers.quantization.kvint4_utils import KVINT4QuantizeUtil

NUM_Q_HEADS = 40
NUM_KV_HEADS = 8
HEAD_DIM = 128
GROUP_SIZE = 32
NUM_GROUPS = HEAD_DIM // GROUP_SIZE
ROW_BYTES = NUM_GROUPS * (GROUP_SIZE // 2 + 4)
GQA_GROUP = NUM_Q_HEADS // NUM_KV_HEADS
SM_SCALE = 1.0 / math.sqrt(HEAD_DIM)
LN2 = math.log(2.0)


def _flashinfer_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flashinfer  # noqa: F401

        return True
    except ImportError:
        return False


def _dequant_from_spec(packed_rows: torch.Tensor) -> torch.Tensor:
    """Independent dequant of (T, H, ROW_BYTES) uint8 rows -> (T, H, D) fp32.

    Layout per (token, head) row: bytes [0, 64) hold nibble pairs (byte i =
    elem[2i] low nibble, elem[2i+1] high nibble); bytes [64, 80) hold
    little-endian fp16 (scale, zp) pairs per quant group.
    """
    t, h, rb = packed_rows.shape
    assert rb == ROW_BYTES
    nib = packed_rows[..., : NUM_GROUPS * GROUP_SIZE // 2]
    low = (nib & 0x0F).to(torch.float32)
    high = (nib >> 4).to(torch.float32)
    meta = packed_rows[..., NUM_GROUPS * GROUP_SIZE // 2 :]
    meta_f16 = meta.contiguous().view(torch.float16).view(t, h, NUM_GROUPS, 2)
    scale = meta_f16[..., 0].to(torch.float32).repeat_interleave(GROUP_SIZE // 2, -1)
    zp = meta_f16[..., 1].to(torch.float32).repeat_interleave(GROUP_SIZE // 2, -1)
    out = torch.empty(t, h, HEAD_DIM, dtype=torch.float32, device=packed_rows.device)
    out[..., 0::2] = low * scale + zp
    out[..., 1::2] = high * scale + zp
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_merge_flashinfer_state_units():
    """merge_flashinfer_state fed log2-unit LSEs must equal one softmax over
    the concatenated scores. Catches any regression in the LSE unit
    conversion (merge_state itself blends with natural exp)."""
    torch.manual_seed(7)
    n, h, l1, l2, d = 64, NUM_Q_HEADS, 96, 48, HEAD_DIM
    s1 = torch.randn(n, h, l1, dtype=torch.float32, device="cuda")
    s2 = torch.randn(n, h, l2, dtype=torch.float32, device="cuda")
    v1 = torch.randn(n, h, l1, d, dtype=torch.float32, device="cuda")
    v2 = torch.randn(n, h, l2, d, dtype=torch.float32, device="cuda")

    o1 = torch.einsum("nhl,nhld->nhd", torch.softmax(s1, -1), v1)
    o2 = torch.einsum("nhl,nhld->nhd", torch.softmax(s2, -1), v2)
    lse1_log2 = torch.logsumexp(s1, -1) / LN2
    lse2_log2 = torch.logsumexp(s2, -1) / LN2

    merged, _ = merge_flashinfer_state(
        o1.to(torch.bfloat16), lse1_log2, o2.to(torch.bfloat16), lse2_log2
    )

    s_full = torch.cat([s1, s2], dim=-1)
    v_full = torch.cat([v1, v2], dim=-2)
    ref = torch.einsum("nhl,nhld->nhd", torch.softmax(s_full, -1), v_full)

    max_err = (merged.float() - ref).abs().max().item()
    assert max_err < 2e-2, f"merged state deviates from full softmax: {max_err}"


@pytest.mark.skipif(
    not _flashinfer_available(), reason="FlashInfer + CUDA required"
)
def test_flashinfer_lse_is_log2():
    """Canary pinning FlashInfer's forward_return_lse units to log2. If this
    fails after a FlashInfer upgrade, the conversion in
    merge_flashinfer_state must be revisited."""
    from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

    torch.manual_seed(11)
    n = 32
    q = torch.randn(n, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(n, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(n, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    indptr = torch.tensor([0, n], dtype=torch.int32, device="cuda")

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
    wrapper.begin_forward(
        indptr, indptr, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM,
        q_data_type=torch.bfloat16,
    )
    _, lse = wrapper.forward_return_lse(q, k, v, causal=False, sm_scale=SM_SCALE)

    ref_ln = torch.empty(n, NUM_Q_HEADS, dtype=torch.float32, device="cuda")
    for hq in range(NUM_Q_HEADS):
        hk = hq // GQA_GROUP
        s = (q[:, hq].float() @ k[:, hk].float().T) * SM_SCALE
        ref_ln[:, hq] = torch.logsumexp(s, dim=-1)

    err_log2 = (lse - ref_ln / LN2).abs().max().item()
    assert err_log2 < 1e-2, (
        f"FlashInfer LSE no longer matches log2 units (err={err_log2}); "
        "update merge_flashinfer_state's conversion"
    )


@pytest.mark.skipif(
    not _flashinfer_available(), reason="FlashInfer + CUDA required"
)
def test_int4_hybrid_prefill_matches_full_attention():
    """Full hybrid prefill path vs an independent single-softmax reference.

    Ragged batch includes an empty-prefix request (extend_no_prefix rows
    coexisting with prefix rows), scattered pool slots, and long prefixes.
    """
    from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

    torch.manual_seed(0)
    prefix_lens = [257, 0, 1023]
    new_lens = [64, 33, 7]
    bs = len(prefix_lens)
    tot_prefix, tot_new = sum(prefix_lens), sum(new_lens)
    pool_size = 8192

    k_prefix = torch.randn(
        tot_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    v_prefix = torch.randn(
        tot_prefix, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    k_pool = torch.zeros(
        pool_size, NUM_KV_HEADS, ROW_BYTES, dtype=torch.uint8, device="cuda"
    )
    v_pool = torch.zeros_like(k_pool)
    slots = torch.randperm(pool_size, device="cuda")[:tot_prefix]
    k_pool[slots] = KVINT4QuantizeUtil.batched_quantize_fp16_packed(
        k_prefix, group_size=GROUP_SIZE
    )
    v_pool[slots] = KVINT4QuantizeUtil.batched_quantize_fp16_packed(
        v_prefix, group_size=GROUP_SIZE
    )

    q_new = torch.randn(
        tot_new, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    k_new = torch.randn(
        tot_new, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    v_new = torch.randn(
        tot_new, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )

    qo_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    qo_indptr[1:] = torch.cumsum(torch.tensor(new_lens, device="cuda"), 0)
    pfx_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    pfx_indptr[1:] = torch.cumsum(torch.tensor(prefix_lens, device="cuda"), 0)

    # --- hybrid path, mirroring TritonAttnBackendINT4Hybrid.forward_extend ---
    ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrap_new = BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
    wrap_pfx = BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")

    wrap_new.begin_forward(
        qo_indptr, qo_indptr, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM,
        q_data_type=torch.bfloat16,
    )
    o_new, lse_new = wrap_new.forward_return_lse(
        q_new, k_new, v_new, causal=True, sm_scale=SM_SCALE
    )

    wrap_pfx.begin_forward(
        qo_indptr, pfx_indptr, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM,
        q_data_type=torch.bfloat16,
    )
    k_gathered = gather_dequant_int4_packed_fp16(
        k_pool, slots, head_dim=HEAD_DIM, out_dtype=torch.bfloat16
    )
    v_gathered = gather_dequant_int4_packed_fp16(
        v_pool, slots, head_dim=HEAD_DIM, out_dtype=torch.bfloat16
    )
    o_pfx, lse_pfx = wrap_pfx.forward_return_lse(
        q_new, k_gathered, v_gathered, causal=False, sm_scale=SM_SCALE
    )

    o_hybrid, _ = merge_flashinfer_state(o_pfx, lse_pfx, o_new, lse_new)

    # --- independent reference: one softmax over [prefix ; new] ---
    k_pfx_ref = _dequant_from_spec(k_pool[slots])
    v_pfx_ref = _dequant_from_spec(v_pool[slots])
    ref = torch.empty(tot_new, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float32, device="cuda")
    for b in range(bs):
        p0, p1 = pfx_indptr[b].item(), pfx_indptr[b + 1].item()
        n0, n1 = qo_indptr[b].item(), qo_indptr[b + 1].item()
        nl, pl = n1 - n0, p1 - p0
        kb = torch.cat([k_pfx_ref[p0:p1], k_new[n0:n1].float()], dim=0)
        vb = torch.cat([v_pfx_ref[p0:p1], v_new[n0:n1].float()], dim=0)
        mask = torch.ones(nl, pl + nl, dtype=torch.bool, device="cuda")
        mask[:, pl:] = torch.tril(torch.ones(nl, nl, dtype=torch.bool, device="cuda"))
        for hq in range(NUM_Q_HEADS):
            hk = hq // GQA_GROUP
            s = (q_new[n0:n1, hq].float() @ kb[:, hk].T) * SM_SCALE
            s = s.masked_fill(~mask, float("-inf"))
            ref[n0:n1, hq] = torch.softmax(s, dim=-1) @ vb[:, hk]

    diff = (o_hybrid.float() - ref).abs()
    cos = torch.nn.functional.cosine_similarity(
        o_hybrid.float().flatten(), ref.flatten(), dim=0
    ).item()
    # The hybrid path recomputes the prefix from bf16-rounded dequant and
    # merges two bf16-rounded partial outputs, so allow a few bf16 ULP.
    assert diff.max().item() < 3e-2, (
        f"hybrid prefill deviates from full attention: max={diff.max().item()}"
    )
    assert cos > 0.9999, f"cosine too low: {cos}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
