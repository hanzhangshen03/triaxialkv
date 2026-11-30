"""
CPU-only unit tests for kv_cache_capture_hook.

These exercise the per-request cached/extend slicing logic with mock objects
(no model, no GPU, no distributed init). Regressions covered:

- The cached-prefix length must come from the batch's extend_prefix_lens_cpu
  (= len(prefix_indices)) and NOT from req.seqlen (the full prompt+output
  length), which overcounts under chunked prefill and pulls garbage / out-of-
  range slots out of the KV pool.
- The hook reads (q, k, v, forward_batch) from the attention module's inputs
  (post-QK-norm, post-RoPE). qkv_proj targets, whose output is pre-RoPE, are
  rejected.
"""

import os
import tempfile
import unittest

import torch

from sglang.srt.debug_utils import kv_cache_capture_hook as hook_mod
from sglang.srt.debug_utils.kv_cache_capture_hook import kv_cache_capture_hook_factory
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="stage-a-test-cpu", nightly=True)

NUM_KV_HEADS = 2
HEAD_DIM = 4
GQA_RATIO = 2
NUM_Q_HEADS = NUM_KV_HEADS * GQA_RATIO
Q_SIZE = NUM_Q_HEADS * HEAD_DIM
KV_SIZE = NUM_KV_HEADS * HEAD_DIM
NUM_SLOTS = 32
MAX_CTX = 64


class _FakeForwardMode:
    def is_decode(self):
        return False


class _FakeReq:
    def __init__(self, rid, fill_ids, seqlen):
        self.rid = rid
        self.full_untruncated_fill_ids = fill_ids
        # Intentionally the FULL prompt length; the hook must NOT rely on it.
        self.seqlen = seqlen


class _FakeKVPool:
    def __init__(self, k_buffer, v_buffer):
        self._k = k_buffer
        self._v = v_buffer

    def get_key_buffer(self, layer_id):
        return self._k

    def get_value_buffer(self, layer_id):
        return self._v


class _FakeReqToTokenPool:
    def __init__(self, req_to_token):
        self.req_to_token = req_to_token


class _FakeAttnBackend:
    """Stands in for the attention backend the hook reads the pools from."""

    def __init__(self, token_to_kv_pool, req_to_token_pool):
        self.token_to_kv_pool = token_to_kv_pool
        self.req_to_token_pool = req_to_token_pool


class _FakeForwardBatch:
    pass


def _make_kv_buffers():
    # k_buffer[slot, head, dim] == slot ; v_buffer == slot + 1000.
    # This makes the slot ids actually read identifiable from the saved values.
    slot_vals = torch.arange(NUM_SLOTS, dtype=torch.float32).view(NUM_SLOTS, 1, 1)
    k_buffer = slot_vals.expand(NUM_SLOTS, NUM_KV_HEADS, HEAD_DIM).contiguous()
    v_buffer = (slot_vals + 1000).expand(NUM_SLOTS, NUM_KV_HEADS, HEAD_DIM).contiguous()
    return k_buffer, v_buffer


def _make_attn_inputs(ext_len):
    """Flat (q, k, v) as the attention module receives them.

    k extend rows == 100 + t ; v extend rows == 2000 + t ;
    q rows == 10 * q_head + t, so the head grouping is identifiable.
    """
    t = torch.arange(ext_len, dtype=torch.float32).view(ext_len, 1)
    k = (100 + t).expand(ext_len, KV_SIZE).contiguous()
    v = (2000 + t).expand(ext_len, KV_SIZE).contiguous()
    head = torch.arange(NUM_Q_HEADS, dtype=torch.float32).view(1, NUM_Q_HEADS, 1)
    q = (10 * head + t.view(ext_len, 1, 1)).expand(ext_len, NUM_Q_HEADS, HEAD_DIM)
    return q.reshape(ext_len, Q_SIZE), k, v


def _make_config(output_dir, capture_q=False):
    return {
        "output_dir": output_dir,
        "layer_label": "layer_0",
        "layer_id": 0,
        "q_size": Q_SIZE,
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "capture_q": capture_q,
        "heads": "all",
    }


def _run_capture(
    output_dir, *, cached_len, ext_len, prefix_slots, seqlen, capture_q=False
):
    """Build a fake forward batch, fire the hook once, return the saved dict."""
    k_buffer, v_buffer = _make_kv_buffers()

    req_to_token = torch.zeros(1, MAX_CTX, dtype=torch.long)
    # Real prefix slots live at [:cached_len]. Everything past that is filler
    # that a correct hook must never read (mirrors unwritten future chunks).
    if cached_len > 0:
        req_to_token[0, :cached_len] = torch.tensor(prefix_slots, dtype=torch.long)
    req_to_token[0, cached_len:] = 20  # arbitrary in-range filler

    fb = _FakeForwardBatch()
    fb.reqs = [_FakeReq("r0", list(range(cached_len + ext_len)), seqlen)]
    fb.extend_seq_lens_cpu = [ext_len]
    fb.extend_prefix_lens_cpu = [cached_len]
    fb.req_pool_indices = torch.tensor([0])
    fb.forward_mode = _FakeForwardMode()
    backend = _FakeAttnBackend(
        _FakeKVPool(k_buffer, v_buffer), _FakeReqToTokenPool(req_to_token)
    )

    # model=None: we drive the hook directly with the attention module's
    # positional inputs (q, k, v, forward_batch); the pools come from the
    # active forward context, as in a real forward pass.
    hook = kv_cache_capture_hook_factory(
        _make_config(output_dir, capture_q), model=None, module_name=None
    )
    q, k, v = _make_attn_inputs(ext_len)
    with forward_context(ForwardContext(attn_backend=backend)):
        hook(None, (q, k, v, fb), None)

    path = os.path.join(output_dir, "layer_0", "capture_00000.pt")
    return torch.load(path)


class TestKVCacheCaptureHook(CustomTestCase):
    def tearDown(self):
        hook_mod._shared_state["forward_batch"] = None

    def test_chunked_prefill_uses_prefix_lens_not_seqlen(self):
        """
        Non-final chunk: cached prefix is 4 tokens, extend is 3, but the full
        prompt (seqlen) is 10. The hook must capture exactly 4 + 3 = 7 rows
        using the real prefix slots — not 10 - 3 = 7-cached-from-seqlen which
        would read past the written slots.
        """
        with tempfile.TemporaryDirectory() as d:
            saved = _run_capture(
                d, cached_len=4, ext_len=3, prefix_slots=[5, 6, 7, 8], seqlen=10
            )

        k_full = saved["k_full_head0_per_req"][0]
        v_full = saved["v_full_head0_per_req"][0]

        # full_seq_len == cached_len + ext_len, independent of seqlen==10.
        self.assertEqual(k_full.shape, (7, HEAD_DIM))
        self.assertEqual(saved["extend_lens_per_req"], [3])
        self.assertEqual(len(saved["fill_ids_per_req"][0]), 7)

        # Cached rows must be exactly the prefix slots [5,6,7,8], then the
        # three extend rows [100,101,102]. Per-row constant by construction.
        self.assertEqual(k_full[:, 0].tolist(), [5, 6, 7, 8, 100, 101, 102])
        self.assertEqual(v_full[:, 0].tolist(), [1005, 1006, 1007, 1008, 2000, 2001, 2002])

    def test_fresh_prefill_no_cache(self):
        """cached_len == 0: only the extend rows are captured."""
        with tempfile.TemporaryDirectory() as d:
            saved = _run_capture(
                d, cached_len=0, ext_len=3, prefix_slots=[], seqlen=3
            )

        k_full = saved["k_full_head0_per_req"][0]
        self.assertEqual(k_full.shape, (3, HEAD_DIM))
        self.assertEqual(k_full[:, 0].tolist(), [100, 101, 102])

    def test_capture_q_groups_q_heads_by_kv_head(self):
        """Q is extend-only and grouped (ext, gqa_ratio, head_dim) per KV head."""
        with tempfile.TemporaryDirectory() as d:
            saved = _run_capture(
                d,
                cached_len=4,
                ext_len=3,
                prefix_slots=[5, 6, 7, 8],
                seqlen=10,
                capture_q=True,
            )

        for kv_head in range(NUM_KV_HEADS):
            q_ext = saved[f"q_extend_heads{kv_head}_per_req"][0]
            self.assertEqual(q_ext.shape, (3, GQA_RATIO, HEAD_DIM))
            # KV head h owns Q heads [h*gqa, (h+1)*gqa); rows are 10*q_head + t.
            first_q_head = kv_head * GQA_RATIO
            self.assertEqual(
                q_ext[:, :, 0].tolist(),
                [
                    [10 * (first_q_head + j) + t for j in range(GQA_RATIO)]
                    for t in range(3)
                ],
            )

    def test_qkv_proj_target_is_rejected(self):
        """qkv_proj output is pre-QK-norm/pre-RoPE; the factory must refuse it."""
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                kv_cache_capture_hook_factory(
                    _make_config(d),
                    model=None,
                    module_name="model.layers.0.self_attn.qkv_proj",
                )


if __name__ == "__main__":
    unittest.main()
