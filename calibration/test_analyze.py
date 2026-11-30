"""Correctness tests for the per-request KV calibration analyzer.

Covers:
  1. attn_probs causal mask with q_offset (Q over extend, K over full)
  2. _is_instruction_tag classifies INSTRUCTION-semantic tags only
  3. aggregate_counts_per_tag — median for INSTRUCTION, sum for others
  4. _dedup_by_rid — longest fill_ids per rid wins, across capture files
  5. End-to-end on synthetic captures: analyze_layer + to_json + load_and_aggregate

Run:
    python calibration/test_analyze.py
Exits non-zero on any failure.
"""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze_attention_perturbation import (
    _dedup_by_rid,
    _is_instruction_tag,
    aggregate_counts_per_tag,
    analyze_layer,
    attn_probs,
    to_json,
)
from allocate_bitwidth import load_and_aggregate
from tagger import ModalityAxis, SemanticAxis, Tag, TimeAxis


def _check(name: str, cond: bool, detail: str = "") -> None:
    assert cond, f"{name}   {detail}"
    print(f"  ok   {name}")


# ---------------------------------------------------------------------------
# 1. attn_probs with prefix offset
# ---------------------------------------------------------------------------

def test_attn_probs_causal_with_offset():
    print("\n[1] attn_probs causal mask with q_offset")
    torch.manual_seed(0)
    cached, extend, d = 4, 3, 8
    full = cached + extend
    k = torch.randn(full, d)
    q = torch.randn(extend, d)

    a = attn_probs(q.unsqueeze(1), k, q_offset=cached)[0]
    _check("shape (extend, full)", tuple(a.shape) == (extend, full),
           f"got {tuple(a.shape)}")
    # Row sums to 1 (softmax over allowed keys)
    row_sums = a.sum(dim=-1)
    _check("rows sum to 1", torch.allclose(row_sums, torch.ones(extend), atol=1e-5),
           f"got {row_sums.tolist()}")
    # Causal: q[i] (absolute pos cached+i) cannot attend past cached+i.
    for i in range(extend):
        absolute = cached + i
        # Allowed keys [0, absolute] should have nonzero mass; beyond is 0.
        beyond = a[i, absolute + 1:]
        _check(
            f"q[{i}] zero mass beyond pos {absolute}",
            torch.all(beyond == 0).item(),
            f"got {beyond.tolist()}",
        )

    # Square-causal degenerate case still works (legacy parity).
    n = 5
    k2 = torch.randn(n, d)
    q2 = torch.randn(n, d)
    a2 = attn_probs(q2.unsqueeze(1), k2, q_offset=0)[0]
    upper = a2.triu(diagonal=1)
    _check("square q_offset=0: upper triangle zero",
           torch.all(upper == 0).item())


# ---------------------------------------------------------------------------
# 2. INSTRUCTION-tag classification
# ---------------------------------------------------------------------------

def test_is_instruction_tag():
    print("\n[2] _is_instruction_tag")
    # Every INSTRUCTION-semantic tag should match, regardless of time/modality.
    for time in TimeAxis:
        for modality in ModalityAxis:
            code = Tag(time, modality, SemanticAxis.INSTRUCTION).to_int()
            _check(f"{Tag.from_int(code).name} → True", _is_instruction_tag(code))
    # Non-INSTRUCTION semantics should not match.
    for sem in SemanticAxis:
        if sem == SemanticAxis.INSTRUCTION:
            continue
        code = Tag(TimeAxis.OLDER, ModalityAxis.TEXT, sem).to_int()
        _check(f"{Tag.from_int(code).name} → False",
               not _is_instruction_tag(code))


# ---------------------------------------------------------------------------
# 3. aggregate_counts_per_tag — median vs sum
# ---------------------------------------------------------------------------

def test_aggregate_counts_per_tag():
    print("\n[3] aggregate_counts_per_tag")
    instr = Tag(TimeAxis.OLDER, ModalityAxis.TEXT, SemanticAxis.INSTRUCTION).to_int()
    plain = Tag(TimeAxis.OLDER, ModalityAxis.TEXT, SemanticAxis.USER_QUERY).to_int()
    cur_plain = Tag(TimeAxis.CURRENT, ModalityAxis.TEXT, SemanticAxis.USER_QUERY).to_int()

    # 4 requests, all see ~the same system prompt size, varied unique content.
    per_req = {
        "req_a": Counter({instr: 1000, plain: 200, cur_plain: 50}),
        "req_b": Counter({instr: 1000, plain: 300, cur_plain: 80}),
        "req_c": Counter({instr: 1002, plain: 150, cur_plain: 60}),  # tiny noise
        "req_d": Counter({instr: 998,  plain: 250, cur_plain: 70}),
    }
    out = aggregate_counts_per_tag(per_req)

    # INSTRUCTION → median
    _check("INSTRUCTION uses median", out[instr] == 1000.0,
           f"got {out[instr]}")
    # Other tags → sum
    _check("OLDER|USER_QUERY sums", out[plain] == 200 + 300 + 150 + 250,
           f"got {out[plain]}")
    _check("CURRENT|USER_QUERY sums", out[cur_plain] == 50 + 80 + 60 + 70,
           f"got {out[cur_plain]}")

    # Edge: tag missing from some requests counts as 0 in those.
    other_plain = Tag(TimeAxis.OLDER, ModalityAxis.TEXT, SemanticAxis.TOOL_CALL).to_int()
    per_req2 = {
        "a": Counter({other_plain: 10}),
        "b": Counter({}),  # missing → 0
        "c": Counter({other_plain: 20}),
    }
    out2 = aggregate_counts_per_tag(per_req2)
    _check("absent-from-some-requests sums to 30",
           out2[other_plain] == 30.0, f"got {out2[other_plain]}")


# ---------------------------------------------------------------------------
# 4. _dedup_by_rid
# ---------------------------------------------------------------------------

def _make_capture(rids, fill_lens, extend_lens, head_id, head_dim, save_path):
    fill_ids = [torch.arange(L, dtype=torch.long) for L in fill_lens]
    k_per = [torch.randn(L, head_dim) for L in fill_lens]
    v_per = [torch.randn(L, head_dim) for L in fill_lens]
    q_per = [torch.randn(e, 1, head_dim) for e in extend_lens]
    payload = {
        "num_tokens": sum(extend_lens),
        "tp_rank": 0, "tp_size": 1, "layer_id": 0,
        "rids": list(rids),
        "fill_ids_per_req": fill_ids,
        "extend_lens_per_req": list(extend_lens),
        f"k_full_head{head_id}_per_req": k_per,
        f"v_full_head{head_id}_per_req": v_per,
        f"q_extend_heads{head_id}_per_req": q_per,
    }
    torch.save(payload, save_path)


def test_dedup_by_rid():
    print("\n[4] _dedup_by_rid")
    with tempfile.TemporaryDirectory() as td:
        ldir = Path(td) / "layer_0"
        ldir.mkdir()
        # Capture 0: rid_a sees 100 fill_ids, rid_b sees 200.
        _make_capture(["rid_a", "rid_b"], [100, 200], [50, 100], 0, 8,
                      ldir / "capture_00000.pt")
        # Capture 1: rid_a now sees 150 fill_ids (multi-turn), rid_c new at 80.
        _make_capture(["rid_a", "rid_c"], [150, 80], [50, 80], 0, 8,
                      ldir / "capture_00001.pt")
        # Capture 2: rid_a sees 120 (shorter — should NOT replace 150).
        _make_capture(["rid_a"], [120], [30], 0, 8, ldir / "capture_00002.pt")

        by_rid = _dedup_by_rid(str(ldir))
        _check("3 unique rids", len(by_rid) == 3,
               f"got {sorted(by_rid.keys())}")
        _check("rid_a took longest (150)",
               by_rid["rid_a"]["fill_ids"].shape[0] == 150,
               f"got {by_rid['rid_a']['fill_ids'].shape[0]}")
        _check("rid_b kept at 200",
               by_rid["rid_b"]["fill_ids"].shape[0] == 200)
        _check("rid_c kept at 80",
               by_rid["rid_c"]["fill_ids"].shape[0] == 80)
        _check("k_full has the right length for rid_a",
               by_rid["rid_a"]["k_full"][0].shape[0] == 150)
        _check("q_extend present", by_rid["rid_a"]["q_extend"] is not None)


# ---------------------------------------------------------------------------
# 5. End-to-end with synthetic captures
# ---------------------------------------------------------------------------

def _bracketed_token_ids() -> dict:
    """Pull the special-IDs we need from the Qwen3 tokenizer.

    test_tagger.py uses the canonical Qwen3 special token IDs; we mirror
    those here so the tagger emits the tags we expect.
    """
    return {
        "im_start": 151644,   # <|im_start|>
        "im_end":   151645,   # <|im_end|>
        "newline":  198,
        "eos":      151643,
    }


def _build_chat_ids(system_text_ids, user_text_ids, asst_text_ids) -> list[int]:
    """Build a Qwen3-style chat sequence so the tagger emits expected tags.

    Layout (per Qwen3 chat template):
      <|im_start|>system\\n{system}<|im_end|>\\n
      <|im_start|>user\\n{user}<|im_end|>\\n
      <|im_start|>assistant\\n{asst}<|im_end|>
    """
    sp = _bracketed_token_ids()
    # Role-name tokens. The tagger doesn't care about their exact IDs; it
    # only needs the role-name string. We use 'system'=8948, 'user'=872,
    # 'assistant'=77091 from Qwen tokenizer (matching test_tagger.py).
    SYSTEM, USER, ASST = 8948, 872, 77091
    out: list[int] = []
    for role, body in [(SYSTEM, system_text_ids),
                       (USER, user_text_ids),
                       (ASST, asst_text_ids)]:
        out += [sp["im_start"], role, sp["newline"]]
        out += list(body)
        out += [sp["im_end"], sp["newline"]]
    return out


def test_e2e_synthetic():
    print("\n[5] end-to-end on synthetic captures")
    torch.manual_seed(0)
    head_dim = 32
    head_id = 0

    # Common system prompt (long): 200 tokens. Each request also has unique
    # user/assistant content: ~80 tokens each. So per request:
    #   OLDER|TEXT|INSTRUCTION ≈ 200 (shared across requests)
    #   other tags from user/assistant turns ≈ 160 (per-request unique)
    sys_body = list(range(1000, 1200))                # 200 plain text IDs
    requests = []
    for i in range(4):
        user_body = list(range(2000 + i * 100, 2080 + i * 100))   # 80 unique
        asst_body = list(range(3000 + i * 100, 3080 + i * 100))   # 80 unique
        ids = _build_chat_ids(sys_body, user_body, asst_body)
        requests.append((f"rid_{i}", ids))

    # Synthesize two prefill turns per request. Turn 1 has a partial fill;
    # Turn 2 adds the rest. The analyzer should keep turn 2 (longest) per rid.
    with tempfile.TemporaryDirectory() as td:
        ldir = Path(td) / "layer_0"
        ldir.mkdir()

        for cap_idx, frac in enumerate([0.7, 1.0]):    # 70% then full
            rids, fills, exts, ks, vs, qs = [], [], [], [], [], []
            for rid, full_ids in requests:
                cut = int(len(full_ids) * frac)
                cut = max(cut, 16)
                fill_ids = torch.tensor(full_ids[:cut], dtype=torch.long)
                # Rough: extend length is whatever's new since "previous turn".
                # For turn 0 (frac=0.7) we'll say half is cached, half is extend.
                # For turn 1 (frac=1.0) the prior turn's tokens are now cached.
                if frac < 1.0:
                    cached = cut // 2
                else:
                    cached = int(len(full_ids) * 0.7)
                    cached = max(min(cached, cut - 1), 0)
                ext_len = cut - cached
                rids.append(rid)
                fills.append(fill_ids)
                exts.append(ext_len)
                ks.append(torch.randn(cut, head_dim))
                vs.append(torch.randn(cut, head_dim))
                qs.append(torch.randn(ext_len, 1, head_dim))

            payload = {
                "num_tokens": sum(exts), "tp_rank": 0, "tp_size": 1,
                "layer_id": 0, "rids": rids,
                "fill_ids_per_req": fills, "extend_lens_per_req": exts,
                f"k_full_head{head_id}_per_req": ks,
                f"v_full_head{head_id}_per_req": vs,
                f"q_extend_heads{head_id}_per_req": qs,
            }
            torch.save(payload, ldir / f"capture_{cap_idx:05d}.pt")

        result = analyze_layer(str(ldir), device="cpu", head_agg="max")
        _check("analyze_layer returned a result", result is not None)
        if result is None:
            return
        agg, counts = result
        instr = Tag(TimeAxis.OLDER, ModalityAxis.TEXT, SemanticAxis.INSTRUCTION).to_int()

        _check("INSTRUCTION tag was counted", instr in counts,
               f"counts keys: {list(counts.keys())}")
        # Sanity: INSTRUCTION should be ~200 (median across 4 reqs).
        if instr in counts:
            _check("INSTRUCTION ~200 (median of 4 identical-system reqs)",
                   190 <= counts[instr] <= 210, f"got {counts[instr]}")
        # Total non-INSTRUCTION tag mass should exceed 4 × per-req unique
        # content (~160), since we sum across requests.
        non_instr_total = sum(v for c, v in counts.items() if not _is_instruction_tag(c))
        _check("non-INSTRUCTION sum dominates (4 reqs × per-req)",
               non_instr_total > 400,
               f"got {non_instr_total}")

        # Round-trip via to_json + load_and_aggregate.
        out_path = Path(td) / "ds.json"
        to_json({"layer_0": (agg, counts)}, str(out_path))
        with open(out_path) as f:
            loaded = json.load(f)
        _check("JSON has cache_tokens_total field",
               "cache_tokens_total" in next(iter(loaded["layer_0"].values())))
        stats = load_and_aggregate(str(out_path), weight_field="cache_tokens_total")
        _check("allocator reads new field", len(stats) > 0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    test_attn_probs_causal_with_offset()
    test_is_instruction_tag()
    test_aggregate_counts_per_tag()
    test_dedup_by_rid()
    test_e2e_synthetic()
    print("\n=== all passed ===")


if __name__ == "__main__":
    main()
