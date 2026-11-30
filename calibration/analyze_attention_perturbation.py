#!/usr/bin/env python3
"""Per-segment attention-output perturbation — the allocation objective.

For each 3-axis tag (time x modality x semantic), quantizes only that
tag's K/V tokens and measures:
  * KL/JS/L1 between reference and perturbed attention distributions
  * MSE of attention output y = A @ V

The kv_int{2,4}_output_mse fields are D_s(b) in the allocation math.
Save aggregated numbers with --save-json for allocate_bitwidth.py.

Per-request semantics:
  * Captures are deduplicated by request ID (rid). For each unique
    request, we keep the longest fill_ids seen across all captures
    (the latest prefill turn — has the most context).
  * K, V cover the full prefill (cached prefix + extend); Q covers the
    extend-only tokens (Q for cached tokens isn't recoverable — it's
    not stored in the KV cache). Reference attention is therefore
    softmax(Q_extend @ K_full^T) with a causal mask whose Q rows start
    at offset cached_seq_len.
  * Counts are aggregated per tag with two rules:
      - INSTRUCTION-semantic tags (system prompt, tool schemas) →
        median across unique requests, since prefix caching shares them
        and the cache stores one copy.
      - All other tags → sum across unique requests, since the cache
        stores per-request unique slots for them.
    This yields a faithful estimate of how many cache slots each tag
    occupies under prefix caching.
"""

import argparse
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from tagger import SemanticAxis, Tag, tag_codes
from chat_templates import ChatTemplateFamily, QwenChatTemplate, auto_detect, by_name


# ---------------------------------------------------------------------------
# Quantization roundtrip — must mirror the serve-time scheme for D_s(b) to
# be a faithful estimate of decode-time noise.
#
#   K-INT2: per-channel, groups of 32 along the token axis, with an INT4
#           per-token residual for the trailing n % 32 rows (KIVI-style).
#   V-INT2: per-token,    groups of 32 along the channel axis.
#   K-INT4: per-token,    groups of 32 along the channel axis.
#   V-INT4: per-token,    groups of 32 along the channel axis.
# ---------------------------------------------------------------------------

def _roundtrip(x: torch.Tensor, levels: int, group_size: int = 32,
               axis: str = "token") -> torch.Tensor:
    """Asymmetric uniform group-wise fake quantization.

    axis="token":   groups of `group_size` channels per token (per-token).
                    Requires head_dim divisible by group_size.
    axis="channel": groups of `group_size` tokens per channel (per-channel).
                    Requires n_tokens divisible by group_size.
    """
    n, d = x.shape
    if axis == "token":
        assert d % group_size == 0, f"head_dim {d} not divisible by group_size {group_size}"
        r = x.float().view(n, d // group_size, group_size)
        mx = r.max(dim=-1, keepdim=True).values
        mn = r.min(dim=-1, keepdim=True).values
    elif axis == "channel":
        assert n % group_size == 0, f"n_tokens {n} not divisible by group_size {group_size}"
        r = x.float().view(n // group_size, group_size, d)
        mx = r.max(dim=1, keepdim=True).values
        mn = r.min(dim=1, keepdim=True).values
    else:
        raise ValueError(f"unknown axis {axis!r}")

    # Introduce quantization error.
    scale = ((mx - mn) / (levels - 1)).clamp(min=1e-5)
    q = ((r - mn) / scale).round().clamp(0, levels - 1)
    return (q * scale + mn).view(n, d).to(x.dtype)


def q_int4(x):    return _roundtrip(x, 16, axis="token")
def q_int2_v(x):  return _roundtrip(x,  4, axis="token")


def q_int2_k(x: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """
    K-INT2 per-channel along the token axis, with an INT4 per-token
    residual for the trailing n % group_size rows.
    """
    n = x.shape[0]
    full = (n // group_size) * group_size
    if full == n:
        return _roundtrip(x, 4, group_size=group_size, axis="channel")
    out = x.clone()
    if full > 0:
        out[:full] = _roundtrip(x[:full], 4, group_size=group_size, axis="channel")
    out[full:] = _roundtrip(x[full:], 16, group_size=group_size, axis="token")
    return out


def attn_probs(q: torch.Tensor, k: torch.Tensor, q_offset: int = 0) -> torch.Tensor:
    """Causal softmax(Q K^T / sqrt(d)) where Q sits at absolute positions
    [q_offset, q_offset + len(q)) and K covers [0, len(k)).

    q_offset = cached_seq_len. Token Q[i] (absolute pos q_offset+i) attends
    to K[j] iff j <= q_offset + i. When q_offset == 0 and len(q) == len(k)
    this reduces to the original square-causal case.

    Accepts q as [N_q, H, D] (H = GQA query heads per KV head). K is [N_k, D].
    Returns [H, N_q, N_k].
    """
    assert q.dim() == 3, f"expected q as [N_q, H, D], got shape {tuple(q.shape)}"
    d = k.shape[-1]
    scale = 1.0 / math.sqrt(d)
    n_k = k.shape[0]
    n_q = q.shape[0]
    device = k.device
    # mask[i, j] = True means "block this position": j > q_offset + i
    j = torch.arange(n_k, device=device).unsqueeze(0)         # [1, n_k]
    i_abs = torch.arange(n_q, device=device).unsqueeze(1) + q_offset  # [n_q, 1]
    mask = j > i_abs                                           # [n_q, n_k]

    q_t = q.permute(1, 0, 2).float()                           # [H, n_q, D]
    k_e = k.float().unsqueeze(0).expand(q_t.shape[0], -1, -1).transpose(-1, -2)  # [H, D, n_k]
    scores = torch.bmm(q_t, k_e) * scale                       # [H, n_q, n_k]
    scores.masked_fill_(mask.unsqueeze(0), float("-inf"))
    return F.softmax(scores, dim=-1)


# Divergences are chunked along the query-row axis: the elementwise
# temporaries would otherwise be full copies of the [H, n_q, n_k]
# attention matrix (tens of GiB for long prefills).
_DIV_CHUNK = 1024


def kl(p, q, eps=1e-10) -> float:
    """KL divergence"""
    n_rows = p.numel() // p.shape[-1]
    total = 0.0
    for s in range(0, p.shape[-2], _DIV_CHUNK):
        pc = p[..., s:s + _DIV_CHUNK, :].clamp(min=eps)
        qc = q[..., s:s + _DIV_CHUNK, :].clamp(min=eps)
        total += (pc * (pc.log() - qc.log())).sum().item()
    return total / n_rows


def js(p, q, eps=1e-10) -> float:
    """Jensen-Shannon divergence"""
    n_rows = p.numel() // p.shape[-1]
    total = 0.0
    for s in range(0, p.shape[-2], _DIV_CHUNK):
        pc = p[..., s:s + _DIV_CHUNK, :]
        qc = q[..., s:s + _DIV_CHUNK, :]
        m_log = (0.5 * (pc + qc)).clamp(min=eps).log()
        pc = pc.clamp(min=eps); qc = qc.clamp(min=eps)
        total += 0.5 * ((pc * (pc.log() - m_log)).sum().item()
                        + (qc * (qc.log() - m_log)).sum().item())
    return total / n_rows


def l1(p, q) -> float:
    n_rows = p.numel() // p.shape[-1]
    total = 0.0
    for s in range(0, p.shape[-2], _DIV_CHUNK):
        total += (p[..., s:s + _DIV_CHUNK, :]
                  - q[..., s:s + _DIV_CHUNK, :]).abs().sum().item()
    return total / n_rows


_HEAD_KEY_RE = __import__("re").compile(r"^k_full_head(\d+)_per_req$")


def _heads_in_capture(data: dict) -> list[int]:
    """Return sorted head indices present in this capture (full-K format)."""
    heads = []
    for k in data.keys():
        m = _HEAD_KEY_RE.match(k)
        if m:
            heads.append(int(m.group(1)))
    return sorted(heads)


def _dedup_by_rid(layer_dir: str, device: str = "cpu") -> dict[str, dict]:
    """Walk a layer's capture files; return {rid -> longest-fill_ids capture data}.

    A capture file holds per-request lists. Each request appears across
    multiple captures (one per prefill turn). We keep the entry with the
    longest fill_ids — the last prefill turn's view, which has the most
    cached context.

    Output dict keys:
      fill_ids:    1D tensor of token IDs (length = full_seq)
      extend_len:  int — the trailing newly-projected portion
      k_full[h]:   tensor (full_seq, head_dim) per head
      v_full[h]:   tensor (full_seq, head_dim) per head
      q_extend[h]: tensor (extend_len, gqa_ratio, head_dim) per head, or None
    """
    by_rid: dict[str, dict] = {}
    files = sorted(Path(layer_dir).glob("capture_*.pt"))
    for f in files:
        cap = torch.load(str(f), map_location=device, weights_only=True)
        rids = cap.get("rids")
        fill_ids_per_req = cap.get("fill_ids_per_req")
        if not rids or not fill_ids_per_req:
            # Skip files in old extend-only format — incompatible with this analyzer.
            continue
        head_ids = _heads_in_capture(cap)
        for i, rid in enumerate(rids):
            fill_ids = fill_ids_per_req[i]
            full_len = fill_ids.shape[0] if hasattr(fill_ids, "shape") else len(fill_ids)
            existing = by_rid.get(rid)
            # Dedup: if we already have a capture for this rid, keep the one with the longest fill_ids.
            if existing is not None and full_len <= existing["fill_ids"].shape[0]:
                continue
            entry = {
                "fill_ids": fill_ids if torch.is_tensor(fill_ids) else torch.tensor(fill_ids, dtype=torch.long),
                "extend_len": int(cap["extend_lens_per_req"][i]),
                "k_full": {h: cap[f"k_full_head{h}_per_req"][i] for h in head_ids},
                "v_full": {h: cap[f"v_full_head{h}_per_req"][i] for h in head_ids},
            }
            q_key = f"q_extend_heads{head_ids[0]}_per_req" if head_ids else None
            if not q_key or q_key not in cap:
                raise ValueError(
                    f"Capture {f} has no q_extend data. This analyzer requires "
                    "captures recorded with capture_q enabled (a *_with_q config)."
                )
            entry["q_extend"] = {
                h: cap[f"q_extend_heads{h}_per_req"][i] for h in head_ids
            }
            by_rid[rid] = entry
    return by_rid


def _perturbation_per_request(req: dict, head_agg: str = "max",
                              family: ChatTemplateFamily | None = None,
                              device: str = "cpu") -> dict[int, dict] | None:
    """Compute D_s(b) for each tag on one request's full K/V.

    Reference attention: softmax(Q_extend @ K_full^T) over the causal mask
    where Q rows live at absolute positions [cached, cached+extend).
    Output: out_ref = A @ V_full. Perturbation: replace tag s's slice of
    K_full / V_full with a quantize-roundtrip and recompute MSE.
    """
    fill_ids = req["fill_ids"].tolist()
    full_len = len(fill_ids)
    extend_len = req["extend_len"]
    cached_len = full_len - extend_len
    assert cached_len >= 0, f"extend_len {extend_len} > full_len {full_len}"

    if full_len < 16:
        return None  # too small to give a meaningful per-tag signal

    codes = tag_codes(fill_ids, family=family)
    by_tag: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(codes):
        by_tag[c].append(i)

    head_ids = sorted(req["k_full"].keys())
    if not head_ids:
        return None

    per_head_results: list[dict[int, dict]] = []
    for h in head_ids:
        # Captures stay on CPU; only the current head's tensors live on GPU.
        k_full = req["k_full"][h].to(device).float()       # (full_len, head_dim)
        v_full = req["v_full"][h].to(device).float()
        q_ext = req["q_extend"][h].to(device).float()      # (extend_len, gqa, head_dim)

        # Reference attention from the captured extend-token queries.
        ref = attn_probs(q_ext, k_full, q_offset=cached_len)
        ref_mean = ref.mean(dim=0)
        ref_out = ref_mean @ v_full

        head_res: dict[int, dict] = {}
        for code, idx_list in by_tag.items():
            if len(idx_list) < 4:
                continue
            idx = torch.tensor(idx_list, dtype=torch.long, device=k_full.device)

            v2 = v_full.clone(); v2[idx] = q_int2_v(v_full[idx])
            v4 = v_full.clone(); v4[idx] = q_int4(v_full[idx])

            # INT2 and INT4 attention matrices are each the size of `ref`;
            # compute and release them one at a time to bound peak memory.
            k2 = k_full.clone(); k2[idx] = q_int2_k(k_full[idx])
            a2 = attn_probs(q_ext, k2, q_offset=cached_len)
            del k2
            k_int2_kl = kl(ref, a2); k_int2_js = js(ref, a2); k_int2_l1 = l1(ref, a2)
            out_kv2 = a2.mean(dim=0) @ v2
            del a2

            k4 = k_full.clone(); k4[idx] = q_int4(k_full[idx])
            a4 = attn_probs(q_ext, k4, q_offset=cached_len)
            del k4
            k_int4_kl = kl(ref, a4); k_int4_js = js(ref, a4); k_int4_l1 = l1(ref, a4)
            out_kv4 = a4.mean(dim=0) @ v4
            del a4

            out_v2 = ref_mean @ v2
            out_v4 = ref_mean @ v4

            head_res[code] = {
                "k_int2_kl": k_int2_kl, "k_int4_kl": k_int4_kl,
                "k_int2_js": k_int2_js, "k_int4_js": k_int4_js,
                "k_int2_l1": k_int2_l1, "k_int4_l1": k_int4_l1,
                "v_int2_output_mse": F.mse_loss(out_v2, ref_out).item(),
                "v_int4_output_mse": F.mse_loss(out_v4, ref_out).item(),
                "kv_int2_output_mse": F.mse_loss(out_kv2, ref_out).item(),  # D_s(2)
                "kv_int4_output_mse": F.mse_loss(out_kv4, ref_out).item(),  # D_s(4)
            }
        per_head_results.append(head_res)
        del k_full, v_full, q_ext, ref, ref_mean, ref_out

    return _aggregate_across_heads(per_head_results, head_agg=head_agg)


def _aggregate_across_heads(per_head: list[dict[int, dict]],
                            head_agg: str = "max") -> dict[int, dict]:
    """Merge per-head results into one dict[code, stats] per request.

    For attention-output MSE / KL / L1 we take max across heads —
    quantization breaks the worst head first, and that's what drives
    end-to-end accuracy drops.
    """
    if not per_head:
        return {}
    # Take the union of codes across heads.
    all_codes = set()
    for ph in per_head:
        all_codes.update(ph.keys())
    reduce = max if head_agg == "max" else (lambda vals: sum(vals) / len(vals))
    out: dict[int, dict] = {}
    for code in all_codes:
        present = [ph[code] for ph in per_head if code in ph]
        out[code] = {
            key: reduce([p[key] for p in present if key in p])
            for key in present[0]
        }
    return out


def _is_instruction_tag(code: int) -> bool:
    return Tag.from_int(code).semantic == SemanticAxis.INSTRUCTION


def aggregate_counts_per_tag(per_request_counts: dict[str, Counter]) -> dict[int, float]:
    """Cache-occupancy estimate per tag.

    INSTRUCTION-semantic tags collapse to the median across unique requests
    (one effective copy in the prefix cache). Everything else sums across
    unique requests (each request stores its own slots).
    """
    # Build the union of tags across all requests.
    all_tags: set[int] = set()
    for c in per_request_counts.values():
        all_tags.update(c.keys())

    # Sum counts per tag across requests, with INSTRUCTION tags using the median.
    out: dict[int, float] = {}
    for tag in all_tags:
        vals = [c.get(tag, 0) for c in per_request_counts.values()]
        if _is_instruction_tag(tag):
            out[tag] = float(statistics.median(vals)) if vals else 0.0
        else:
            out[tag] = float(sum(vals))
    return out


def aggregate_perturbation_per_tag(per_request_results: list[dict[int, dict]]
                                   ) -> dict[int, dict[str, list]]:
    """Stack per-request D_s(b) lists for later mean-reduction in to_json."""
    agg: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in per_request_results:
        for code, stats in r.items():
            for metric, val in stats.items():
                agg[code][metric].append(val)
    return agg


def print_summary(agg_perturbation: dict, counts: dict, layer_name: str) -> None:
    mean = lambda lst: statistics.mean(lst) if lst else 0.0
    total_n = sum(counts.values()) or 1.0
    print(f"\n{'=' * 130}")
    print(f"  Layer: {layer_name}   (ranking by INT2 output MSE = D_s(2))")
    print(f"{'=' * 130}")
    print(f"  {'Tag (TIME|MODALITY|SEMANTIC)':<38} {'N_s':>10} {'frac':>6} | "
          f"{'D_s(2)':>12} {'D_s(4)':>12} {'2/4':>6} | "
          f"{'KL(2)':>12} {'KL(4)':>12}")
    print("  " + "-" * 128)
    ranked = sorted(
        agg_perturbation.keys(),
        key=lambda c: mean(agg_perturbation[c]["kv_int2_output_mse"]),
        reverse=True,
    )
    for code in ranked:
        a = agg_perturbation[code]
        d2 = mean(a["kv_int2_output_mse"])
        d4 = mean(a["kv_int4_output_mse"])
        r = d2 / d4 if d4 > 1e-15 else float("inf")
        n_s = counts.get(code, 0.0)
        print(f"  {Tag.from_int(code).name:<38} {n_s:>10.0f} {n_s/total_n:>6.3f} | "
              f"{d2:>12.6e} {d4:>12.6e} {r:>6.1f}x | "
              f"{mean(a['k_int2_kl']):>12.6e} {mean(a['k_int4_kl']):>12.6e}")


def to_json(agg_by_layer: dict[str, tuple[dict, dict]], path: str) -> None:
    """Dump per-layer per-tag stats for allocate_bitwidth.py.

    cache_tokens_total = cache-occupancy estimate per tag (median of unique
    requests for INSTRUCTION semantics, sum otherwise). This is the
    workload-faithful weight under prefix caching — see SemanticAxis docs.
    """
    mean = lambda lst: statistics.mean(lst) if lst else 0.0
    payload: dict = {}
    for layer, (agg, counts) in agg_by_layer.items():
        payload[layer] = {}
        for code, a in agg.items():
            payload[layer][str(code)] = {
                "tag_name": Tag.from_int(code).name,
                "cache_tokens_total": counts.get(code, 0.0),
                "kv_int2_output_mse": mean(a["kv_int2_output_mse"]),
                "kv_int4_output_mse": mean(a["kv_int4_output_mse"]),
                "k_int2_kl": mean(a["k_int2_kl"]),
                "k_int4_kl": mean(a["k_int4_kl"]),
                "v_int2_output_mse": mean(a["v_int2_output_mse"]),
                "v_int4_output_mse": mean(a["v_int4_output_mse"]),
            }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved aggregated D_s(b) to {path}")


def analyze_layer(layer_dir: str, device: str, head_agg: str,
                  family: ChatTemplateFamily | None = None,
                  ) -> tuple[dict, dict] | None:
    # by_rid maps rid to kv capture data. Always loaded on CPU — the full
    # capture set doesn't fit on GPU; tensors move per-head during analysis.
    by_rid = _dedup_by_rid(layer_dir, device="cpu")
    if not by_rid:
        return None
    print(f"  unique requests: {len(by_rid)}")

    # 1. Per-tag counts per request (full prefill view).
    per_req_counts: dict[str, Counter] = {}
    for rid, req in by_rid.items():
        fill_ids = req["fill_ids"].tolist()
        per_req_counts[rid] = Counter(
            tag_codes(fill_ids, family=family)
        )
    counts_agg = aggregate_counts_per_tag(per_req_counts)

    # 2. Per-tag perturbation D_s(b) per request, then aggregate.
    per_req_perturbation: list[dict[int, dict]] = []
    for i, (rid, req) in enumerate(by_rid.items()):
        if i % 5 == 0:
            print(f"    {i}/{len(by_rid)} requests processed")
        res = _perturbation_per_request(req, head_agg=head_agg, family=family,
                                        device=device)
        if res is not None:
            per_req_perturbation.append(res)
        if device != "cpu":
            torch.cuda.empty_cache()
    perturbation_agg = aggregate_perturbation_per_tag(per_req_perturbation)
    return perturbation_agg, counts_agg


def _resolve_layers(capture_dir: str, layers_arg: list[str]) -> list[str]:
    if len(layers_arg) == 1 and layers_arg[0].lower() == "all":
        return sorted(
            (p.name for p in Path(capture_dir).iterdir()
             if p.is_dir() and p.name.startswith("layer_")),
            key=lambda s: int(s.split("_")[1]),
        )
    return layers_arg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capture-dir", type=str, required=True)
    p.add_argument("--layers", nargs="+", default=["all"],
                   help='Layer names like "layer_0 layer_16" or "all".')
    p.add_argument("--head-agg", choices=["max", "mean"], default="max")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-json", type=str, default=None)
    p.add_argument(
        "--tokenizer", type=str, default=None,
        help="HF tokenizer path/name. If set, the chat-template family is "
             "auto-detected from its added-tokens map. Required for Falcon3 "
             "(IDs aren't hardcoded). Qwen3 tokenizer by default."
    )
    p.add_argument(
        "--chat-template-family", choices=["qwen", "internvl", "falcon"], default=None,
        help="Override auto-detection. With --tokenizer, picks the named "
             "family and resolves its token IDs from the tokenizer.",
    )
    args = p.parse_args()

    family: ChatTemplateFamily | None = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
        if args.chat_template_family:
            family = by_name(args.chat_template_family, tokenizer=tok)
        else:
            family = auto_detect(tok)
        print(f"Chat-template family: {family.name}")
    elif args.chat_template_family:
        if args.chat_template_family != "qwen":
            raise SystemExit(
                f"--chat-template-family={args.chat_template_family} requires "
                "--tokenizer (token IDs aren't hardcoded for non-Qwen families)."
            )
        family = QwenChatTemplate()
        print(f"Chat-template family: {family.name} (default IDs)")

    print(f"Device: {args.device}   head_agg: {args.head_agg}")
    layers = _resolve_layers(args.capture_dir, args.layers)
    if not layers:
        print(f"No layer_* directories under {args.capture_dir}"); return

    agg_by_layer: dict[str, tuple[dict, dict]] = {}
    for layer in layers:
        ldir = os.path.join(args.capture_dir, layer)
        if not os.path.isdir(ldir):
            print(f"Skipping {layer}: missing"); continue
        print(f"\nProcessing {layer}")
        result = analyze_layer(ldir, args.device, args.head_agg, family=family)
        if result is None:
            print(f"  no usable captures in {layer}"); continue
        agg, counts = result
        print_summary(agg, counts, layer)
        agg_by_layer[layer] = (agg, counts)

    if args.save_json:
        to_json(agg_by_layer, args.save_json)


if __name__ == "__main__":
    main()
