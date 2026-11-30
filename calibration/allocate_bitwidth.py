#!/usr/bin/env python3
"""Solve the 0/1 bit-allocation knapsack and emit an sglang allocation config.

Input: JSON from analyze_attention_perturbation.py --save-json
       (per-layer, per-tag D_s(2), D_s(4), token counts)

Output: JSON with a {tag_int_code: bitwidth} map that can be loaded via
        sglang's --mixed-bitwidth-allocation flag.

Algorithm:
  - Aggregate D_s(b) across layers (sum by default; layers contribute
    additively to output MSE to first order).
  - Weigh each tag by its workload token count N_s (mean across captures,
    scaled to a nominal total of 1 — only ratios matter for ranking).
  - Sort tags by rho_s = (D_s(2) - D_s(4)) / 2   (per-bit marginal gain).
  - Upgrade (2b -> 4b) greedily while at least --int2-percent of the tokens
    stay at INT2.
  - Also enumerate all 2^|S| assignments to certify the exact optimum.

The budget is the INT2 share: --int2-percent P keeps at least P% of the
(weighted) tokens at INT2 and lets at most (100 - P)% go to INT4.

Usage:
    python calibration/allocate_bitwidth.py \
        --input out/ds.json \
        --int2-percent 75 \
        --output out/allocation.json
"""
import argparse
import json
from dataclasses import dataclass
from itertools import product
from typing import Dict, List

from tagger import ModalityAxis, SemanticAxis, Tag, TimeAxis


AXIS_CHOICES: tuple[str, ...] = ("time", "modality", "semantic")


@dataclass
class TagStats:
    code: int
    name: str
    n: float          # token count (absolute, aggregated across captures)
    d2: float         # D_s(2)  — attention-output MSE when segment s is at 2 bits
    d4: float         # D_s(4)  — attention-output MSE when segment s is at 4 bits
    members: tuple[int, ...] = ()  # original 3-axis codes that fall in this bucket

    @property
    def rho(self) -> float:
        """Per-bit marginal gain from upgrading s from 2-bit to 4-bit:
            rho_s = (D_s(2) - D_s(4)) / (upgrade_cost)
                  = (D_s(2) - D_s(4)) / (2 * N_s)
        Dividing by N_s is essential — upgrading a large segment costs more
        bits than upgrading a small one, even if the distortion gain is similar.
        """
        if self.n <= 0:
            return 0.0
        return (self.d2 - self.d4) / (2.0 * self.n)


def _collapse_tag(tag: Tag, axes: tuple[str, ...]) -> tuple[int, str]:
    """Project a 3-axis Tag onto the chosen axis subset.

    Unused axes are pinned to enum index 0 so tags differing only on unused
    axes hash to the same bucket code. The display name uses '*' for unused
    axes to make the ablation visible in reports.
    """
    t = tag.time if "time" in axes else TimeAxis(0)
    m = tag.modality if "modality" in axes else ModalityAxis(0)
    s = tag.semantic if "semantic" in axes else SemanticAxis(0)
    code = Tag(t, m, s).to_int()
    parts = [
        tag.time.name if "time" in axes else "*",
        tag.modality.name if "modality" in axes else "*",
        tag.semantic.name if "semantic" in axes else "*",
    ]
    return code, "|".join(parts)


def load_and_aggregate(path: str, weight_field: str = "cache_tokens_total",
                       axes: tuple[str, ...] = AXIS_CHOICES) -> List[TagStats]:
    """Aggregate per-layer per-tag stats into a single TagStats list.

    weight_field selects which token count is used as N_s in the budget:
      * "cache_tokens_total" (default): cache-occupancy estimate per tag.
        INSTRUCTION-semantic tags collapse to the median across unique
        requests (one cached copy under prefix caching); other tags sum
        across unique requests (per-request unique slots). Produced by
        the per-request analyzer.
      * "count_extended_total" (legacy): total newly-written cache slots
        across captures, from the extend-only analyzer.
      * "count_mean" (legacy): mean per-capture count.

    axes selects which tagging axes to keep for allocation. Tags differing
    only on dropped axes are merged into a single bucket and share one
    bitwidth — used for ablations. Default keeps all three axes.
    """
    with open(path) as f:
        by_layer: dict = json.load(f)

    merged: dict[int, dict] = {}
    # Sum D_s(b) across layers (first-order additive).
    # N_s is sequence-level (same across layers); take max across layers
    # as a tiebreaker if they disagree slightly.
    for layer, tags in by_layer.items():
        for code_str, s in tags.items():
            code = int(code_str)
            m = merged.setdefault(code, {"n": 0.0, "d2": 0.0, "d4": 0.0})
            n_val = float(s.get(weight_field, s.get("count_mean", 0.0)))
            m["n"] = max(m["n"], n_val)
            m["d2"] += float(s["kv_int2_output_mse"])
            m["d4"] += float(s["kv_int4_output_mse"])

    # Collapse tags onto the chosen axes (ablation study): tags differing only on
    # dropped axes share a bucket and one bitwidth, with members tracking the
    # original codes so the emitted config can fan that decision back out.

    collapsed: dict[int, dict] = {}
    for code, m in merged.items():
        bucket_code, bucket_name = _collapse_tag(Tag.from_int(code), axes)
        c = collapsed.setdefault(
            bucket_code,
            {"name": bucket_name, "n": 0.0, "d2": 0.0, "d4": 0.0, "members": []},
        )
        c["n"] += m["n"]
        c["d2"] += m["d2"]
        c["d4"] += m["d4"]
        c["members"].append(code)

    return [
        TagStats(code=c, name=v["name"], n=v["n"], d2=v["d2"], d4=v["d4"],
                 members=tuple(sorted(v["members"])))
        for c, v in collapsed.items()
        if v["n"] >= 1.0
    ]


def _upgrade_token_cap(stats: List[TagStats], int2_percent: float) -> float:
    """Most tokens that may be upgraded while int2_percent of them stay at INT2."""
    return (1.0 - int2_percent / 100.0) * sum(s.n for s in stats)


def greedy_allocation(stats: List[TagStats], int2_percent: float,
                      cheap: int = 2, upgrade: int = 4) -> Dict[int, int]:
    """Sort by rho descending, upgrade greedily until the INT4 share is used up."""
    tokens_left = _upgrade_token_cap(stats, int2_percent)

    ranked = sorted(stats, key=lambda s: s.rho, reverse=True)
    alloc = {s.code: cheap for s in stats}
    for s in ranked:
        if s.n <= tokens_left + 1e-9:
            alloc[s.code] = upgrade
            tokens_left -= s.n
    return alloc


def enumerate_allocation(stats: List[TagStats], int2_percent: float,
                         cheap: int = 2, upgrade: int = 4) -> Dict[int, int]:
    """Exhaustive search over 2^|S|; returns budget-feasible optimum."""
    token_cap = _upgrade_token_cap(stats, int2_percent)

    if len(stats) > 22:
        # Too many tags to enumerate — fall back to greedy.
        return greedy_allocation(stats, int2_percent, cheap, upgrade)

    best_loss = float("inf")
    best_alloc: Dict[int, int] = {}
    for choices in product((cheap, upgrade), repeat=len(stats)):
        upgraded = sum(s.n for s, b in zip(stats, choices) if b == upgrade)
        if upgraded > token_cap + 1e-9:
            continue
        # Total loss = sum of per-segment contributions (additive decomposition).
        loss = sum((s.d2 if b == cheap else s.d4) for s, b in zip(stats, choices))
        if loss < best_loss:
            best_loss = loss
            best_alloc = {s.code: b for s, b in zip(stats, choices)}
    return best_alloc


def allocate(stats: List[TagStats], int2_percent: float,
             cheap: int = 2, upgrade: int = 4) -> tuple[Dict[int, int], Dict[int, int]]:
    """Return (enumerated_alloc, greedy_alloc). Compare to validate greedy."""
    g = greedy_allocation(stats, int2_percent, cheap, upgrade)
    e = enumerate_allocation(stats, int2_percent, cheap, upgrade)
    return e, g


def report(stats: List[TagStats], alloc: Dict[int, int], label: str,
           cheap: int, upgrade: int) -> None:
    total_n = sum(s.n for s in stats)
    n_cheap = sum(s.n for s in stats if alloc[s.code] == cheap)
    int2_share = 100.0 * n_cheap / total_n if total_n else 0
    total_loss = sum(s.d2 if alloc[s.code] == cheap else s.d4 for s in stats)

    print(f"\n  [{label}]  INT2 share = {int2_share:.1f}%    Σ D_s(b_s) = {total_loss:.6e}")
    print(f"  {'Tag':<38} {'N_s':>10} {'D_s(2)':>12} {'D_s(4)':>12} {'rho_s':>12}  bits")
    print("  " + "-" * 106)
    for s in sorted(stats, key=lambda s: s.rho, reverse=True):
        print(f"  {s.name:<38} {s.n:>10.0f} {s.d2:>12.6e} {s.d4:>12.6e} {s.rho:>12.6e}   {alloc[s.code]}b")


def emit_sglang_config(stats: List[TagStats], alloc: Dict[int, int], path: str,
                       axes: tuple[str, ...]) -> None:
    """Dump a JSON allocation that sglang's --mixed-bitwidth-allocation can parse.

    `allocation` keys are always the full 3-axis integer codes that the
    runtime tagger produces (see tagger.Tag.to_int()), regardless of which
    axes were used for allocation: each ablation bucket is expanded back to
    every original code that falls inside it. `tag_codes` records the
    bucket-level info for inspection.
    """
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    expanded: Dict[int, int] = {}
    bucket_info: Dict[str, dict] = {}
    for s in stats:
        bw = alloc[s.code]
        bucket_info[str(s.code)] = {
            "bitwidth": bw,
            "tag_name": s.name,
            "members": [str(m) for m in s.members],
        }
        for orig_code in s.members:
            expanded[orig_code] = bw

    payload = {
        "axis_scheme": "_x_".join(axes) if axes else "uniform",
        "axes_used": list(axes),
        "tag_codes": bucket_info,
        "allocation": {str(code): bw for code, bw in expanded.items()},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote sglang allocation to {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="JSON from analyze_attention_perturbation.py --save-json")
    p.add_argument("--int2-percent", type=float, default=75.0,
                   help="Minimum share of tokens kept at INT2, in percent (0-100). "
                        "The rest may be upgraded to INT4.")
    p.add_argument("--cheap", type=int, default=2)
    p.add_argument("--upgrade", type=int, default=4)
    p.add_argument("--weight-field", type=str, default="cache_tokens_total",
                   choices=["cache_tokens_total", "count_extended_total", "count_mean"],
                   help="Token-count source for N_s in the budget. "
                        "'cache_tokens_total' (default) is the per-request "
                        "cache-occupancy estimate (INSTRUCTION tags via "
                        "median, others via sum across unique requests). "
                        "'count_extended_total' / 'count_mean' are the "
                        "legacy extend-only analyzer outputs.")
    p.add_argument("--output", default=None, help="Emit sglang allocation JSON here")
    p.add_argument("--axes", type=str, default=",".join(AXIS_CHOICES),
                   help="Comma-separated subset of {time,modality,semantic}. "
                        "Tags differing only on dropped axes are merged into "
                        "one bucket and share a bitwidth. Default: all three. "
                        "Use e.g. --axes semantic for an ablation that ignores "
                        "time and modality.")
    args = p.parse_args()

    axes = tuple(a.strip() for a in args.axes.split(",") if a.strip())
    unknown = [a for a in axes if a not in AXIS_CHOICES]
    if unknown:
        p.error(f"Unknown axis names {unknown}; choose from {AXIS_CHOICES}.")

    if not 0.0 <= args.int2_percent <= 100.0:
        p.error(f"--int2-percent must be in [0, 100], got {args.int2_percent}.")

    stats = load_and_aggregate(args.input, weight_field=args.weight_field, axes=axes)
    if not stats:
        print("No tags with sufficient calibration data found.")
        return

    print(f"Loaded {len(stats)} buckets with calibration data. Budget = at least {args.int2_percent:g}% of tokens at INT2. "
          f"Weight field: {args.weight_field}. Axes: {','.join(axes) or '(uniform)'}.")

    enumerated, greedy = allocate(stats, args.int2_percent, args.cheap, args.upgrade)

    report(stats, greedy, "greedy (rho-ranking)", args.cheap, args.upgrade)
    report(stats, enumerated, "enumerated (exact)", args.cheap, args.upgrade)

    if enumerated != greedy:
        print("\n  NOTE: greedy and enumerated allocations differ. Use enumerated (exact).")

    if args.output:
        emit_sglang_config(stats, enumerated, args.output, axes)


if __name__ == "__main__":
    main()
