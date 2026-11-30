"""Bootstrap confidence intervals for OSWorld run scores.

The method: nonparametric (case-resampling) bootstrap on the per-task score
vector. Given the N task scores of a run, draw B resamples of size N *with
replacement*, recompute the mean of each, and read the CI off the resulting
distribution of B means. It makes no distributional assumption -- the empirical
task-score distribution stands in for the population of OSWorld-like tasks --
and it captures *task-sampling* uncertainty only. Rerunning the same agent on
the same tasks (decoding noise, env flakiness) is a separate variance source
that this does not measure; for that you need repeated runs.

Interval flavours (--method):
  percentile : the [alpha/2, 1-alpha/2] quantiles of the bootstrap means. Simple,
               the usual choice in eval papers.
  basic      : reflected percentile (2*theta_hat - quantiles).
  bca        : bias-corrected and accelerated. Corrects for skew (which OSWorld
               has -- accuracy near 0.3 with binary scores) and is the most
               accurate of the three at this N. Adds a jackknife pass.

For all-binary score vectors the Wilson score interval is also printed as a
closed-form sanity check; it should agree closely with the bootstrap.

Every invocation writes each run's own numbers to
<experiment_dir>/osworld/summary/bootstrap_ci.json (disable with --no-save,
rename with --save-name), so the CIs stay with the experiment. --json is
separate: it writes one combined report covering all runs to a path you choose.

Scoring is restricted to the held-out test split
(benchmarks/OSWorld/evaluation_examples/test_test.json) by default, so numbers
are comparable across runs and never include calibration tasks. Point --subset
at another meta file to change the split, or pass --all-tasks to score every
task in the summary.

Usage:
    # one or more runs (test split)
    python scripts/OSWorld/bootstrap_ci.py <experiment_dir> [<experiment_dir> ...]

    # paired comparison against a baseline run (BF16 vs quantized, etc.)
    python scripts/OSWorld/bootstrap_ci.py <quant_dir> --baseline <bf16_dir>

    # a different subset ({domain: [task_id, ...]}, like test_test.json)
    python scripts/OSWorld/bootstrap_ci.py <dir> --subset benchmarks/OSWorld/evaluation_examples/test_nogdrive.json

    # every task present in the summary, unfiltered
    python scripts/OSWorld/bootstrap_ci.py <dir> --all-tasks

    # an interrupted run plus the rerun that finished it, scored as ONE run
    python scripts/OSWorld/bootstrap_ci.py --combine experiments/*OSWorld_FP4*

Combining interrupted runs
--------------------------
--combine merges several run dirs into one logical run, keyed by
(application, task_id) rather than concatenated -- reruns overlap in ways that
vary (the OSWorld harness sometimes carries the earlier summary forward
wholesale, sometimes writes only the missing tasks), so concatenating would
double-count. Overlaps are resolved by --combine-policy, default `latest`
(newest timestamp wins, hence independent of the order dirs are listed in).

Rerunning a task can legitimately flip its score, so any task where the merged
runs disagree is counted in the output and listed with --list-conflicts. Use
--write-combined to materialise the merged summary as a normal results.json.

Examples:
    python scripts/OSWorld/bootstrap_ci.py \
        experiments/<run_dir>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# Held-out test split. Scoring the test
# split rather than every task in the summary keeps runs comparable and keeps
# calibration tasks out of the reported accuracy.
DEFAULT_SUBSET = REPO_ROOT / "benchmarks/OSWorld/evaluation_examples/test_test.json"

# OSWorld category groupings (per benchmarks/OSWorld/show_result.py).
# multi_apps and os are not in any category.
CATEGORIES = {
    "Office": ["libreoffice_calc", "libreoffice_impress", "libreoffice_writer"],
    "Daily": ["vlc", "thunderbird", "chrome"],
    "Professional": ["gimp", "vs_code"],
}

NORM = NormalDist()


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def resolve_summary(path: Path) -> Path:
    """Accept an experiment dir, an osworld dir, or the results.json itself."""
    if path.is_file():
        return path
    for rel in ("osworld/summary/results.json", "summary/results.json", "results.json"):
        cand = path / rel
        if cand.exists():
            return cand
    raise FileNotFoundError(f"No osworld summary results.json under {path}")


def summary_dir(path: Path) -> Path:
    """Where a run's analysis artefacts belong: next to its results.json."""
    return resolve_summary(path).parent


def run_label(path: Path) -> str:
    """Experiment name for a run, whether a dir or a results.json was passed."""
    if not path.is_file():
        return path.name or str(path)
    for parent in path.parents:
        if parent.name not in ("summary", "osworld"):
            return parent.name or str(path)
    return str(path)


def combined_label(paths: list[Path]) -> str:
    """One display name for a group of run dirs merged into a single run."""
    labels = [run_label(p) for p in paths]
    if len(labels) == 1:
        return labels[0]
    toks = [lab.split("_") for lab in labels]
    n = 0
    for parts in zip(*toks):
        if len(set(parts)) != 1:
            break
        n += 1
    # No shared leading token at all (unrelated dirs) -- name it after the first.
    prefix = "_".join(toks[0][:n]) if n else labels[0]
    return f"{prefix} (combined {len(labels)} runs)"


def distinguishing(labels: list[str]) -> dict[str, str]:
    """label -> the part that differs, for runs sharing a long common prefix.

    Merged runs are usually the same experiment rerun, so their names agree for
    40+ characters; printing them raw (or truncated) makes conflict lines
    unreadable.
    """
    if len(labels) < 2:
        return {lab: lab for lab in labels}
    toks = [lab.split("_") for lab in labels]
    n = 0
    for parts in zip(*toks):
        if len(set(parts)) != 1:
            break
        n += 1
    return {lab: ("_".join(t[n:]) or lab) for lab, t in zip(labels, toks)}


def load_entries(path: Path) -> list[dict]:
    """Raw rows from a run's summary/results.json.

    Rows, not tasks: benchmarks/OSWorld/lib_results_logger.py appends without
    de-duplicating, so one file can carry several rows for the same task if it
    was retried inside a single run.
    """
    with open(resolve_summary(path)) as f:
        return json.load(f)


def merge_runs(paths: list[Path], policy: str) -> tuple[dict, dict]:
    """Fold one or more run dirs into a single (application, task_id) -> score map.

    This is what makes an interrupted run plus its completion run scoreable as
    one experiment. Runs may overlap arbitrarily -- a rerun sometimes carries the
    earlier summary forward wholesale and sometimes contains only the missing
    tasks -- so tasks are keyed, not concatenated, and duplicates are resolved by
    `policy`:

      latest : newest timestamp wins (default). Order-independent, so shell glob
               order cannot silently change the result, and a genuine rerun
               supersedes the attempt it was rerunning.
      first  : the earliest dir on the command line wins.
      last   : the last dir on the command line wins.

    Every duplicate is recorded, so a caller can report the tasks where two runs
    actually disagree instead of silently keeping one of two contradicting
    scores. Note `status: "error"` rows are logged with score 0.0 and are counted
    as zeros here, exactly as the rest of the OSWorld scoring pipeline treats them.
    """
    rows: dict[tuple[str, str], list[tuple[int, int, dict]]] = defaultdict(list)
    order = 0
    for src, path in enumerate(paths):
        for e in load_entries(path):
            rows[(e["application"], e["task_id"])].append((src, order, e))
            order += 1

    labels = [run_label(p) for p in paths]
    if policy == "first":
        pick_key = lambda c: (-c[0], -c[1])
    elif policy == "last":
        pick_key = lambda c: (c[0], c[1])
    elif policy == "latest":
        pick_key = lambda c: (c[2].get("timestamp") or "", c[0], c[1])
    else:
        raise ValueError(f"unknown combine policy {policy!r}")

    scores: dict[tuple[str, str], float] = {}
    chosen_rows: list[dict] = []
    contributions = Counter()
    n_duplicated = 0
    conflicts: list[dict] = []
    n_error = 0

    for key, cands in rows.items():
        src, _, entry = max(cands, key=pick_key)
        scores[key] = float(entry["score"])
        chosen_rows.append(entry)
        contributions[labels[src]] += 1
        if entry.get("status") == "error":
            n_error += 1
        if len(cands) > 1:
            n_duplicated += 1
            distinct = {round(float(c[2]["score"]), 9) for c in cands}
            if len(distinct) > 1:
                conflicts.append({
                    "application": key[0], "task_id": key[1],
                    "chosen": labels[src], "score": float(entry["score"]),
                    "candidates": [
                        {"run": labels[c[0]], "score": float(c[2]["score"]),
                         "timestamp": c[2].get("timestamp")}
                        for c in sorted(cands, key=lambda c: (c[0], c[1]))
                    ],
                })

    info = {
        "sources": [str(p) for p in paths],
        "policy": policy,
        "rows_per_source": [len(load_entries(p)) for p in paths] if len(paths) > 1 else None,
        "contributions": dict(contributions),
        "n_tasks": len(scores),
        "n_duplicated": n_duplicated,
        "n_conflicting": len(conflicts),
        "n_error_status": n_error,
        "conflicts": conflicts,
        "chosen_rows": chosen_rows,
    }
    return scores, info


def print_merge_info(name: str, paths: list[Path], info: dict, list_conflicts: bool) -> None:
    """Show where a combined run's tasks came from and where its sources disagree."""
    short = distinguishing([run_label(p) for p in paths])
    if len(paths) > 1:
        print(f"\nCombined: {name}   [policy: {info['policy']}]")
        for path, n_rows in zip(paths, info["rows_per_source"]):
            lab = run_label(path)
            print(f"  {n_rows:>5} rows  -> {info['contributions'].get(lab, 0):>5} task(s) used"
                  f"   {short[lab]}")
        print(f"  {info['n_tasks']} unique task(s); {info['n_duplicated']} in more than "
              f"one run, {info['n_conflicting']} with disagreeing scores")
    elif info["n_duplicated"]:
        print(f"\n[{name}] {info['n_duplicated']} task(s) have duplicate rows in one "
              f"summary ({info['n_conflicting']} disagreeing); kept by "
              f"policy '{info['policy']}'")

    if info["n_conflicting"] and not list_conflicts:
        print("  (rerunning a task can legitimately change its score -- "
              "pass --list-conflicts to see them)")
    elif list_conflicts:
        for c in info["conflicts"]:
            cands = ", ".join(f"{d['score']:g}@{short.get(d['run'], d['run'])}"
                              for d in c["candidates"])
            print(f"    {c['application']}/{c['task_id'][:8]}  kept {c['score']:g} "
                  f"from {short.get(c['chosen'], c['chosen'])}   ({cands})")


def load_subset(subset_path: Path) -> set[tuple[str, str]]:
    with open(subset_path) as f:
        raw = json.load(f)
    return {(domain, tid) for domain, tids in raw.items() for tid in tids}


# --------------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------------- #
def resample_index(rng, n: int, n_boot: int, strata: np.ndarray | None) -> np.ndarray:
    """(n_boot, n) matrix of resampled positions, optionally within strata."""
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    idx = np.empty((n_boot, n), dtype=np.int64)
    col = 0
    for label in np.unique(strata):
        members = np.flatnonzero(strata == label)
        k = members.size
        idx[:, col : col + k] = members[rng.integers(0, k, size=(n_boot, k))]
        col += k
    return idx


def bca_bounds(x: np.ndarray, boot: np.ndarray, theta: float, alpha: float):
    """Bias-corrected and accelerated interval bounds."""
    # z0: bias correction from the fraction of resamples below the point estimate.
    frac = float(np.mean(boot < theta) + 0.5 * np.mean(boot == theta))
    frac = min(max(frac, 1e-9), 1 - 1e-9)
    z0 = NORM.inv_cdf(frac)

    # a: acceleration from the jackknife skew of leave-one-out means.
    n = x.size
    jack = (x.sum() - x) / (n - 1)
    dev = jack.mean() - jack
    denom = 6.0 * (np.sum(dev**2) ** 1.5)
    a = float(np.sum(dev**3) / denom) if denom > 0 else 0.0

    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = z0 + NORM.inv_cdf(q)
        adj = z0 + z / (1 - a * z)
        out.append(100.0 * NORM.cdf(adj))
    lo_pct, hi_pct = out
    return float(np.percentile(boot, lo_pct)), float(np.percentile(boot, hi_pct))


def bootstrap_mean(
    scores, n_boot: int, alpha: float, rng, method: str, strata=None
) -> dict | None:
    """Bootstrap CI for the mean of a per-task score vector."""
    x = np.asarray(scores, dtype=float)
    n = x.size
    if n == 0:
        return None
    theta = float(x.mean())
    strata_arr = np.asarray(strata) if strata is not None else None

    if np.all(x == x[0]):  # degenerate: every task scored identically
        return {"n": n, "mean": theta, "lo": theta, "hi": theta, "se": 0.0,
                "method": method, "degenerate": True}

    idx = resample_index(rng, n, n_boot, strata_arr)
    boot = x[idx].mean(axis=1)

    if method == "percentile":
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    elif method == "basic":
        hi_q, lo_q = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        lo, hi = 2 * theta - lo_q, 2 * theta - hi_q
    elif method == "bca":
        lo, hi = bca_bounds(x, boot, theta, alpha)
    else:
        raise ValueError(f"unknown method {method!r}")

    return {"n": n, "mean": theta, "lo": float(lo), "hi": float(hi),
            "se": float(boot.std(ddof=1)), "method": method, "degenerate": False}


def wilson_interval(x: np.ndarray, alpha: float) -> tuple[float, float] | None:
    """Closed-form binomial CI; only defined when every score is 0/1."""
    if not np.all(np.isin(x, (0.0, 1.0))):
        return None
    n = x.size
    if n == 0:
        return None
    z = NORM.inv_cdf(1 - alpha / 2)
    p = x.mean()
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def paired_delta(
    x_a: np.ndarray, x_b: np.ndarray, n_boot: int, alpha: float, rng, method: str
) -> dict:
    """Bootstrap the mean difference on tasks both runs share.

    Resamples *tasks* (not scores independently), so the per-task correlation
    between the two runs is preserved -- the delta CI is much tighter than
    eyeballing whether two marginal CIs overlap, and overlapping marginal CIs do
    not imply the difference is insignificant.
    """
    n = x_a.size
    d = x_a - x_b
    theta = float(d.mean())
    idx = resample_index(rng, n, n_boot, None)
    boot = d[idx].mean(axis=1)

    if method == "bca" and not np.all(d == d[0]):
        lo, hi = bca_bounds(d, boot, theta, alpha)
    elif method == "basic":
        hi_q, lo_q = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        lo, hi = 2 * theta - lo_q, 2 * theta - hi_q
    else:
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    # Two-sided bootstrap p-value for H0: delta == 0, by shifting the
    # bootstrap distribution to be centred on 0.
    shifted = boot - theta
    p = float((np.sum(np.abs(shifted) >= abs(theta)) + 1) / (n_boot + 1))

    return {"n": n, "mean_a": float(x_a.mean()), "mean_b": float(x_b.mean()),
            "delta": theta, "lo": float(lo), "hi": float(hi),
            "se": float(boot.std(ddof=1)), "p_value": p}


# --------------------------------------------------------------------------- #
# per-run analysis
# --------------------------------------------------------------------------- #
def analyse_run(scored: dict, args, rng) -> dict:
    by_domain: dict[str, list[float]] = defaultdict(list)
    for (domain, _), score in scored.items():
        by_domain[domain].append(score)

    all_scores = np.array(list(scored.values()), dtype=float)
    strata = (
        np.array([d for (d, _) in scored]) if args.stratify_by_domain else None
    )

    out = {
        "overall": bootstrap_mean(all_scores, args.n_boot, args.alpha, rng,
                                  args.method, strata),
        "domains": {
            d: bootstrap_mean(s, args.n_boot, args.alpha, rng, args.method)
            for d, s in sorted(by_domain.items())
        },
        "categories": {},
        "wilson_overall": wilson_interval(all_scores, args.alpha),
        "n_fractional": int(np.sum(~np.isin(all_scores, (0.0, 1.0)))),
    }
    for cat, domains in CATEGORIES.items():
        pooled = [s for d in domains for s in by_domain.get(d, [])]
        out["categories"][cat] = bootstrap_mean(
            pooled, args.n_boot, args.alpha, rng, args.method
        )
    return out


def print_row(label: str, st: dict | None, width: int = 22) -> None:
    if st is None:
        print(f"{label:<{width}} {'--':>6}   (no tasks)")
        return
    half = (st["hi"] - st["lo"]) / 2
    flag = "  [degenerate]" if st.get("degenerate") else ""
    print(f"{label:<{width}} {st['n']:>5}  {st['mean']:>7.4f}  "
          f"[{st['lo']:.4f}, {st['hi']:.4f}]  {half:>8.4f}  {st['se']:>7.4f}{flag}")


def print_run(name: str, res: dict, conf_pct: float) -> None:
    print(f"\n=== {name} ===")
    header = (f"{'domain':<22} {'n':>5}  {'acc':>7}  "
              f"{'{:.0f}% CI'.format(conf_pct):^18}  {'half-w':>8}  {'boot SE':>7}")
    print(header)
    print("-" * len(header))
    for domain, st in res["domains"].items():
        print_row(domain, st)
    print("-" * len(header))
    print_row("TOTAL", res["overall"])
    print()
    for cat, st in res["categories"].items():
        print_row(cat, st)

    if res["wilson_overall"]:
        lo, hi = res["wilson_overall"]
        print(f"\nWilson check (overall, binary scores): [{lo:.4f}, {hi:.4f}]")
    elif res["n_fractional"]:
        print(f"\n{res['n_fractional']} task(s) have fractional scores; "
              f"Wilson check skipped (not a proportion).")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Bootstrap CIs for OSWorld per-task scores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("exp_dirs", type=Path, nargs="*",
                    help="experiment dir(s), or a summary/results.json path; "
                         "each is scored as its own run")
    ap.add_argument("--combine", type=Path, nargs="+", action="append", metavar="DIR",
                    help="merge these dirs into ONE run (an interrupted run plus "
                         "the rerun that finished it); repeat for several runs")
    ap.add_argument("--combine-policy", choices=("latest", "first", "last"),
                    default="latest",
                    help="which row wins when runs overlap on a task")
    ap.add_argument("--list-conflicts", action="store_true",
                    help="print every task whose merged runs disagree")
    ap.add_argument("--write-combined", type=Path, metavar="PATH",
                    help="write the merged results.json (dir, or a .json path); "
                         "only valid with a single run")
    ap.add_argument("--baseline", type=Path, nargs="+",
                    help="run to paired-compare every exp_dir against; "
                         "several dirs are merged into one baseline")
    ap.add_argument("--subset", type=Path, default=DEFAULT_SUBSET,
                    help="restrict to task ids in this {domain: [uuid, ...]} file")
    ap.add_argument("--all-tasks", action="store_true",
                    help="score every task in the summary instead of a subset")
    ap.add_argument("--n-boot", type=int, default=10000,
                    help="number of bootstrap resamples")
    ap.add_argument("--conf", type=float, default=0.95, help="confidence level")
    ap.add_argument("--method", choices=("percentile", "basic", "bca"),
                    default="percentile", help="interval construction")
    ap.add_argument("--stratify-by-domain", action="store_true",
                    help="resample within each application, fixing the domain mix")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed")
    ap.add_argument("--json", type=Path,
                    help="also write one combined report covering every run here")
    ap.add_argument("--no-save", action="store_true",
                    help="do not write per-run results into each experiment folder")
    ap.add_argument("--save-name", default="bootstrap_ci.json",
                    help="filename written into each run's summary dir")
    args = ap.parse_args()
    args.alpha = 1.0 - args.conf

    if args.all_tasks:
        args.subset = None

    # One entry per logical run: a bare positional is a run of one dir, each
    # --combine group is a run merged from several.
    specs: list[list[Path]] = [[d] for d in args.exp_dirs]
    specs += [list(group) for group in (args.combine or [])]
    if not specs:
        ap.error("give at least one experiment dir, or --combine DIR [DIR ...]")
    if args.write_combined and len(specs) != 1:
        ap.error("--write-combined needs exactly one run "
                 f"(got {len(specs)}); rerun it per run")

    rng = np.random.default_rng(args.seed)
    subset = load_subset(args.subset) if args.subset else None

    print(f"Bootstrap: {args.n_boot} resamples, {args.method} interval, "
          f"{args.conf:.0%} confidence, seed {args.seed}"
          + (", stratified by domain" if args.stratify_by_domain else ""))
    if subset is not None:
        rel = args.subset
        try:
            rel = args.subset.resolve().relative_to(REPO_ROOT)
        except ValueError:
            pass
        print(f"Subset:    {rel}  ({len(subset)} tasks)")
    else:
        print("Subset:    none (every task in the summary)")

    runs: dict[str, dict] = {}
    run_paths: dict[str, Path] = {}
    run_merges: dict[str, dict] = {}
    for paths in specs:
        scored, info = merge_runs(paths, args.combine_policy)
        name = combined_label(paths)
        print_merge_info(name, paths, info, args.list_conflicts)

        if args.write_combined:
            dest = args.write_combined
            if dest.suffix != ".json":
                dest = dest / "osworld" / "summary" / "results.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            rows = sorted(info["chosen_rows"],
                          key=lambda e: (e.get("timestamp") or "",
                                         e["application"], e["task_id"]))
            with open(dest, "w") as f:
                json.dump(rows, f, indent=2)
            print(f"  Wrote merged summary ({len(rows)} tasks) to {dest}")

        if subset is not None:
            missing = len(subset) - len(subset & scored.keys())
            n_dropped = len(scored) - len(subset & scored.keys())
            scored = {k: v for k, v in scored.items() if k in subset}
            if missing or n_dropped:
                print(f"[{name}] {len(scored)}/{len(subset)} subset task(s) scored; "
                      f"{missing} missing from summary, "
                      f"{n_dropped} non-subset task(s) dropped")
        runs[name] = scored
        run_paths[name] = paths[0]
        run_merges[name] = {k: v for k, v in info.items() if k != "chosen_rows"}

    base_name = combined_label(args.baseline) if args.baseline else None
    report = {"config": {"n_boot": args.n_boot, "method": args.method,
                         "conf": args.conf, "seed": args.seed,
                         "stratified": args.stratify_by_domain,
                         "subset": str(args.subset) if args.subset else None,
                         "combine_policy": args.combine_policy,
                         "baseline": base_name},
              "runs": {}, "comparisons": {}, "merges": run_merges}

    for name, scored in runs.items():
        res = analyse_run(scored, args, rng)
        report["runs"][name] = res
        print_run(name, res, args.conf * 100)

    if args.baseline:
        base_scored, base_info = merge_runs(args.baseline, args.combine_policy)
        print_merge_info(f"baseline: {base_name}", args.baseline, base_info,
                         args.list_conflicts)
        if subset is not None:
            base_scored = {k: v for k, v in base_scored.items() if k in subset}
        print(f"\n=== Paired vs baseline: {base_name} ===")
        header = (f"{'run':<46} {'n':>5}  {'run':>7}  {'base':>7}  {'delta':>8}  "
                  f"{'{:.0f}% CI'.format(args.conf * 100):^18}  {'p':>6}")
        print(header)
        print("-" * len(header))
        for name, scored in runs.items():
            common = sorted(scored.keys() & base_scored.keys())
            if not common:
                print(f"{name:<46} no shared tasks with baseline")
                continue
            cmp = paired_delta(
                np.array([scored[k] for k in common]),
                np.array([base_scored[k] for k in common]),
                args.n_boot, args.alpha, rng, args.method,
            )
            sig = "*" if (cmp["lo"] > 0) or (cmp["hi"] < 0) else " "
            print(f"{name[:46]:<46} {cmp['n']:>5}  {cmp['mean_a']:>7.4f}  "
                  f"{cmp['mean_b']:>7.4f}  {cmp['delta']:>+8.4f}  "
                  f"[{cmp['lo']:+.4f}, {cmp['hi']:+.4f}] {sig} {cmp['p_value']:>6.4f}")
            n_only_a = len(scored.keys() - base_scored.keys())
            n_only_b = len(base_scored.keys() - scored.keys())
            if n_only_a or n_only_b:
                print(f"{'':<46}  ({n_only_a} task(s) only in run, "
                      f"{n_only_b} only in baseline -- both dropped)")
            report["comparisons"][name] = cmp
        print("\n* = CI excludes 0. Deltas are paired on shared tasks, so an "
              "overlap between the two runs' marginal CIs above does not mean "
              "the difference is insignificant.")

    # Per-run artefact, written next to that run's results.json so the numbers
    # travel with the experiment rather than living only in a shell scrollback.
    if not args.no_save:
        print()
        for name, res in report["runs"].items():
            payload = {
                "config": report["config"],
                "run": name,
                "merge": run_merges[name],
                "analysis": res,
                "comparison_vs_baseline": report["comparisons"].get(name),
            }
            dest = summary_dir(run_paths[name]) / args.save_name
            with open(dest, "w") as f:
                json.dump(payload, f, indent=2)
            print(f"Wrote {dest}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
