#!/usr/bin/env python3
"""Split claw-eval tasks of a tag into calibration (~10%) and evaluation sets.

Stratified by task.yaml `category` using largest-remainder apportionment, so
the calibration set mirrors the category mix of the full set without forcing
a task out of every singleton category (those stay in evaluation).

Run from repo root:
    python scripts/claw_eval/make_calibration_split.py [--tag multimodal] [--seed N]

Writes one task-dir name per line to:
    benchmarks/claw-eval/task_splits/<tag>_calibration.txt
    benchmarks/claw-eval/task_splits/<tag>_evaluation.txt
Feed these to the runner via the `task_list` config key (--task-list).
"""
import argparse
import random
from pathlib import Path

import yaml

TASKS_DIR = Path("benchmarks/claw-eval/tasks")
OUT_DIR = Path("benchmarks/claw-eval/task_splits")
CAL_FRACTION = 0.10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="multimodal")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    by_category: dict[str, list[str]] = {}
    for task_dir in sorted(TASKS_DIR.iterdir()):
        task_yaml = task_dir / "task.yaml"
        if not task_yaml.exists():
            continue
        with open(task_yaml) as f:
            td = yaml.safe_load(f)
        if args.tag not in (td.get("tags") or []):
            continue
        by_category.setdefault(td.get("category", "unknown"), []).append(task_dir.name)

    total = sum(len(v) for v in by_category.values())
    if total == 0:
        raise SystemExit(f"No tasks found with tag '{args.tag}' under {TASKS_DIR}")
    target = round(total * CAL_FRACTION)

    # Largest-remainder apportionment of `target` slots across categories.
    quotas = {c: len(v) * target / total for c, v in by_category.items()}
    n_cal = {c: int(q) for c, q in quotas.items()}
    leftover = target - sum(n_cal.values())
    for c in sorted(quotas, key=lambda c: quotas[c] - n_cal[c], reverse=True)[:leftover]:
        n_cal[c] += 1

    calibration: list[str] = []
    evaluation: list[str] = []
    for category in sorted(by_category):
        tasks = by_category[category].copy()
        rng.shuffle(tasks)
        k = n_cal[category]
        calibration += tasks[:k]
        evaluation += tasks[k:]
        print(f"  {category:25s}  total={len(tasks):3d}  cal={k:2d}  eval={len(tasks) - k:3d}")

    print(f"\nTotal: {total}  |  calibration: {len(calibration)} "
          f"({100 * len(calibration) / total:.1f}%)  |  evaluation: {len(evaluation)} "
          f"({100 * len(evaluation) / total:.1f}%)")

    OUT_DIR.mkdir(exist_ok=True)
    out_cal = OUT_DIR / f"{args.tag}_calibration.txt"
    out_eval = OUT_DIR / f"{args.tag}_evaluation.txt"
    out_cal.write_text("\n".join(sorted(calibration)) + "\n")
    out_eval.write_text("\n".join(sorted(evaluation)) + "\n")

    print(f"\nWrote {out_cal}")
    print(f"Wrote {out_eval}")


if __name__ == "__main__":
    main()
