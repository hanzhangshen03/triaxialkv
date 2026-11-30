#!/usr/bin/env python3
"""Split OSWorld tasks into calibration (5%) and test (95%) sets.

Stratified by domain so every domain is represented.
Run from repo root:
    python scripts/OSWorld/make_calibration_split.py [--seed N]
"""
import argparse
import json
import math
import random
from pathlib import Path

EVAL_EXAMPLES = Path("benchmarks/OSWorld/evaluation_examples")
SOURCE = EVAL_EXAMPLES / "test_nogdrive.json"
OUT_CALIB = EVAL_EXAMPLES / "test_calibration.json"
OUT_TEST = EVAL_EXAMPLES / "test_test.json"
CAL_FRACTION = 0.05


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    with open(SOURCE) as f:
        all_tasks: dict[str, list[str]] = json.load(f)

    calibration: dict[str, list[str]] = {}
    test: dict[str, list[str]] = {}

    total_cal = 0
    for domain, uuids in all_tasks.items():
        shuffled = uuids.copy()
        rng.shuffle(shuffled)
        # at least 1 per domain, proportional otherwise
        n_cal = max(1, round(len(uuids) * CAL_FRACTION))
        cal = shuffled[:n_cal]
        tst = shuffled[n_cal:]
        calibration[domain] = cal
        test[domain] = tst
        total_cal += n_cal
        print(f"  {domain:25s}  total={len(uuids):3d}  cal={n_cal:2d}  test={len(tst):3d}")

    total = sum(len(v) for v in all_tasks.values())
    print(f"\nTotal: {total}  |  calibration: {total_cal} ({100*total_cal/total:.1f}%)"
          f"  |  test: {total - total_cal} ({100*(total - total_cal)/total:.1f}%)")

    with open(OUT_CALIB, "w") as f:
        json.dump(calibration, f, indent=2)
    with open(OUT_TEST, "w") as f:
        json.dump(test, f, indent=2)

    print(f"\nWrote {OUT_CALIB}")
    print(f"Wrote {OUT_TEST}")


if __name__ == "__main__":
    main()
