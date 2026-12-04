#!/usr/bin/env python3
"""Compare soft-trie experiment result files.

Usage:
    python training/analyze_soft_trie.py .scratch/sweep30/results.json ...
    python training/analyze_soft_trie.py --sort heldout .scratch/*/results.json

Each results.json may contain any number of runs.  Runs with the same
(train_count, config) are pooled across seeds.  The held-out SDF IoU is the
number to optimise when the training count is smaller than the dataset.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_runs(paths: list[Path]) -> list[dict]:
    runs: list[dict] = []
    for path in paths:
        data = json.loads(path.read_text())
        for run in data.get("runs", []):
            run["_source"] = str(path)
            runs.append(run)
    return runs


def value(run: dict, group: str, key: str) -> float:
    node = run.get("metrics", {}).get(group, {})
    raw = node.get(key, float("nan"))
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float("nan")


def mean_std(values: list[float]) -> tuple[float, float]:
    clean = [v for v in values if not math.isnan(v)]
    if not clean:
        return float("nan"), float("nan")
    mean = sum(clean) / len(clean)
    if len(clean) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in clean) / (len(clean) - 1)
    return mean, math.sqrt(var)


def fmt(mean: float, std: float, width: int = 6) -> str:
    if math.isnan(mean):
        return " " * width + "nan"
    if std > 0:
        return f"{mean:{width}.3f}±{std:.2f}"
    return f"{mean:{width}.3f}  "


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--sort",
        choices=["heldout", "all", "energy", "diversity", "params"],
        default="heldout",
        help="ranking metric within each train-count block",
    )
    parser.add_argument(
        "--counts",
        type=int,
        nargs="*",
        default=None,
        help="only show these train counts",
    )
    args = parser.parse_args()

    runs = load_runs(args.paths)
    if not runs:
        raise SystemExit("no runs found")

    grouped: dict[tuple[int, str], list[dict]] = {}
    for run in runs:
        key = (int(run["train_count"]), str(run["config"]["name"]))
        grouped.setdefault(key, []).append(run)

    counts = sorted({key[0] for key in grouped}, reverse=True)
    if args.counts:
        counts = [c for c in counts if c in set(args.counts)]

    for count in counts:
        rows = []
        for (run_count, name), group in grouped.items():
            if run_count != count:
                continue
            heldout_iou = mean_std(
                [value(r, "sdf_volume", "best_iou_heldout_mean") for r in group]
            )
            heldout_cover = mean_std(
                [value(r, "sdf_volume", "heldout_coverage_iou") for r in group]
            )
            all_iou = mean_std(
                [value(r, "sdf_volume", "best_iou_all_mean") for r in group]
            )
            energy = mean_std([value(r, "all", "energy") for r in group])
            diversity = mean_std([value(r, "all", "diversity_ratio") for r in group])
            params = group[0]["train"]["trainable_params"]
            rows.append(
                {
                    "name": name,
                    "n": len(group),
                    "heldout_iou": heldout_iou,
                    "heldout_cover": heldout_cover,
                    "all_iou": all_iou,
                    "energy": energy,
                    "diversity": diversity,
                    "params": params,
                }
            )

        if not rows:
            continue

        sort_key = {
            "heldout": lambda r: -r["heldout_iou"][0],
            "all": lambda r: -r["all_iou"][0],
            "energy": lambda r: r["energy"][0],
            "diversity": lambda r: -r["diversity"][0],
            "params": lambda r: r["params"],
        }[args.sort]
        rows.sort(key=lambda r: (math.isnan(sort_key(r)), sort_key(r)))

        print(f"\n== train cats: {count} ==")
        header = (
            f"{'config':30s} {'n':>2s} {'hIoU':>11s} {'hcover':>11s} "
            f"{'allIoU':>11s} {'energy':>11s} {'div':>11s} {'params':>7s}"
        )
        print(header)
        print("-" * len(header))
        for row in rows:
            print(
                f"{row['name']:30s} {row['n']:2d} "
                f"{fmt(*row['heldout_iou'], 11)} "
                f"{fmt(*row['heldout_cover'], 11)} "
                f"{fmt(*row['all_iou'], 11)} "
                f"{fmt(*row['energy'], 11)} "
                f"{fmt(*row['diversity'], 11)} "
                f"{row['params']:7d}"
            )


if __name__ == "__main__":
    main()
