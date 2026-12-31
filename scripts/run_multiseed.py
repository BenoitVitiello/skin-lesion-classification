#!/usr/bin/env python3
"""Run train+evaluate over multiple seeds and aggregate key metrics."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev

if __package__:
    from .compare_runs import METRICS, run_scores, write_table
else:
    from compare_runs import METRICS, run_scores, write_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-seed runner for HAM10000 classifiers.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-prefix", type=str, default="multiseed")
    parser.add_argument("--seeds", type=str, default="42,1337,2025")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Fixed group partition for every model seed.")
    parser.add_argument("--train-extra", type=str, default="")
    parser.add_argument("--finalize-extra", type=str, default="")
    parser.add_argument("--eval-extra", type=str, default="")
    parser.add_argument(
        "--audit-integrity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Check the split before evaluating each model.",
    )
    parser.add_argument(
        "--hash-check",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable expensive binary hash duplicate checks in integrity audit.",
    )
    parser.add_argument("--python", type=str, default=sys.executable)
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide a nonempty list of distinct seeds.")
    train, finalize, evaluate = map(shlex.split, (args.train_extra, args.finalize_extra, args.eval_extra))
    reserved = {"--seed", "--split-seed", "--run-name", "--results-dir"}
    if any(token.split("=", 1)[0] in reserved for token in train + finalize + evaluate):
        raise ValueError("Extra arguments cannot override seeds or output locations.")

    root = Path(__file__).resolve().parents[1]
    results = args.results_dir.resolve()
    def run(*command):
        subprocess.run([args.python, *command], cwd=root, check=True)

    rows = []
    for seed in seeds:
        name = f"{args.run_prefix}_seed{seed}"
        directory = results / name
        common = ["--results-dir", str(results), "--run-name", name]
        seeded = [*common, "--seed", str(seed)]

        run("-m", "src.train", *seeded, "--split-seed", str(args.split_seed), *train)
        if args.audit_integrity:
            flags = ["--hash-check"] if args.hash_check else []
            run("scripts/audit_data_integrity.py", *common, *flags)
        run("scripts/finalize_run.py", *seeded, *finalize)
        run("-m", "src.evaluate", *seeded, "--strict-run-config", *evaluate)

        metrics = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))
        split = json.loads((directory / "split_report.json").read_text(encoding="utf-8"))
        rows.append({
            "run_name": name, "seed": seed, "split_seed": args.split_seed,
            **run_scores(metrics), "leakage_detected": split["leakage_detected"],
        })

    aggregate = {}
    for key in METRICS:
        values = [row[key] for row in rows]
        aggregate[key] = {"mean": mean(values), "std": pstdev(values)}
    leakage = any(row["leakage_detected"] for row in rows)
    aggregate["leakage_detected"] = {"any_true": leakage, "all_false": not leakage}
    summary = {
        "run_prefix": args.run_prefix, "seeds": seeds, "split_seed": args.split_seed,
        "interpretation": "Training-seed variability on a fixed partition.",
        "n_runs": len(rows), "runs": rows, "aggregate": aggregate,
    }
    write_table(results / f"{args.run_prefix}_summary.csv", rows)
    path = results / f"{args.run_prefix}_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
