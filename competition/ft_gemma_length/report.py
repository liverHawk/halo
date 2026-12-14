"""Check evaluation artifacts and pool three registered evaluation seeds."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from build_dataset import read_rows

SEEDS = (42, 43, 44)
MODELS = ("base", "sft", "dpo")


def index(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate task IDs")
    return result


def summarize(tasks, folder):
    task_index = index(read_rows(tasks))
    eval_hash = hashlib.sha256(tasks.read_bytes()).hexdigest()
    counts = defaultdict(Counter)
    per_seed = {}
    deltas = defaultdict(lambda: defaultdict(int))
    for seed in SEEDS:
        per_seed[seed] = {}
        judgments = {}
        for model in MODELS:
            stem = folder / f"{model}-{seed}"
            raw = stem.with_suffix(".jsonl")
            prediction_rows = index(read_rows(raw))
            graded = index(read_rows(stem.with_suffix(".judgments.jsonl")))
            summary = json.loads(stem.with_suffix(".summary.json").read_text())
            if (
                summary["eval_sha256"] != eval_hash
                or summary["predictions_sha256"] != hashlib.sha256(raw.read_bytes()).hexdigest()
                or task_index.keys() != prediction_rows.keys()
                or task_index.keys() != graded.keys()
            ):
                raise ValueError(f"Evaluation evidence does not match {stem}")
            judgments[model] = graded
            per_seed[seed][model] = summary["both_pass"]
            for task_id, row in graded.items():
                task = task_index[task_id]
                if (row["constraint"], row["source_id"]) != (task["constraint"], task["source_id"]):
                    raise ValueError(f"Judgment metadata differs for {task_id}")
                if row["both_pass"] != (row["length_pass"] and row["quality_pass"]):
                    raise ValueError(f"Inconsistent both_pass for {task_id}")
                for subset in ("overall", row["constraint"]):
                    counts[model, subset].update(
                        n=1,
                        length_pass=row["length_pass"],
                        quality_pass=row["quality_pass"],
                        both_pass=row["both_pass"],
                    )
        for model in ("sft", "dpo"):
            for task_id, task in task_index.items():
                deltas[model][task["source_id"]] += int(judgments[model][task_id]["both_pass"]) - int(
                    judgments["base"][task_id]["both_pass"]
                )

    bootstrap = {}
    denominator = len(task_index) * len(SEEDS)
    for model, per_source in deltas.items():
        values = list(per_source.values())
        random = Random(42)
        draws = sorted(sum(random.choices(values, k=len(values))) / denominator for _ in range(10000))
        bootstrap[model] = [draws[250], draws[9749]]
    return {
        "tasks": len(task_index),
        "sources": len({row["source_id"] for row in task_index.values()}),
        "seeds": list(SEEDS),
        "eval_sha256": eval_hash,
        "both_pass_per_seed": per_seed,
        "results": {
            model: {subset: counts[model, subset] for subset in ("overall", "exact", "range", "maximum")}
            for model in MODELS
        },
        "paired_source_bootstrap_delta_vs_base_95pct": bootstrap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.eval, args.artifacts)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
