"""Grade fixed Japanese editing predictions and preserve per-task judgments."""

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from build_dataset import passes_quality, read_rows, validated_scores
from generate import completion, eval_requests, judge

JUDGE = "openai/gpt-4.1-mini"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


def score(tasks, predictions, judgments, summary_path, key, workers):
    eval_rows = read_rows(tasks)
    request_rows = list(eval_requests(eval_rows, read_rows(predictions)))
    task_by_id = {row["id"]: row for row in eval_rows}
    request_hashes = {row["id"]: hashlib.sha256(row["prompt"].encode()).hexdigest() for row in request_rows}
    known = {}
    if judgments.exists():
        known = validated_scores(read_rows(judgments))
        if not all(row.get("request_sha256") == request_hashes.get(key) for key, row in known.items()):
            raise ValueError("Existing judgments belong to a different set of requests")

    ask_judge = partial(judge, complete=partial(completion, ENDPOINT, key, JUDGE))
    pending = [row for row in request_rows if row["id"] not in known]
    with ThreadPoolExecutor(max_workers=workers) as pool, judgments.open("a", encoding="utf-8") as output:
        for request, result in zip(pending, pool.map(ask_judge, pending), strict=True):
            task_id = request["id"]
            quality = passes_quality(result)
            record = {
                **result,
                "request_sha256": request_hashes[task_id],
                "source_id": task_by_id[task_id]["source_id"],
                "constraint": task_by_id[task_id]["constraint"],
                "length_pass": request["length_pass"],
                "chars": request["chars"],
                "quality_pass": quality,
                "both_pass": request["length_pass"] and quality,
            }
            known[task_id] = record
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
    if known.keys() != request_hashes.keys():
        raise ValueError("Incomplete judgments")

    results = Counter()
    by_constraint = {constraint: Counter() for constraint in ("exact", "range", "maximum")}
    for row in known.values():
        counts = {field: int(row[field]) for field in ("length_pass", "quality_pass", "both_pass")}
        results.update(counts)
        by_constraint[row["constraint"]].update(n=1, **counts)
    summary = {
        "n": len(known),
        **results,
        "by_constraint": by_constraint,
        "judge_requested": JUDGE,
        "judge_models": sorted({row["model"] for row in known.values()}),
        "rubric": {"faithfulness": 5, "coverage": 4, "fluency": 4},
        "eval_sha256": hashlib.sha256(tasks.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    score(args.eval, args.predictions, args.judgments, args.summary, os.environ["OPENROUTER_API_KEY"], args.workers)


if __name__ == "__main__":
    main()
