"""Judge unique adapter completions and select length and quality preference pairs."""

import argparse
import hashlib
import json
import logging
import os
import shlex
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from build_dataset import JUDGE_PROMPT, LINE_BREAK, QUALITY_FIELDS, check_length, passes_quality, read_rows
from generate import completion, judge

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
JUDGE_MODEL = "openai/gpt-4.1-mini"
MAX_DISTANCE = 12
logger = logging.getLogger(__name__)


def read_api_key(dotenv):
    if key := os.environ.get("OPENROUTER_API_KEY"):
        return key
    for raw in dotenv.read_text(encoding="utf-8").splitlines():
        name, _, value = raw.strip().removeprefix("export ").partition("=")
        if name.strip() == "OPENROUTER_API_KEY":
            fields = shlex.split(value, comments=True)
            if len(fields) == 1 and fields[0]:
                return fields[0]
    raise ValueError("OPENROUTER_API_KEY is missing")


def load_attempts(path):
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in raw[: raw.rfind("\n") + 1].splitlines()]


def atomically_write_jsonl(path, rows):
    staging = path.with_suffix(".new")
    with staging.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(path)


def collect_requests(tasks, attempts):
    requests = {}
    observed = set()
    for attempt in attempts:
        task = tasks[attempt["id"]]
        provenance = (task["id"], attempt["sample"], attempt["revision"])
        if provenance in observed:
            raise ValueError(f"Duplicate attempt provenance: {provenance}")
        observed.add(provenance)
        answer, feedback = check_length(task, attempt["output"])
        chars = len(answer)
        length_pass = feedback is None
        distance = max(task["min_chars"] - chars, chars - task["max_chars"], 0)
        if chars != attempt["chars"] or length_pass != attempt["length_pass"]:
            raise ValueError(f"Machine verification disagrees for {provenance}")
        if not attempt["terminated"] or not answer or LINE_BREAK.search(attempt["output"]) or distance > MAX_DISTANCE:
            continue
        prompt = JUDGE_PROMPT.format(instruction=task["instruction"], source=task["source"], answer=answer)
        digest = hashlib.sha256((task["id"] + "\n" + prompt).encode()).hexdigest()
        if digest in requests:
            requests[digest]["provenance"].append(provenance)
            continue
        requests[digest] = {
            "id": digest,
            "task_id": task["id"],
            "provenance": [provenance],
            "constraint": task["constraint"],
            "output": answer,
            "chars": chars,
            "length_pass": length_pass,
            "distance": distance,
            "prompt": prompt,
        }
    return requests


def quality_rank(row):
    score = row["judgment"]
    return (score["faithfulness"], score["coverage"] + score["fluency"], score["fluency"])


def assistant_answer(text):
    return [{"role": "assistant", "content": text}]


def export_pairs(tasks, attempts, requests, scores, output):
    by_task = defaultdict(list)
    candidate_audit = []
    for digest, request in requests.items():
        score = scores.get(digest)
        row = {**request, "judgment": score, "quality_pass": passes_quality(score) if score else None}
        candidate_audit.append(row)
        if score:
            by_task[request["task_id"]].append(row)

    pairs, audit = [], []
    for task_id, candidates in by_task.items():
        chosen = [row for row in candidates if row["length_pass"] and row["quality_pass"]]
        if not chosen:
            continue
        positive = max(chosen, key=lambda row: (quality_rank(row), row["id"]))
        length_failures = [row for row in candidates if not row["length_pass"] and row["quality_pass"]]
        quality_failures = [row for row in candidates if row["length_pass"] and not row["quality_pass"]]
        negatives = {}
        if length_failures:
            negatives["length"] = min(
                length_failures,
                key=lambda row: (row["distance"], tuple(-score for score in quality_rank(row)), row["id"]),
            )
        if quality_failures:
            negatives["quality"] = min(
                quality_failures, key=lambda row: (abs(row["chars"] - positive["chars"]), quality_rank(row), row["id"])
            )
        for reason, negative in negatives.items():
            task = tasks[task_id]
            if positive["output"] == negative["output"]:
                raise ValueError(f"Identical candidate outputs for {task_id}")
            pairs.append(
                {
                    "prompt": task["messages"],
                    "chosen": assistant_answer(positive["output"]),
                    "rejected": assistant_answer(negative["output"]),
                }
            )
            audit.append(
                {
                    "task_id": task_id,
                    "source_id": task["source_id"],
                    "constraint": task["constraint"],
                    "bounds": [task["min_chars"], task["max_chars"]],
                    "reason": reason,
                    "chosen": {key: value for key, value in positive.items() if key != "prompt"},
                    "rejected": {key: value for key, value in negative.items() if key != "prompt"},
                }
            )
    atomically_write_jsonl(output / "candidate_audit.jsonl", candidate_audit)
    atomically_write_jsonl(output / "pair_audit.jsonl", audit)
    atomically_write_jsonl(output / "dpo.jsonl", pairs)
    summary = {
        "generation_attempts": len(attempts),
        "eligible_unique_candidates": len(requests),
        "judged_candidates": sum(digest in scores for digest in requests),
        "pairs": len(pairs),
        "unique_prompts_in_pairs": len({row["task_id"] for row in audit}),
        "pair_reason": dict(Counter(row["reason"] for row in audit)),
        "pair_constraints": dict(Counter(row["constraint"] for row in audit)),
        "length_negative_distances": dict(
            sorted(Counter(row["rejected"]["distance"] for row in audit if row["reason"] == "length").items())
        ),
        "judge_model_requested": JUDGE_MODEL,
        "judge_fields": list(QUALITY_FIELDS),
        "training_task_count": len(tasks),
    }
    temp_summary = output / "summary.new"
    temp_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_summary.replace(output / "summary.json")
    logger.info("Candidate audit: %s", summary)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dotenv", type=Path, required=True)
    parser.add_argument("--generation-done", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    task_rows = read_rows(args.tasks)
    tasks = {row["id"]: row for row in task_rows}
    if len(task_rows) != len(tasks):
        raise ValueError("Training tasks must have unique IDs")
    progress = args.output / "judge_outputs.jsonl"
    scores = {row["id"]: row for row in read_rows(progress)} if progress.exists() else {}
    complete = partial(completion, ENDPOINT, read_api_key(args.dotenv), JUDGE_MODEL)
    failed = Counter()
    with progress.open("a", encoding="utf-8") as record, ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            attempts = load_attempts(args.attempts)
            requests = collect_requests(tasks, attempts)
            pending = {
                pool.submit(judge, request, complete): digest
                for digest, request in requests.items()
                if digest not in scores and failed[digest] < 2
            }
            for future in as_completed(pending):
                digest = pending[future]
                try:
                    score = future.result()
                except (OSError, ValueError) as error:
                    failed[digest] += 1
                    logger.warning("Judgment %s failed: %s", digest[:12], type(error).__name__)
                    continue
                record.write(json.dumps(score, ensure_ascii=False) + "\n")
                record.flush()
                scores[digest] = score
            if attempts:
                export_pairs(tasks, attempts, requests, scores, args.output)
            finished = args.generation_done is None or args.generation_done.exists()
            if finished and len(attempts) == len(load_attempts(args.attempts)):
                missing = [digest for digest in requests if digest not in scores]
                if missing and any(failed[digest] < 2 for digest in missing):
                    continue
                if missing:
                    raise RuntimeError(f"{len(missing)} judge requests exhausted retries")
                return
            time.sleep(5)


if __name__ == "__main__":
    main()
