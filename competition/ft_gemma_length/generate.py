"""Run source generation, teacher revisions, or quality judging via Chat Completions."""

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from build_dataset import (
    JUDGE_PROMPT,
    LINE_BREAK,
    SOURCE_PROMPT,
    check_length,
    normalize,
    passes_quality,
    read_rows,
    validated_scores,
    write_rows,
)


def completion(endpoint, key, model, messages, limit):
    payload = {"model": model, "messages": messages, "max_tokens": limit, "temperature": 0.3}
    request = Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for retry in range(5):
        try:
            with urlopen(request, timeout=60) as response:
                result = json.load(response)
            choice = result["choices"][0]
            if choice["finish_reason"] == "length":
                raise ValueError(f"{model} hit the output token limit")
            return choice["message"]["content"], result["model"]
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or retry == 4:
                raise
        except (URLError, TimeoutError):
            if retry == 4:
                raise
        time.sleep(2 ** (retry + 1))
    raise AssertionError("Unreachable")


def user_message(prompt):
    return {"role": "user", "content": prompt}


def generate_source(spec, complete):
    prompt = SOURCE_PROMPT.format(**spec)
    for _ in range(3):
        output, model = complete([user_message(prompt)], 2500)
        source = normalize(output)
        if 300 <= len(source) <= 1500 and not LINE_BREAK.search(output):
            return {**spec, "source": source, "model": model}
        prompt = (
            SOURCE_PROMPT.format(**spec) + f"前回は{len(source)}字でした。指定の長さを目安に、改行せず書いてください。"
        )
    raise ValueError(f"No valid source for {spec['topic']}")


def teach(task, complete, max_revisions):
    messages = list(task["messages"])
    attempts = []
    for _ in range(max_revisions + 1):
        output, model = complete(messages, 1000)
        attempts.append({"id": task["id"], "output": output, "model": model})
        _, revision = check_length(task, output)
        if revision is None:
            break
        messages.extend([{"role": "assistant", "content": output}, user_message(revision)])
    return attempts


def judge(row, complete):
    prompt = row["prompt"]
    for _ in range(3):
        output, model = complete([user_message(prompt)], 500)
        try:
            parsed = json.loads(output)
            score = {**parsed, "id": row["id"], "model": model}
            validated_scores([score])
            return score
        except (ValueError, KeyError, TypeError):
            prompt = row["prompt"] + "\nコードブロックや前置きを付けず、有効なJSONオブジェクトのみを返してください。"
    raise ValueError(f"No valid judgment for {row['id']}")


def eval_requests(tasks, predictions):
    by_id = {row["id"]: row for row in predictions}
    if len(by_id) != len(predictions) or by_id.keys() != {row["id"] for row in tasks}:
        raise ValueError("Predictions must cover every evaluation task exactly once")
    for task in tasks:
        answer, feedback = check_length(task, by_id[task["id"]]["output"])
        yield {
            "id": task["id"],
            "chars": len(answer),
            "length_pass": feedback is None,
            "prompt": JUDGE_PROMPT.format(instruction=task["instruction"], source=task["source"], answer=answer),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sources", "teach", "judge", "eval-requests", "score"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--judgments", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--endpoint", default="https://openrouter.ai/api/v1/chat/completions")
    parser.add_argument("--key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-revisions", type=int, choices=(3, 4), default=4)
    args = parser.parse_args()

    rows = read_rows(args.input)
    if args.stage == "eval-requests":
        if args.predictions is None:
            parser.error("eval-requests needs --predictions")
        write_rows(args.output, eval_requests(rows, read_rows(args.predictions)))
        return
    if args.stage == "score":
        if args.judgments is None or not rows:
            parser.error("score needs nonempty evaluation requests and --judgments")
        scores = validated_scores(read_rows(args.judgments))
        if scores.keys() != {row["id"] for row in rows}:
            raise ValueError("Judgments must cover exactly the evaluation requests")
        quality_ok = {key for key, value in scores.items() if passes_quality(value)}
        length_ok = {row["id"] for row in rows if row["length_pass"]}
        write_rows(
            args.output,
            [
                {
                    "examples": len(rows),
                    "length_pass": len(length_ok),
                    "quality_pass": len(quality_ok),
                    "both_pass": len(length_ok & quality_ok),
                }
            ],
        )
        return

    if not args.model or not os.getenv(args.key_env):
        parser.error(f"{args.stage} needs --model and a populated {args.key_env}")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    rng = random.Random(args.seed)
    if args.stage == "sources":
        rows = [{**row, "length": rng.randint(300, 1500)} for row in rows]

    def complete(messages, limit):
        return completion(args.endpoint, os.environ[args.key_env], args.model, messages, limit)

    def run(row):
        if args.stage == "sources":
            return [generate_source(row, complete)]
        if args.stage == "teach":
            return teach(row, complete, args.max_revisions)
        return [judge(row, complete)]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, rows))
    write_rows(args.output, (item for result in results for item in result))


if __name__ == "__main__":
    main()
