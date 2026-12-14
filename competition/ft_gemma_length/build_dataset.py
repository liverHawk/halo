"""Build and score Japanese editing tasks with NFC code-point limits."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

COUNT_RULE = (
    "文字数はNFC正規化後に前後の空白を除き、Pythonのlen()で数えます。"
    "句読点・記号・英数字・本文中の空白も数えます。改行は禁止です。"
)
FACT_RULE = (
    "元の文章にない事実・数字・固有名詞・因果を足さないでください。"
    "言い換えは構いませんが、意味を広げたり狭めたりして事実を折り曲げないでください。"
)
SOURCE_PROMPT = """あなたは多様な日本語文章を書くライターです。日本語の文章を1つ書いてください。
ジャンル: {genre}
トピック: {topic}
長さ: およそ{length}字
文体: {style}
固有名詞や数字を適度に含め、要約したときに残すべき要点を明確にしてください。
見出し、箇条書き、前置きは付けず、本文だけを出力してください。"""
TEACHER_PROMPT = """あなたは日本語の文字数を厳密に管理する編集者です。

課題: {instruction}
{rule}
{fact_rule}

元の文章:
{source}

条件を満たす本文だけを出力してください。説明や文字数の表記は書かないでください。"""
REVISION_PROMPT = """あなたの出力は{actual}字でした。目標は{target}です。
{correction}
意味と要点を保ち、{fact_rule}
修正後の本文だけを出力してください。
{rule}

前回の出力:
{previous}"""
JUDGE_PROMPT = """あなたは日本語文章の品質を評価する審査員です。
元の文章と課題に照らし、次の3項目を整数の1〜5で評価してください。文字数は評価対象外です。
- faithfulness: 元の文章にない事実を加えていないか、数字・固有名詞・因果を折り曲げていないか。少しでも広げ・狭め・読み替えがあれば4以下
- coverage: 課題に照らして重要な要点が残っているか
- fluency: 日本語として自然か、文の途切れや不自然な詰め込みがないか

課題: {instruction}
元の文章:
{source}
出力:
{answer}

次の形式のJSONのみを出力してください。
{{"faithfulness": 1, "coverage": 1, "fluency": 1, "reason": "短い理由"}}"""
TASKS = {
    "summary": ("要約してください", (55, 70, 85, 100, 120)),
    "headline": ("見出しを1つ付けてください", (16, 20, 24, 28, 32)),
    "rewrite": ("内容を保って読みやすく書き直してください", (110, 130, 150, 170, 200)),
}
QUALITY_FIELDS = ("faithfulness", "coverage", "fluency")
REQUIRED_FAITHFULNESS = 5
MINIMUM_SUPPORTING_SCORE = 4
LINE_BREAK = re.compile(r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")


def normalize(text):
    return unicodedata.normalize("NFC", text).strip()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def constraint(kind, n):
    if kind == "exact":
        return n, n, f"{n}字ちょうど"
    if kind == "maximum":
        minimum = (4 * n + 4) // 5
        return minimum, n, f"{n}字以内（{minimum}字以上）"
    maximum = n + max(4, n // 10)
    return n, maximum, f"{n}〜{maximum}字"


def build_tasks(train_sources, eval_sources, seed):
    sources = {
        split: [(row, normalize(row["source"])) for row in rows]
        for split, rows in (("train", train_sources), ("eval", eval_sources))
    }
    for split, rows in sources.items():
        if not rows:
            raise ValueError(f"{split} has no sources")
        for raw, source in rows:
            if not 300 <= len(source) <= 1500 or LINE_BREAK.search(raw["source"]):
                raise ValueError(f"Invalid {split} source: {source[:30]}")
    all_sources = [source for rows in sources.values() for _, source in rows]
    for index, source in enumerate(all_sources):
        for earlier in all_sources[:index]:
            if source == earlier or SequenceMatcher(None, source, earlier, autojunk=False).ratio() >= 0.8:
                raise ValueError("Duplicate or near-duplicate source")
    rng = random.Random(seed)
    tasks = {"train": [], "eval": []}
    for split, rows in sources.items():
        for row, source in rows:
            source_id = hashlib.sha256(source.encode()).hexdigest()[:16]
            kinds = ["exact", "maximum", "range"]
            rng.shuffle(kinds)
            for (task, (verb, counts)), kind in zip(TASKS.items(), kinds, strict=True):
                low, high, target = constraint(kind, rng.choice(counts))
                instruction = f"次の文章をもとに、{target}で{verb}。"
                prompt = TEACHER_PROMPT.format(
                    instruction=instruction, rule=COUNT_RULE, fact_rule=FACT_RULE, source=source
                )
                tasks[split].append(
                    {
                        "id": f"{source_id}-{task}",
                        "source_id": source_id,
                        "genre": row["genre"],
                        "topic": row["topic"],
                        "style": row["style"],
                        "task": task,
                        "constraint": kind,
                        "min_chars": low,
                        "max_chars": high,
                        "target": target,
                        "instruction": instruction,
                        "source": source,
                        "messages": [{"role": "user", "content": prompt}],
                    }
                )
    return tasks


def check_length(task, raw):
    answer = normalize(raw)
    actual = len(answer)
    low, high = task["min_chars"], task["max_chars"]
    has_line_break = LINE_BREAK.search(raw) is not None
    if not has_line_break and low <= actual <= high:
        return answer, None
    correction = "改行を除いて一行にしてください。" if has_line_break else ""
    adjusted = len(normalize(LINE_BREAK.sub("", answer))) if has_line_break else actual
    if adjusted < low:
        correction += f"あと{low - adjusted}字増やしてください。"
    elif adjusted > high:
        correction += f"あと{adjusted - high}字減らしてください。"
    return answer, REVISION_PROMPT.format(
        actual=actual,
        target=task["target"],
        correction=correction,
        fact_rule=FACT_RULE,
        rule=COUNT_RULE,
        previous=answer,
    )


def passes_quality(score):
    """Accept only untwisted facts; coverage and fluency may be merely good."""
    return (
        score["faithfulness"] == REQUIRED_FAITHFULNESS
        and score["coverage"] >= MINIMUM_SUPPORTING_SCORE
        and score["fluency"] >= MINIMUM_SUPPORTING_SCORE
    )


def assess_attempts(tasks, attempts, max_revisions):
    by_id = {task["id"]: task for task in tasks}
    accepted = {}
    retry = {}
    counts = {}
    for row in attempts:
        task_id = row["id"]
        task = by_id[task_id]
        if task_id in accepted:
            raise ValueError(f"Attempt after acceptance: {task_id}")
        counts[task_id] = counts.get(task_id, 0) + 1
        if counts[task_id] > max_revisions + 1:
            raise ValueError(f"Too many revisions: {task_id}")
        answer, revision = check_length(task, row["output"])
        if revision is None:
            accepted[task_id] = {
                "id": task_id,
                "output": answer,
                "chars": len(answer),
                "prompt": JUDGE_PROMPT.format(instruction=task["instruction"], source=task["source"], answer=answer),
            }
            retry.pop(task_id, None)
        elif counts[task_id] <= max_revisions:
            retry[task_id] = {"id": task_id, "prompt": revision}
        else:
            retry.pop(task_id, None)
    return list(accepted.values()), list(retry.values())


def validated_scores(judgments):
    scores = {}
    for row in judgments:
        if any(type(row[key]) is not int or not 1 <= row[key] <= 5 for key in QUALITY_FIELDS):
            raise ValueError(f"Invalid scores: {row['id']}")
        if row["id"] in scores or not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError(f"Invalid judgment: {row['id']}")
        scores[row["id"]] = row
    return scores


def export_train(tasks, attempts, judgments, max_revisions):
    accepted, _ = assess_attempts(tasks, attempts, max_revisions)
    scores = validated_scores(judgments)
    if scores.keys() != {row["id"] for row in accepted}:
        raise ValueError("Judgments must cover exactly the length-valid answers")
    by_id = {task["id"]: task for task in tasks}
    rows = []
    for row in accepted:
        if passes_quality(scores[row["id"]]):
            messages = by_id[row["id"]]["messages"]
            rows.append({"messages": [*messages, {"role": "assistant", "content": row["output"]}]})
    if not rows:
        raise ValueError("No answers passed the quality cutoff")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tasks = sub.add_parser("tasks")
    for name in ("train_sources", "eval_sources", "train_tasks", "eval_tasks"):
        tasks.add_argument(name, type=Path)
    tasks.add_argument("--seed", type=int, default=42)

    for command in ("review", "export"):
        action = sub.add_parser(command)
        action.add_argument("tasks", type=Path)
        action.add_argument("attempts", type=Path)
        action.add_argument("--max-revisions", type=int, choices=(3, 4), default=4)
        if command == "review":
            action.add_argument("judge_requests", type=Path)
            action.add_argument("revision_requests", type=Path)
        else:
            action.add_argument("judgments", type=Path)
            action.add_argument("output", type=Path)

    args = parser.parse_args()
    if args.command == "tasks":
        rows = build_tasks(read_rows(args.train_sources), read_rows(args.eval_sources), args.seed)
        write_rows(args.train_tasks, rows["train"])
        write_rows(args.eval_tasks, rows["eval"])
    elif args.command == "review":
        accepted, retry = assess_attempts(read_rows(args.tasks), read_rows(args.attempts), args.max_revisions)
        write_rows(args.judge_requests, accepted)
        write_rows(args.revision_requests, retry)
    else:
        rows = export_train(
            read_rows(args.tasks),
            read_rows(args.attempts),
            read_rows(args.judgments),
            args.max_revisions,
        )
        write_rows(args.output, rows)


if __name__ == "__main__":
    main()
