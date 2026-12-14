"""Rebuild summary and rewrite examples with source-grounded required points."""

import argparse
import hashlib
from pathlib import Path

from build_dataset import assess_attempts, passes_quality, read_rows, validated_scores, write_rows

POINT_COUNTS = {"summary": 2, "rewrite": 3}
POINT_JUDGE = """あなたは日本語の要約と書き直しを評価する審査員です。
課題: {instruction}
元の文章:
{source}

今回必ず残す要点:
{points}

採点対象の回答:
<answer>{answer}</answer>

回答を課題と元の文章に照らし、faithfulness（原文に忠実か）、coverage（重要な要点が残るか）、
fluency（自然な日本語か）をそれぞれ1〜5で採点してください。字数は別途検証済みです。
faithfulness は、ない事実の追加だけでなく、数字・固有名詞・因果の広げ・狭め・読み替えがあれば4以下です。
上記の各必須要点について、同じ事実が回答に含まれる場合だけ present を true にしてください。
要点の一部が欠ける場合や、原文が要点を裏づけない場合は false です。言い換えは含まれます。
各要点の判定理由を短く記してください。回答に出ていない事実を補って採点しないでください。
次の形式のJSONだけを返してください。checks の件数と順序を必須要点に合わせてください。
{{"faithfulness": 5, "coverage": 5, "fluency": 5, "reason": "短い理由",
"checks": [{{"present": true, "reason": "回答に残っている内容、または欠けている内容"}}]}}
"""


def indexed_by_id(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate task IDs")
    return indexed


def validate_requirements(tasks, requirements):
    checklist = indexed_by_id(requirements)
    if checklist.keys() != {task["id"] for task in tasks}:
        raise ValueError("Required points must cover every summary and rewrite task exactly once")
    for task in tasks:
        points = checklist[task["id"]]["required"]
        if not isinstance(points, list) or len(points) != POINT_COUNTS[task["task"]]:
            raise ValueError(f"Unexpected number of required points: {task['id']}")
        facts = set()
        for point in points:
            fact, evidence = point["point"], point["evidence"]
            if (
                not isinstance(fact, str)
                or not fact.strip()
                or fact in facts
                or not isinstance(evidence, str)
                or not evidence.strip()
                or evidence not in task["source"]
            ):
                raise ValueError(f"Duplicate or unsupported required point: {task['id']}")
            facts.add(fact)
    return checklist


def prepare_review(tasks, requirements, attempts, max_revisions):
    targets = [task for task in tasks if task["task"] in POINT_COUNTS]
    checklist = validate_requirements(targets, requirements)
    by_id = indexed_by_id(targets)
    if {row["id"] for row in attempts} != checklist.keys():
        raise ValueError("At least one teacher attempt is required for every summary and rewrite")
    accepted, _ = assess_attempts(targets, attempts, max_revisions)
    for row in accepted:
        required = checklist[row["id"]]["required"]
        points = "\n".join(f"{index}. {point['point']}" for index, point in enumerate(required, 1))
        task = by_id[row["id"]]
        row["point_count"] = len(required)
        row["prompt"] = POINT_JUDGE.format(
            instruction=task["instruction"],
            source=task["source"],
            points=points,
            answer=row["output"],
        )
        row["request_digest"] = hashlib.sha256(row["prompt"].encode()).hexdigest()
    return accepted


def validate_judgment(request, score):
    validated_scores([score])
    if score.get("request_digest") != request["request_digest"]:
        raise ValueError(f"Judgment does not match the current request: {request['id']}")
    checks = score["checks"]
    if not isinstance(checks, list) or len(checks) != request["point_count"]:
        raise ValueError(f"Incomplete required-point checks: {request['id']}")
    for check in checks:
        if type(check["present"]) is not bool or not isinstance(check["reason"], str) or not check["reason"].strip():
            raise ValueError(f"Malformed required-point check: {request['id']}")


def export_rebuilt(tasks, pilot_rows, requests, judgments):
    old_by_instruction = {row["messages"][0]["content"]: row for row in pilot_rows}
    known_instructions = {task["messages"][0]["content"] for task in tasks}
    if len(old_by_instruction) != len(pilot_rows) or not old_by_instruction.keys() <= known_instructions:
        raise ValueError("Pilot rows must use unique instructions from the supplied tasks")
    reviewed = indexed_by_id(requests)
    scores = indexed_by_id(judgments)
    if scores.keys() != reviewed.keys():
        raise ValueError("Every length-valid candidate needs exactly one judgment")
    rows = []
    audit = []
    for task in tasks:
        task_id = task["id"]
        prompt = task["messages"][0]["content"]
        if task["task"] == "headline":
            if prompt in old_by_instruction:
                rows.append(old_by_instruction[prompt])
            continue
        entry = {"id": task_id, "task": task["task"], "constraint": task["constraint"], "target": task["target"]}
        request = reviewed.get(task_id)
        if request is None:
            audit.append({**entry, "length_pass": False, "accepted": False})
            continue
        score = scores[task_id]
        validate_judgment(request, score)
        all_required = all(check["present"] for check in score["checks"])
        quality_pass = passes_quality(score)
        accepted = all_required and quality_pass
        audit.append(
            {
                **entry,
                "length_pass": True,
                "chars": request["chars"],
                "quality_pass": quality_pass,
                "all_required": all_required,
                "accepted": accepted,
                "output": request["output"],
                "judgment": score,
            }
        )
        if accepted:
            rows.append({"messages": [*task["messages"], {"role": "assistant", "content": request["output"]}]})
    if not any(entry["accepted"] for entry in audit):
        raise ValueError("No rebuilt examples passed both the required-point and quality checks")
    return rows, audit


def add_review_inputs(command):
    for name in ("tasks", "required_points", "attempts"):
        command.add_argument(name, type=Path)
    command.add_argument("--max-revisions", type=int, choices=(3, 4), default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    prepare = sub.add_parser("prepare")
    add_review_inputs(prepare)
    prepare.add_argument("output", type=Path)
    export = sub.add_parser("export")
    add_review_inputs(export)
    for name in ("pilot_train", "judgments", "output", "audit"):
        export.add_argument(name, type=Path)
    args = parser.parse_args()
    tasks = read_rows(args.tasks)
    requests = prepare_review(tasks, read_rows(args.required_points), read_rows(args.attempts), args.max_revisions)
    if args.stage == "prepare":
        write_rows(args.output, requests)
    else:
        rows, audit = export_rebuilt(tasks, read_rows(args.pilot_train), requests, read_rows(args.judgments))
        write_rows(args.output, rows)
        write_rows(args.audit, audit)


if __name__ == "__main__":
    main()
