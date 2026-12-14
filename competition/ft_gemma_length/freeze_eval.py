"""Freeze a separate Japanese editing evaluation with the original task builder."""

import argparse
import hashlib
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from build_dataset import TASKS, build_tasks, normalize, read_rows, write_rows

REPOSITORY_DATA = "competition/ft_gemma_length/data"
SEED = 2026121401
SOURCE_COUNT = 24
SOURCE_MODEL = "Codex (GPT-6)"


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def source_index(rows):
    indexed = {}
    for row in rows:
        source = normalize(row["source"])
        indexed[source_hash(source)[:16]] = source
    return indexed


def char_ngrams(source, size=5):
    return {source[start : start + size] for start in range(len(source) - size + 1)}


def compare_sources(frozen, reference):
    reference_ngrams = {key: char_ngrams(source) for key, source in reference.items()}
    max_sequence = (0.0, "", "")
    max_ngram = (0.0, "", "")
    for frozen_id, source in frozen.items():
        grams = char_ngrams(source)
        for ref_id, ref in reference.items():
            sequence = SequenceMatcher(None, source, ref, autojunk=False).ratio()
            max_sequence = max(max_sequence, (sequence, frozen_id, ref_id))
            shared = grams & reference_ngrams[ref_id]
            union = grams | reference_ngrams[ref_id]
            max_ngram = max(max_ngram, (len(shared) / len(union), frozen_id, ref_id))
    return {
        "reference_sources": len(reference),
        "comparisons": len(frozen) * len(reference),
        "exact_matches": sorted(frozen.keys() & reference.keys()),
        "max_sequence_matcher_ratio": max_sequence[0],
        "max_sequence_matcher_source_ids": max_sequence[1:],
        "max_character_5gram_jaccard": max_ngram[0],
        "max_character_5gram_source_ids": max_ngram[1:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("source_specs", type=Path)
    parser.add_argument("source_texts", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    legacy = args.repository / REPOSITORY_DATA
    train_sources_path = legacy / "train_sources.jsonl"
    dev_sources_path = legacy / "dev_sources.jsonl"
    train_tasks_path = legacy / "train_tasks.jsonl"
    dev_tasks_path = legacy / "dev.jsonl"
    train_data_path = legacy / "sft_train.jsonl"
    train_sources = read_rows(train_sources_path)
    dev_sources = read_rows(dev_sources_path)
    specs = read_rows(args.source_specs)
    source_texts = args.source_texts.read_text(encoding="utf-8").splitlines()
    if len(source_texts) != SOURCE_COUNT or len(specs) != SOURCE_COUNT:
        raise ValueError(f"Expected {SOURCE_COUNT} frozen sources and source specifications")
    frozen_sources = [
        {**spec, "length": len(normalize(source)), "source": source, "model": SOURCE_MODEL}
        for spec, source in zip(specs, source_texts, strict=True)
    ]

    train = source_index(train_sources)
    dev = source_index(dev_sources)
    frozen = source_index(frozen_sources)
    train_tasks = read_rows(train_tasks_path)
    dev_tasks = read_rows(dev_tasks_path)
    train_data = read_rows(train_data_path)
    if source_index(train_tasks) != train or source_index(dev_tasks) != dev or len(dev_tasks) != 27:
        raise ValueError("Legacy sources do not match the saved training and development tasks")
    train_prompts = {row["messages"][0]["content"] for row in train_tasks}
    if any(row["messages"][0]["content"] not in train_prompts for row in train_data):
        raise ValueError("A training example has a prompt outside the training source corpus")
    if len(frozen) != SOURCE_COUNT:
        raise ValueError("Frozen evaluation contains duplicate sources")
    if {row["topic"] for row in frozen_sources} & {row["topic"] for row in train_sources + dev_sources}:
        raise ValueError("A frozen topic label matches an earlier topic")

    tasks = build_tasks(train_sources + dev_sources, frozen_sources, SEED)["eval"]
    if len(tasks) != SOURCE_COUNT * len(TASKS) or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Frozen evaluation has missing or duplicate tasks")
    reports = {split: compare_sources(frozen, reference) for split, reference in (("train", train), ("dev", dev))}
    for report in reports.values():
        if report["exact_matches"] or report["max_sequence_matcher_ratio"] >= 0.8:
            raise ValueError(f"Frozen sources intersect the earlier corpus: {report}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    task_path = args.output_dir / "eval.jsonl"
    write_rows(task_path, tasks)
    source_path = args.output_dir / "eval_sources.jsonl"
    write_rows(source_path, frozen_sources)
    artifacts = {
        "eval.jsonl": task_path,
        "eval_sources.jsonl": source_path,
        "source_texts.txt": args.source_texts,
        "source_specs.jsonl": args.source_specs,
        "freeze_eval.py": Path(__file__),
        "repository/build_dataset.py": legacy.parent / "build_dataset.py",
        "repository/generate.py": legacy.parent / "generate.py",
        "repository/sft_train.jsonl": train_data_path,
        "repository/train_sources.jsonl": train_sources_path,
        "repository/train_tasks.jsonl": train_tasks_path,
        "repository/development_sources.jsonl": dev_sources_path,
        "repository/development_tasks.jsonl": dev_tasks_path,
    }
    report = {
        "seed": SEED,
        "sources": len(frozen),
        "tasks": len(tasks),
        "train_examples_verified": len(train_data),
        "development_tasks_verified": len(dev_tasks),
        "task_family_counts": dict(Counter(task["task"] for task in tasks)),
        "constraint_counts": dict(Counter(task["constraint"] for task in tasks)),
        "source_lengths": [min(map(len, frozen.values())), max(map(len, frozen.values()))],
        "source_sha256_by_id": {key: source_hash(source) for key, source in frozen.items()},
        "source_provenance": {
            "topics": "Original fictional scenario specifications authored by a Codex agent.",
            "text": "Original fictional Japanese passages authored directly by Codex from the saved specifications.",
            "author": SOURCE_MODEL,
            "api_attempt": "The repository generate.py sources stage returned HTTP 429. Its output did not contribute to the corpus.",
            "task_generation": "The fixed seed controls length targets and task assignments in the repository build_dataset.py.",
            "source_review": "The author did not inspect model predictions or select examples using model results.",
        },
        "overlap_audit": reports,
        "sha256": {name: fingerprint(path) for name, path in artifacts.items()},
    }
    with (args.output_dir / "freeze_report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
