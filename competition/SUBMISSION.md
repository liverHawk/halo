# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @liverHawk
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

The raw-text bake of the offline dataset preparation spent its time tokenizing one document per call, filtering
rejected rows in a second pass and rebuilding the tokenizer in each worker. The text map now runs in batches and encodes
each batch with one `encode_batch_fast` call. It leaves rejected documents out itself, and chat and VLM bakes run their
filter in Arrow. Where the tokens past `max_length` are discarded and the tokenizer is a one-word BPE such as Gemma's,
only the head of a long document is encoded. The workers are forked with the callable already built, and the pickle no longer carries a second copy of the
vocabulary and merge tables.

## Result

2898.0 rows/s at the base commit and 6020.1 rows/s with the change, over the whole pinned FineWeb-Edu
sample of the reference row, 3 repeats per side. The row runs on 16 pinned CPUs and uses no GPU; the machine it ran
on has an H100. The kit's checks on inputs, batch digests, cold launches and the whole launch passed on every repeat.

- whole sample: 2898.0 to 6020.1 rows/s (gain 2.0774)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

One H100 node; the command itself uses 16 CPUs and no GPU. From a fresh clone with empty caches it took 1.9 minutes with the change.

## What it builds on

Nothing.

## Limits

Only the Gemma 4 data-processing row was measured. Encoding only the head applies without packing or with `bfd`, and
only to a tokenizer of Gemma's structure. Chat and VLM bakes get the Arrow filter and none of the other changes.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @liverHawk, 2026-12-02
