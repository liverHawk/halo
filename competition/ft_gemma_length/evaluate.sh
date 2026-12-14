#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    printf 'Usage: bash %s ADAPTER_OR_base OUTPUT_DIR [SEED]\n' "$0" >&2
    exit 2
fi
adapter=$1
output=$2
seed=${3:-42}
dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$output"
if [ "$adapter" = base ]; then
    set --
else
    set -- --adapter "$adapter"
fi
python "$dir/evaluate.py" --eval "$dir/data/eval.jsonl" \
    --output "$output/predictions.jsonl" --seed "$seed" "$@"
python "$dir/score.py" --eval "$dir/data/eval.jsonl" \
    --predictions "$output/predictions.jsonl" --judgments "$output/judgments.jsonl" \
    --summary "$output/summary.json"
cat "$output/summary.json"
