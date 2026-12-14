#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    printf 'Usage: bash %s sft OUTPUT_DIR | dpo OUTPUT_DIR FROZEN_SFT_MODEL_DIR | pipeline OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
method=$1
output=$2
dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../.." && pwd)
cd "$root"
case "$method" in
    pipeline)
        bash "$dir/train.sh" sft "$output/sft"
        set -- "$output"/sft/checkpoint-*
        test "$#" -eq 1 && test -f "$1/adapter_model.safetensors"
        sft=$1
        python "$dir/export_adapter.py" --sft "$sft" --output "$output/sft-merged"
        bash "$dir/train.sh" dpo "$output/dpo" "$output/sft-merged"
        set -- "$output"/dpo/checkpoint-*
        test "$#" -eq 1 && test -f "$1/adapter_model.safetensors"
        python "$dir/export_adapter.py" --sft "$sft" --dpo "$1" --output "$output/export"
        ;;
    sft)
        python scripts/training/sft.py "$dir/sft.yaml" \
            --output_dir="$output"
        ;;
    dpo)
        if [ "$#" -ne 3 ]; then
            printf 'Pass the merged self-distillation checkpoint for DPO.\n' >&2
            exit 2
        fi
        python scripts/training/preference/dpo.py "$dir/dpo.yaml" \
            --model_name_or_path="$3" --output_dir="$output"
        ;;
    *)
        exit 2
        ;;
esac
