"""Freeze the self-distilled reference or export a combined LoRA adapter."""

import argparse
import shutil
from pathlib import Path

from evaluate import MODEL, REVISION, load_base
from huggingface_hub import snapshot_download
from peft import PeftModel


def merged_reference(snapshot, sft, output):
    model = PeftModel.from_pretrained(load_base(snapshot), sft)
    model.merge_and_unload(safe_merge=True).save_pretrained(output, max_shard_size="5GB")
    for artifact in Path(snapshot).iterdir():
        if artifact.is_file() and not (output / artifact.name).exists() and not artifact.name.endswith(".safetensors"):
            shutil.copyfile(artifact, output / artifact.name)


def combined_adapter(snapshot, sft, dpo, output):
    model = PeftModel.from_pretrained(load_base(snapshot), sft, adapter_name="sft")
    model.load_adapter(dpo, adapter_name="dpo")
    model.add_weighted_adapter(["sft", "dpo"], [1.0, 1.0], "combined", combination_type="cat")
    saved = model.peft_config["combined"]
    saved.base_model_name_or_path = MODEL
    saved.revision = REVISION
    model.save_pretrained(output, selected_adapters=["combined"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--dpo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = snapshot_download(MODEL, revision=REVISION)
    if args.dpo:
        combined_adapter(snapshot, args.sft, args.dpo, args.output)
    else:
        merged_reference(snapshot, args.sft, args.output)


if __name__ == "__main__":
    main()
