"""Generate single-pass answers from the pinned Gemma base or a PEFT adapter."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def load_base(snapshot):
    return AutoModelForImageTextToText.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()


def predict(model, tokenizer, tasks, seed):
    set_seed(seed)
    with torch.inference_mode():
        for offset in range(0, len(tasks), 12):
            group = tasks[offset : offset + 12]
            prompts = [
                tokenizer.apply_chat_template(
                    task["messages"], add_generation_prompt=True, tokenize=False, enable_thinking=False
                )
                for task in group
            ]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            replies = model.generate(**inputs, do_sample=False, max_new_tokens=320)
            answers = tokenizer.batch_decode(
                replies[:, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            yield from ({"id": task["id"], "output": answer} for task, answer in zip(group, answers, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.eval.read_text(encoding="utf-8").splitlines() if line]
    snapshot = snapshot_download(MODEL, revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
    model = load_base(snapshot)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    with args.output.open("x", encoding="utf-8") as output:
        for row in predict(model, tokenizer, tasks, args.seed):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
