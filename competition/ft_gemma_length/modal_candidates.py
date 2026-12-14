"""Sample training prompts from the saved Gemma adapter on one Modal B200."""

# ruff: noqa: PLC0415, T201
# The host imports Modal; the GPU image supplies the model libraries.

import json
from pathlib import Path

import modal
from build_dataset import check_length, read_rows

HERE = Path(__file__).resolve().parent
REMOTE = Path("/opt/halo-failure-pairs")
CACHE = Path("/mnt/halo")
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ADAPTER = str(CACHE / "checkpoints/gemma4-ja-self-distill-20261213-0657/checkpoint-37")
app = modal.App("halo-gemma-failure-pairs")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({"HF_HOME": str(CACHE / "hf"), "PYTHONPATH": str(REMOTE)})
    .add_local_file(HERE / "build_dataset.py", str(REMOTE / "build_dataset.py"))
)


@app.function(image=image, gpu="B200", volumes={str(CACHE): volume}, timeout=1500, cpu=8, memory=65536)
def sample_candidates(tasks, samples, revisions, batch_size):
    import subprocess

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv"], check=True)
    subprocess.run(["df", "-h", str(CACHE)], check=True)
    subprocess.run(["free", "-h"], check=True)
    torch.manual_seed(7213)
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    if not (Path(ADAPTER) / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(ADAPTER)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
    base = AutoModelForImageTextToText.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base, ADAPTER).eval()
    model.get_base_model().set_experts_implementation("grouped_mm")
    eos = model.generation_config.eos_token_id
    stop_tokens = {eos} if isinstance(eos, int) else set(eos or [])
    print(f"Loaded model {MODEL}@{REVISION}; adapter {ADAPTER}", flush=True)

    for sample in range(samples):
        pending = [(task, task["messages"]) for task in tasks]
        for revision in range(revisions + 1):
            if not pending:
                break
            retry = []
            for offset in range(0, len(pending), batch_size):
                group = pending[offset : offset + batch_size]
                prompts = [
                    tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
                    )
                    for _, messages in group
                ]
                inputs = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
                sampling = {} if sample == 0 else {"temperature": 0.75, "top_p": 0.9, "top_k": 32}
                with torch.inference_mode():
                    predictions = model.generate(**inputs, max_new_tokens=230, do_sample=sample != 0, **sampling)
                token_rows = predictions[:, inputs["input_ids"].shape[1] :]
                outputs = tokenizer.batch_decode(
                    token_rows, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                rows = []
                for (task, messages), output, tokens in zip(group, outputs, token_rows.tolist(), strict=True):
                    ended = not stop_tokens.isdisjoint(tokens)
                    answer, feedback = check_length(task, output)
                    rows.append(
                        {
                            "id": task["id"],
                            "sample": sample,
                            "revision": revision,
                            "generation_prompt": messages,
                            "output": output,
                            "chars": len(answer),
                            "length_pass": feedback is None,
                            "terminated": ended,
                        }
                    )
                    if feedback and ended and revision < revisions:
                        retry.append(
                            (
                                task,
                                [
                                    *messages,
                                    {"role": "assistant", "content": output},
                                    {"role": "user", "content": feedback},
                                ],
                            )
                        )
                print(
                    f"sample={sample} revision={revision} generated={offset + len(group)}/{len(pending)}", flush=True
                )
                yield rows
            pending = retry


@app.local_entrypoint()
def main(tasks: str, attempts: str, samples: int = 3, revisions: int = 1, batch_size: int = 18):
    task_rows = read_rows(Path(tasks))
    if len({task["id"] for task in task_rows}) != len(task_rows):
        raise ValueError("Training tasks must have unique IDs")
    with Path(attempts).open("x", encoding="utf-8") as stream:
        for batch in sample_candidates.remote_gen(task_rows, samples, revisions, batch_size):
            for row in batch:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
