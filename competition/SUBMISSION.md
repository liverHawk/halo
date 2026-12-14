# Submission

- Track `ft-gemma`
- Model `google/gemma-4-26B-A4B-it`
- Team lead @liverHawk
- Public fork branch `ft-gemma-japanese-length-submission`

[Writeup](https://halo-ft-gemma.lovable.app) · [X announcement](https://x.com/ka7mi_server/status/2132375238474342829)

## Method

Gemma generated Japanese editing answers, and a character counter guided revisions. We kept final answers that met their length target and passed independent checks of faithfulness, coverage and fluency. We trained a LoRA adapter on 37 answers in Halo. A second run applied DPO to 20 preference pairs sampled from the self-distilled model.

## Result

On one Modal B200, the base passed both checks in 54 of 216 judgments. The self-distilled adapter passed in 108, from 25% to 50%. The follow-up DPO passed in 94. All three models received the same 72 tasks in three evaluations. Greedy decoding returned identical outputs across seeds, and GPT-4.1 mini judged the answers separately each time.

| Constraint | Base | Self-distilled LoRA | Follow-up DPO |
| --- | ---: | ---: | ---: |
| Exact | 7/72 | 6/72 | 9/72 |
| Range | 24/72 | 48/72 | 37/72 |
| Maximum | 23/72 | 54/72 | 48/72 |

## Reproduction

Inside the public Halo 1.3.0 Blackwell image, run:

```bash
bash competition/ft_gemma_length/train.sh sft /tmp/halo-gemma-length-sft
```

The B200 cold-cache run took 3 min 14 s including the Modal app lifetime. To evaluate the submitted PEFT adapter, set `OPENROUTER_API_KEY` and run `bash competition/ft_gemma_length/evaluate.sh ADAPTER_OR_base /tmp/halo-gemma-length-eval 42`. The raw predictions, judgments and scoring keys are under `competition/ft_gemma_length/results`.

[LoRA adapter](https://huggingface.co/liverHawk/gemma-4-26b-a4b-ja-length-lora) · [Training and evaluation data](https://huggingface.co/datasets/liverHawk/gemma-4-ja-length-editing)

## Sources and limits

The experiment uses pretrained Gemma from Google and synthetic Japanese passages. The frozen set has 24 passages of 304 to 348 characters. Exact-length success fell with the selected adapter. The SFT replay produced a different adapter hash.

## Acknowledgment

- Rules read and accepted by @liverHawk, 2026-12-02.
