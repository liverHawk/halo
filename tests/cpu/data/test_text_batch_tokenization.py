"""The batched raw-text map emits the ids a per-text tokenizer call gives, whatever state the tokenizer was left in."""

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.model_loading.tokenizer_backend import encode_text_batch

_TEXTS = ["a b c d e", "e <eos> a", "unknown words a", "b"]


def _tokenizer(cls=PreTrainedTokenizerFast):
    vocab = {token: i for i, token in enumerate(["<unk>", "<eos>", "a", "b", "c", "d", "e"])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return cls(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>")


def _per_text(tokenizer, texts):
    return [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]


@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_matches_per_text_calls_after_truncating_and_padding_calls(split_special_tokens):
    tokenizer = _tokenizer()
    tokenizer.split_special_tokens = split_special_tokens
    expected = _per_text(tokenizer, _TEXTS)
    tokenizer(_TEXTS, truncation=True, padding="max_length", max_length=2)
    assert encode_text_batch(tokenizer, _TEXTS) == expected
    assert encode_text_batch(tokenizer, []) == []


def test_a_tokenizer_with_its_own_call_is_not_bypassed():
    class Shifted(PreTrainedTokenizerFast):
        def __call__(self, text, **kwargs):
            return {"input_ids": [len(text)]}

    assert encode_text_batch(_tokenizer(Shifted), ["abc", "a"]) == [[3], [1]]


@pytest.mark.parametrize("truncate", [False, True])
def test_batch_processor_rows(truncate):
    tokenizer = _tokenizer()
    process = build_text_batch_processor(tokenizer, max_length=3, truncate=truncate)
    result = process({"text": ["", "a b c d e", None, "b"]})
    long_ids = [2, 3, 1] if truncate else [2, 3, 4, 5, 6, 1]
    assert result["input_ids"] == [[0], long_ids, [0], [3, 1]]
    assert result["attention_mask"] == [[0], [1] * len(long_ids), [0], [1, 1]]


def test_batch_processor_missing_field_rejects_every_row():
    process = build_text_batch_processor(_tokenizer(), max_length=3)
    assert process({"other": ["a", "b"]})["attention_mask"] == [[0], [0]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
