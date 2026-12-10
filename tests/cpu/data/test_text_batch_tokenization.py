"""The batched raw-text map emits the ids a per-text tokenizer call gives, whatever state the tokenizer was left in."""

import dill
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import TEXT_ID_FEATURES, TEXT_ROW_FEATURES, build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading.tokenizer_backend import encode_text_batch, find_cut_blockers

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
def test_batch_processor_leaves_rejected_documents_out(truncate):
    process = build_text_batch_processor(_tokenizer(), max_length=3, truncate=truncate)
    result = process({"text": ["", "a b c d e", None, "b"]})
    long_ids = [2, 3, 1] if truncate else [2, 3, 4, 5, 6, 1]
    assert result["input_ids"] == [long_ids, [3, 1]]
    assert result["attention_mask"] == [[1] * len(long_ids), [1, 1]]


def test_batch_processor_without_attention_mask_emits_input_ids_alone():
    process = build_text_batch_processor(_tokenizer(), max_length=3, truncate=False, attention_mask=False)
    assert process({"text": ["", "a b c d e", "b"]}) == {"input_ids": [[2, 3, 4, 5, 6, 1], [3, 1]]}


def test_batch_processor_drops_a_document_with_no_token():
    process = build_text_batch_processor(_tokenizer(), max_length=3, append_eos=False)
    assert process({"text": ["   ", "a"]})["input_ids"] == [[2]]


def test_batch_processor_missing_field_keeps_no_row():
    process = build_text_batch_processor(_tokenizer(), max_length=3)
    assert process({"other": ["a", "b"]}) == {"input_ids": [], "attention_mask": []}


@pytest.mark.parametrize(("pack_sequences", "features"), [(False, TEXT_ROW_FEATURES), (True, TEXT_ID_FEATURES)])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_baked_text_split_types_and_rows_when_whole_batches_are_dropped(num_proc, pack_sequences, features):
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=16, num_proc=num_proc, pack_sequences=pack_sequences
    )
    tokenized = tokenize_dataset(Dataset.from_dict({"text": [""] * 2000 + ["a b"] * 5}), _tokenizer(), config)
    assert tokenized.features == features
    assert tokenized["input_ids"][:] == [[2, 3, 1]] * 5


def _bpe_tokenizer():
    """A one-word BPE over ``▁``-spelled spaces whose only token spanning a space opens with ``>``."""
    chars = ["<unk>", "<eos>", "▁", "a", "b", ">"]
    merges = [("a", "b"), ("▁", "ab"), (">", "▁")]
    vocab = {token: i for i, token in enumerate(chars + ["".join(pair) for pair in merges])}
    backend = Tokenizer(models.BPE(vocab, merges, unk_token="<unk>"))
    backend.normalizer = normalizers.Replace(" ", "▁")
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")


def test_cut_blockers():
    assert find_cut_blockers(_bpe_tokenizer()) == frozenset({">"})
    assert find_cut_blockers(_tokenizer()) is None


def test_cut_blockers_read_every_character_before_a_space_in_every_entry():
    """Runs of spaces, a literal space, a newline and two blockers in one entry; a space opening an entry blocks
    nothing."""
    entries = ["c▁▁d▁", "e f", "▁▁", "\n▁", "▁g", "hi"]
    vocab = {token: i for i, token in enumerate(["<unk>", "<eos>", "▁", *entries])}
    backend = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    backend.normalizer = normalizers.Replace(" ", "▁")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    assert find_cut_blockers(tokenizer) == frozenset({"c", "d", "e", "\n"})


@pytest.mark.parametrize("filler", ["ab ", "> ", "a   ", "b", "ab> ab "])
def test_cutting_long_documents_keeps_the_ids_that_survive_max_length(filler):
    tokenizer, max_length = _bpe_tokenizer(), 8
    texts = [filler * 100, "ab ab", " " * 300 + "ab " * 100]
    process = build_text_batch_processor(tokenizer, max_length, truncate=False, overflow_discarded=True)
    full = build_text_batch_processor(tokenizer, max_length, truncate=False)
    cut_ids, full_ids = process({"text": texts})["input_ids"], full({"text": texts})["input_ids"]
    assert [ids[:max_length] for ids in cut_ids] == [ids[:max_length] for ids in full_ids]


def test_a_long_document_is_not_encoded_whole():
    process = build_text_batch_processor(_bpe_tokenizer(), 8, truncate=False, overflow_discarded=True)
    ids = process({"text": ["ab " * 1000]})["input_ids"][0]
    assert 8 <= len(ids) < 100


def test_the_pickled_processor_leaves_the_vocabulary_tables_behind():
    tokenizer = _tokenizer()
    tokenizer._vocab, tokenizer._merges = {"vocab-table-marker": 0}, ["merge-table-marker"]
    process = build_text_batch_processor(tokenizer, max_length=8)
    payload = dill.dumps(process)
    assert b"vocab-table-marker" not in payload and b"merge-table-marker" not in payload
    assert dill.loads(payload)({"text": ["a b"]})["input_ids"] == [[2, 3, 1]]
    assert tokenizer._vocab and tokenizer._merges


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
