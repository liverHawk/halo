"""The Arrow predicate of the bake's rejection filter keeps exactly the rows ``is_valid_example`` keeps."""

import sys

import pyarrow as pa
import pytest

from halo.data.pipeline.rejected_rows import is_valid_example, valid_token_rows

pytestmark = pytest.mark.cpu

_ROWS = [
    {"input_ids": [5, 6], "attention_mask": [1, 1]},
    {"input_ids": [0], "attention_mask": [0]},  # the typed rejection row
    {"input_ids": [], "attention_mask": []},
    {"input_ids": None, "attention_mask": None},  # the VLM rejection row
    {"input_ids": [5], "attention_mask": None},
    {"input_ids": [5], "attention_mask": []},
    {"input_ids": [5, 6], "attention_mask": [0, 1]},
    {"input_ids": [5, 6], "attention_mask": [None, 0]},
    {"input_ids": [0], "attention_mask": [1]},
]


def _table(rows, columns=("input_ids", "attention_mask")):
    return pa.table({name: pa.array([row[name] for row in rows], type=pa.list_(pa.int64())) for name in columns})


def test_matches_row_predicate_on_a_sliced_chunked_table():
    table = pa.concat_tables([_table(_ROWS).slice(1), _table(_ROWS), _table(_ROWS).slice(3, 4)])
    expected = [is_valid_example(row) for row in table.to_pylist()]
    assert True in expected and False in expected
    assert valid_token_rows(table).to_pylist() == expected


def test_without_attention_mask():
    table = _table(_ROWS, columns=("input_ids",))
    assert valid_token_rows(table).to_pylist() == [is_valid_example(row) for row in table.to_pylist()]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
