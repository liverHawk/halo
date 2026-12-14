import pytest
from build_dataset import assess_attempts, build_tasks, check_length, constraint, export_train
from generate import eval_requests, teach


def test_length_matches_nfc_strip_and_rejects_line_breaks():
    task = {"min_chars": 3, "max_chars": 3, "target": "3字ちょうど"}
    assert check_length(task, " か\u3099。A ") == ("が。A", None)
    assert "改行を除いて" in check_length(task, "が\nA")[1]
    assert "1字増やして" in check_length(task, "が\nA")[1]
    assert "改行を除いて" in check_length(task, "\nが。A\n")[1]
    assert "1字増やして" in check_length(task, "が。")[1]
    assert "1字減らして" in check_length(task, "が。AB")[1]
    assert constraint("maximum", 101)[:2] == (81, 101)


def test_teacher_revision_is_exact_and_training_export_keeps_two_messages():
    task = {
        "id": "a",
        "min_chars": 3,
        "max_chars": 3,
        "target": "3字ちょうど",
        "source": "庭に花が咲く。",
        "instruction": "見出し",
        "messages": [{"role": "user", "content": "課題"}],
    }
    answers = iter(["庭", "庭の花"])

    def complete(messages, limit):
        if len(messages) > 1:
            assert "2字増やして" in messages[-1]["content"]
        return next(answers), "teacher"

    attempts = teach(task, complete, 4)
    judgment = {"id": "a", "faithfulness": 5, "coverage": 4, "fluency": 5, "reason": "要点が残る"}
    assert export_train([task], attempts, [judgment], 4) == [
        {"messages": [{"role": "user", "content": "課題"}, {"role": "assistant", "content": "庭の花"}]},
    ]
    with pytest.raises(ValueError, match="No answers passed"):
        export_train([task], attempts, [{**judgment, "coverage": 3}], 4)
    with pytest.raises(ValueError, match="No answers passed"):
        export_train([task], attempts, [{**judgment, "faithfulness": 4}], 4)
    assert assess_attempts([task], [attempts[0]] * 5, 4) == ([], [])
    assert not list(eval_requests([task], attempts[:1]))[0]["length_pass"]


def test_source_overlap_is_rejected_before_assigning_tasks():
    source = {"genre": "記事", "topic": "試験", "style": "常体", "source": "あ" * 300}
    with pytest.raises(ValueError, match="Duplicate"):
        build_tasks([source], [{**source, "source": "あ" * 299 + "い"}], 42)
