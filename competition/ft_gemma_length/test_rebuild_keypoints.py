import pytest
from rebuild_keypoints import export_rebuilt, prepare_review, validate_judgment


def task(task_id, kind):
    return {
        "id": task_id,
        "task": kind,
        "constraint": "exact",
        "min_chars": 8,
        "max_chars": 8,
        "target": "8字ちょうど",
        "instruction": "要約してください。",
        "source": "町で朝市を開いた。会場は駅前だった。",
        "messages": [{"role": "user", "content": f"元の課題 {task_id}"}],
    }


def required(task_id):
    return {
        "id": task_id,
        "required": [
            {"point": "朝市を開いた", "evidence": "朝市を開いた"},
            {"point": "場所は駅前", "evidence": "会場は駅前"},
        ],
    }


def score(request, city_present):
    return {
        "id": request["id"],
        "request_digest": request["request_digest"],
        "faithfulness": 5,
        "coverage": 5,
        "fluency": 5,
        "reason": "要点を照合",
        "checks": [
            {"present": True, "reason": "朝市"},
            {"present": city_present, "reason": "駅前" if city_present else "場所が抜けている"},
        ],
    }


def test_missing_point_rejects_a_high_quality_and_length_valid_answer():
    tasks = [task("good", "summary"), task("bad", "summary"), task("headline", "headline")]
    original_headline = {"messages": [*tasks[-1]["messages"], {"role": "assistant", "content": "駅前の朝市"}]}
    requests = prepare_review(
        tasks,
        [required("good"), required("bad")],
        [{"id": "good", "output": "駅前で朝市開催。"}, {"id": "bad", "output": "朝市が開かれた。"}],
        4,
    )
    rows, audit = export_rebuilt(
        tasks,
        [original_headline],
        requests,
        [score(requests[0], True), score(requests[1], False)],
    )
    assert [r["messages"][-1]["content"] for r in rows] == ["駅前で朝市開催。", "駅前の朝市"]
    assert audit[1]["quality_pass"] and not audit[1]["accepted"]


def test_bent_facts_reject_even_when_required_points_remain():
    tasks = [task("good", "summary"), task("bent", "summary"), task("headline", "headline")]
    original_headline = {"messages": [*tasks[-1]["messages"], {"role": "assistant", "content": "駅前の朝市"}]}
    requests = prepare_review(
        tasks,
        [required("good"), required("bent")],
        [{"id": "good", "output": "駅前で朝市開催。"}, {"id": "bent", "output": "駅前朝市が開催。"}],
        4,
    )
    bent = score(requests[1], True)
    bent["faithfulness"] = 4
    bent["reason"] = "数字を広げている"
    rows, audit = export_rebuilt(
        tasks,
        [original_headline],
        requests,
        [score(requests[0], True), bent],
    )
    assert [r["messages"][-1]["content"] for r in rows] == ["駅前で朝市開催。", "駅前の朝市"]
    assert audit[1]["all_required"] and not audit[1]["quality_pass"] and not audit[1]["accepted"]


def test_source_evidence_and_judgment_must_match_current_input():
    target = task("good", "summary")
    points = required("good")
    points["required"][0]["evidence"] = "夕市を開いた"
    with pytest.raises(ValueError, match="unsupported required point"):
        prepare_review([target], [points], [{"id": "good", "output": "駅前で朝市開催。"}], 4)
    request = {"id": "good", "point_count": 2, "request_digest": "new"}
    stale = {**request, "request_digest": "old"}
    with pytest.raises(ValueError, match="Judgment does not match"):
        validate_judgment(request, score(stale, True))
