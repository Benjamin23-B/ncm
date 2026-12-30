import pytest

from comparison.evaluate_edits import collapse, evaluate, summarize
from refinement import conservative_edit


@pytest.mark.parametrize("text,expected", [
    ("I had had a very very bad day.", "I had had a very very bad day."),
    ("The the cat was was blue.", "The cat was blue."),
    ("we ran ran to to school", "we ran ran to school"),
    ("The the-like shape.", "The the-like shape."),
    ("A\na", "A\na"),
    ("", ""),
])
def test_conservative_edit(text, expected):
    assert conservative_edit(text) == expected


def test_control_scoring():
    rows = [dict(id=0, text="I had had lunch.", expected="I had had lunch."),
            dict(id=1, text="the the dog", expected="the dog")]
    results = evaluate(rows, {"simple": collapse, "guarded": conservative_edit})
    stats = summarize(rows, results)
    assert stats["simple"]["incorrect"] == 1
    assert stats["guarded"]["incorrect"] == 0
    assert stats["guarded"]["changed"] == stats["guarded"]["pairs_left"] == 1
    assert results[0]["edits"]["guarded"]["output"] is None


def test_saved_draft_scores_and_review():
    import json
    from comparison.evaluate_edits import HERE
    from comparison.review import build
    drafts = json.loads((HERE / "drafts.json").read_text())
    report = json.loads((HERE / "edit_results.json").read_text())["drafts"]
    assert len({r["text"] for r in drafts}) == 64
    assert summarize(drafts, report["results"]) == report["summary"]
    sheet, key = build(drafts, report["results"])
    assert len(key) == 12
    assert all(set(row) == {"A", "B"} for row in key.values())
    assert sheet == (HERE / "review.md").read_text()
    assert key == json.loads((HERE / "review_key.json").read_text())
