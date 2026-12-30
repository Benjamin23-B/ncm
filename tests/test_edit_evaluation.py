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
