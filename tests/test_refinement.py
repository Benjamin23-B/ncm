from refinement import Refiner, candidates


def test_candidates_preserve_original_and_punctuation():
    assert candidates("Then then he ran ran.") == [
        "Then then he ran ran.", "Then then he ran.", "Then he ran ran.", "Then he ran."]
    assert len(candidates("a a b b c c d d")) == 8


def test_no_scoring_without_candidates():
    refine = Refiner()
    for text in ["No, no!", "He ran.\nHe ran.", "the the-like word", "It it's", ""]:
        assert refine(text) == text
    assert refine.model is None


def test_model_can_veto_or_accept_deletion(monkeypatch):
    refine = Refiner()
    monkeypatch.setattr(refine, "scores", lambda choices: [1., .99])
    assert refine("I had had fun") == "I had had fun"
    monkeypatch.setattr(refine, "scores", lambda choices: [1., .5])
    assert refine("I ran ran home") == "I ran home"
