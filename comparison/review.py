"""Create a masked preference sheet for the drafts where the editors disagree."""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(drafts, results):
    rng = random.Random(284)
    sheet = ["# TinyStories edit review", "",
             "Choose A, B, or a tie for each story. Consider grammar, meaning and emphasis. "
             "Ignore unfinished endings caused by the length limit. Record choices before opening the key.", ""]
    key = {}
    for draft, result in zip(drafts, results, strict=True):
        assert draft["id"] == result["id"]
        versions = {draft["text"]: ["original"]}
        for method, edit in result["edits"].items():
            value = edit["output"] if edit["output"] is not None else draft["text"]
            versions.setdefault(value, []).append(method)
        if len(versions) == 1:
            continue
        order = list(versions)
        rng.shuffle(order)
        label = draft["id"]
        sheet.extend([f"## Story {label}", ""])
        key[label] = {}
        for i, version in enumerate(order):
            letter = chr(65 + i)
            key[label][letter] = versions[version]
            sheet.extend([f"**{letter}**", "", version.strip(), ""])
    return "\n".join(sheet), key


if __name__ == "__main__":
    rows = json.loads((HERE / "drafts.json").read_text())
    results = json.loads((HERE / "edit_results.json").read_text())["drafts"]["results"]
    sheet, key = build(rows, results)
    (HERE / "review.md").write_text(sheet)
    (HERE / "review_key.json").write_text(json.dumps(key, indent=2))
