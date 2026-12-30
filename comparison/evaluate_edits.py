"""Compare the original refiner with two rule-based postprocessors on identical drafts."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from refinement import DEFAULT_AR, REPEAT, Refiner, conservative_edit

HERE = Path(__file__).resolve().parent


def collapse(text):
    return REPEAT.sub(lambda m: m.group(1), text)


def evaluate(rows, methods):
    results = []
    for row in rows:
        text = row["text"]
        edits = {}
        for name, fn in methods.items():
            start = time.perf_counter_ns()
            result = fn(text)
            ms = (time.perf_counter_ns() - start) / 1e6
            edits[name] = dict(ms=ms, output=result if result != text else None)
        results.append(dict(id=row["id"], edits=edits))
    return results


def summarize(rows, results):
    assert len(rows) == len(results) and rows
    summary = {}
    for method in results[0]["edits"]:
        times = []
        changed = repeats = misses = 0
        for row, found in zip(rows, results):
            assert row["id"] == found["id"]
            edit = found["edits"][method]
            times.append(edit["ms"])
            changed += edit["output"] is not None
            text = edit["output"] if edit["output"] is not None else row["text"]
            repeats += len(list(REPEAT.finditer(text)))
            misses += "expected" in row and text != row["expected"]
        stats = dict(changed=changed, pairs_left=repeats, mean_ms=statistics.mean(times))
        if "expected" in rows[0]:
            stats["incorrect"] = misses
        summary[method] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ar", default=DEFAULT_AR)
    parser.add_argument("--out", type=Path, default=Path("edit_results.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    ar = Refiner(args.ar)
    ar("Once once there was a bear.")
    methods = dict(simple=collapse, conservative=conservative_edit, gpt_neo=ar)
    controls = json.loads((HERE / "controls.json").read_text())
    groups = {"drafts": json.loads((HERE / "drafts.json").read_text())}
    for kind in ["preserve", "repair"]:
        groups[kind] = [dict(id=i, text=x, expected=y) for i, (x, y) in enumerate(controls)
                        if (x == y) == (kind == "preserve")]
    report = {}
    for group, rows in groups.items():
        results = evaluate(rows, methods)
        summary = summarize(rows, results)
        print(group, summary, flush=True)
        report[group] = dict(summary=summary, results=results)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
