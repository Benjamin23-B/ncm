"""Replay saved drafts to isolate AR refinement from generation time."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from refinement import DEFAULT_AR, Refiner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ar', default=DEFAULT_AR)
    args = parser.parse_args()
    torch.set_num_threads(2)
    refine = Refiner(args.ar)
    refine("Once once there was a bear.")  # Exclude cold model loading.
    runs = json.loads((HERE / 'samples.json').read_text())['runs']
    for row in runs:
        if row['model'] != 'NCM':
            continue
        start = time.perf_counter()
        result = [refine(s) for s in row['segments']]
        ms = (time.perf_counter() - start) * 1000
        print(json.dumps(dict(seed=row['seed'], ms=ms, changed=result != row['segments'],
                              segments=result), ensure_ascii=False))


if __name__ == '__main__':
    main()
