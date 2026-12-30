"""Create an independent set of TinyStories drafts for edit evaluation."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from utils.generation import Generator


@torch.inference_mode()
def main():
    os.environ["NCM_DEVICE"] = "cpu"
    torch.set_num_threads(2)
    opts = SimpleNamespace(precision="fp32", compile=False, resize_matmul=True,
                           cuda_graphs=False, kv_cache=True)
    ncm = Generator(OmegaConf.load("config/eval/tinystories.yaml"),
                    "checkpoints/tinystories", opts)
    drafts = []
    prefix = torch.full((4, 1), ncm.eos)
    for seed in range(1000, 1016):
        torch.manual_seed(seed)
        first = torch.multinomial(ncm.initial_probabilities, 4, replacement=True).reshape(4, 1)
        for index, ids in enumerate(ncm.generate_tokens(prefix, first).tolist()):
            assert len(ids) == 128
            drafts.append(dict(id=f"{seed}-{index}", text=ncm.decode(ids, cut_at_eos=True)))
        print(seed, flush=True)
    Path(__file__).with_name("drafts.json").write_text(json.dumps(drafts, indent=2))


if __name__ == "__main__":
    main()
