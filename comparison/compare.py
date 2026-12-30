"""Run with the ncm repository as the working directory, e.g. python comparison/compare.py."""
import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["NCM_DEVICE"] = "cpu"
sys.path.insert(0, str(Path.cwd()))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from omegaconf import OmegaConf
from utils.generation import Generator


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ar', default='roneneldan/TinyStories-33M')
    parser.add_argument('--out', type=Path, default=Path('samples.json'))
    parser.add_argument('--count', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    opts = SimpleNamespace(precision='fp32', compile=False, resize_matmul=True,
                           cuda_graphs=False, kv_cache=True)
    ncm = Generator(OmegaConf.load('config/eval/tinystories.yaml'),
                    'checkpoints/tinystories', opts)
    ar = AutoModelForCausalLM.from_pretrained(args.ar, weights_only=True).eval()
    tok = AutoTokenizer.from_pretrained(args.ar)
    prefix = torch.tensor([[ncm.eos]])
    start = torch.tensor([[tok.bos_token_id]])

    def generate_ncm():
        initial = torch.multinomial(ncm.initial_probabilities, 1, replacement=True).reshape(1,1)
        return ncm.generate_tokens(prefix, initial)[0].tolist()

    def generate_ar():
        ids, past, current = [], None, start
        for _ in range(128):
            result = ar(input_ids=current, past_key_values=past, use_cache=True)
            past = result.past_key_values
            current = torch.multinomial(result.logits[:, -1].softmax(-1), 1)
            ids.append(current.item())
        return ids

    runs = []
    models = [('NCM', generate_ncm, ncm.eos, lambda ids: ncm.decode(ids, cut_at_eos=False)),
              ('AR', generate_ar, tok.eos_token_id, lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False))]
    for seed in range(40,42+args.count):
        for name, generate, eos, decode in models[::1 if seed%2 else -1]:
            torch.manual_seed(seed)
            start_time = time.perf_counter()
            tokens = generate()
            elapsed = 1000 * (time.perf_counter()-start_time)
            assert len(tokens)==128
            if seed < 42:
                continue
            chunks = [[]]
            for t in tokens:
                if t==eos:
                    chunks.append([])
                else:
                    chunks[-1].append(t)
            text = [decode(chunk) for chunk in chunks]
            words = re.findall(r"[a-z]+(?:'[a-z]+)?", ' '.join(text).lower())
            trigrams = list(zip(words,words[1:],words[2:]))
            runs.append(dict(model=name,seed=seed,ms=elapsed,segments=text,words=len(words),
                             repeated_trigrams=1-len(set(trigrams))/max(1,len(trigrams)),ids=tokens))
            if seed==42:
                print(name, text,flush=True)

    count = lambda m: sum(p.numel() for p in m.parameters())
    stats = {}
    for name,*_ in models:
        rows = [r for r in runs if r['model']==name]
        stats[name] = dict(median_ms=statistics.median(r['ms'] for r in rows),
                           mean_words=statistics.mean(r['words'] for r in rows),
                           words_per_second=1000*sum(r['words'] for r in rows)/sum(r['ms'] for r in rows),
                           mean_repeated_trigrams=statistics.mean(r['repeated_trigrams'] for r in rows))
    report = dict(torch=torch.__version__,parameters=dict(generator=count(ncm.model),
                  codec=count(ncm.tokenizer.vqvae),ar=count(ar)),stats=stats,runs=runs)
    print(report['parameters'],stats)
    args.out.write_text(json.dumps(report, indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
