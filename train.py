"""Train the two stages on fixed-length integer sequences."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn import functional as F

from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE

ROOT = Path(__file__).resolve().parent
TASKS = sorted(p.stem for p in (ROOT/'config/paper').glob('*.yaml'))


def config(task):
    return OmegaConf.load(ROOT / f'config/paper/{task}.yaml')


def token_loss(codec, target, dual=False):
    z = codec._encode_pre_quant(target)
    latent, penalty, *_ = codec.vq(z, paper_loss=True, dual=dual)
    logits = codec.decoder(latent)
    def ce(x):
        return F.cross_entropy(x.transpose(1, 2), target)
    if dual:
        full, partial = logits.chunk(2)
        return .7 * ce(full) + .3 * ce(partial) + penalty
    return ce(logits) + penalty


def corrupt(labels, levels, sizes, peak):
    parts = []
    for i, (codes, size) in enumerate(zip(labels.split(list(levels), 1), sizes)):
        rate = peak * (1 - i / (len(levels) - 1))
        replace = torch.rand(codes.shape, device=codes.device) < rate
        parts.append(torch.where(replace, torch.randint_like(codes, size), codes))
    return torch.cat(parts, 1)


def concept_loss(codec, model, prefix, target, peak=.5, alpha=0.):
    with torch.no_grad():
        labels = codec.encode(target)
        noisy = corrupt(labels, model.levels, codec.vq.vqvae_vocab_sizes, peak)
        x = codec.vq.idx_to_ncm_input(noisy)
        context = codec.encoder.wte(prefix)
    query = model.build_l0_query_input(len(target))
    pad = prefix.eq(model.prefix_pad_id) if model.prefix_pad_id is not None else None
    logits = model(torch.cat([context, query, x], 1), prefix_pad_mask=pad)
    losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
    weights = losses.new_tensor([n**(-alpha) for n in model.levels for _ in range(n)])
    return (losses * weights).sum(1).mean() / weights.sum()


def dataset(path, cfg):
    with np.load(path, allow_pickle=False) as data:
        x, p = data['target'], data['prefix']
    for a, width in [(x, cfg.codec.context_length), (p, cfg.model.prefix_len)]:
        if a.shape != (len(x), width) or not len(x) or a.dtype.kind not in 'iu':
            raise ValueError(f'Expected nonempty integer array with shape (N, {width})')
        if a.min() < 0 or a.max() >= cfg.codec.in_vocab_size:
            raise ValueError('Token outside vocabulary')
    if (p == cfg.model.get('prefix_pad_token_id', -1)).all(1).any():
        raise ValueError('Empty prefix. Use a null token instead.')
    return torch.from_numpy(p.astype('int64')), torch.from_numpy(x.astype('int64'))


def fit(module, objective, settings, args, data, device):
    module.train()
    opt = torch.optim.AdamW((p for p in module.parameters() if p.requires_grad),
                            betas=(.9, settings.beta2), weight_decay=settings.weight_decay)
    total = args.steps or settings.steps
    warm = min(settings.warmup, max(1, total // 10))
    batch = args.batch or settings.batch
    micro = args.micro or batch
    for step in range(1, total + 1):
        ratio = (step - warm) / max(1, total - warm)
        scale = step / warm if step <= warm else .55 + .45 * math.cos(math.pi * ratio)
        opt.param_groups[0]['lr'] = settings.lr * scale
        opt.zero_grad(set_to_none=True)
        value = 0.
        for ids in torch.randint(len(data[0]), (batch,)).split(micro):
            loss = objective(*(a[ids].to(device) for a in data)) * (len(ids)/batch)
            loss.backward()
            value += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step in (1, total) or step % 100 == 0:
            print(f'{type(module).__name__} {step}/{total} loss={value:.5f}', flush=True)
    opt.zero_grad(set_to_none=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    for flag in ('batch','micro','steps'):
        parser.add_argument('--'+flag, type=int)
    parser.add_argument('--peak', type=float, default=.5)
    parser.add_argument('--alpha', type=float, default=0.)
    parser.add_argument('--codec', type=Path, help='Reuse a stage-one model and skip tokenizer training')
    args = parser.parse_args()
    if any(n is not None and n < 1 for n in (args.batch,args.micro,args.steps)) or not 0 <= args.peak <= 1:
        parser.error('Use positive counts and a peak between 0 and 1')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cfg = config(args.task)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = dataset(args.data, cfg)
    args.out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.out/'config.yaml')
    codec = VQVAE(**cfg.codec).to(device)
    if args.codec:
        codec.load_state_dict(torch.load(args.codec, map_location='cpu', weights_only=True)['model'])
    else:
        fit(codec, lambda p,x: token_loss(codec,x,args.task=='lm1b'), cfg.stage1,args,data,device)
    torch.save({'model':codec.state_dict()}, args.out/'tokenizer.pt')
    codec.eval().requires_grad_(False)
    model = NextConceptTransformer(codec,cfg.model).to(device)
    fit(model, lambda p,x: concept_loss(codec,model,p,x,args.peak,args.alpha), cfg.stage2,args,data,device)
    torch.save({'model':model.state_dict()}, args.out/'generator.pt')
    with torch.inference_mode():
        codes, z = model.eval().generate(None,data[0][:1].to(device),top_k=1,return_latent=True)
        print('Generated token IDs', codec.decoder(z).argmax(-1).tolist()[0])


if __name__ == '__main__':
    main()
