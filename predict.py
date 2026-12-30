"""Use published weights on your own input, or run a locally trained model on token IDs."""
import argparse
from pathlib import Path
import torch
from omegaconf import OmegaConf

from train import ROOT, VQVAE, NextConceptTransformer, dataset
from utils.generation import Generator
from utils.inference import add_speed_args

PUZZLE = '921607085760030201503902700052300000000400600836700000210084936608100400040090007'


def valid(puzzle, result):
    rows = result.split('|')
    if len(rows) != 9 or not all(len(r)==9 for r in rows):
        return False
    cols = list(zip(*rows))
    boxes = [''.join(row[i:i+3] for row in rows[j:j+3])
             for i in range(0,9,3) for j in range(0,9,3)]
    return (all(set(g)==set('123456789') for g in rows+cols+boxes)
            and all(a in ('0',b) for a,b in zip(puzzle,''.join(rows))))


def local(args):
    cfg = OmegaConf.load(args.run/'config.yaml')
    prefix = dataset(args.ids, cfg)[0][:1]
    codec = VQVAE(**cfg.codec).eval()
    def load(module, name):
        module.load_state_dict(torch.load(args.run/name, weights_only=True,map_location='cpu')['model'])
    load(codec,'tokenizer.pt')
    model = NextConceptTransformer(codec,cfg.model).eval()
    load(model,'generator.pt')
    _, z = model.generate(None,prefix,top_k=1,return_latent=True,return_trajectory=args.trajectory)
    for latent in z.unbind(1) if args.trajectory else [z]:
        print(codec.decoder(latent).argmax(-1)[0].tolist())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', nargs='?',default='sudoku-easy',choices=sorted(f.stem for f in (ROOT/'config/eval').glob('*.yaml')))
    p.add_argument('--input')
    p.add_argument('--run',type=Path)
    p.add_argument('--ids',type=Path)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--trajectory',action='store_true')
    p.add_argument('--seed',type=int,default=42)
    edits = p.add_mutually_exclusive_group()
    edits.add_argument('--conservative', action='store_true',
                       help='Collapse selected duplicate words without loading an AR model')
    edits.add_argument('--refine', nargs='?', const='roneneldan/TinyStories-33M',
                   help='Score duplicate-word edits with an optional AR checkpoint')
    add_speed_args(p)
    args=p.parse_args()
    if (args.refine or args.conservative) and (args.task != 'tinystories' or args.run):
        p.error('Refinement requires the released tinystories model')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.run:
        if not args.ids:
            p.error('--run requires --ids')
        return local(args)
    task=args.task
    if task in ('xsum','wmt14') and not args.input:
        p.error('Provide source text with --input')
    if args.input and task not in ('xsum','wmt14') and not task.startswith('sudoku'):
        p.error('This dataset uses unconditional generation')
    cfg=OmegaConf.load(ROOT/f'config/eval/{task}.yaml')
    folder=ROOT/'checkpoints'/task.replace('-','/')
    for name in cfg.checkpoints.values():
        path=(folder/name).resolve()
        if not path.exists():
            if not args.fetch:
                p.error(f'Missing {path}. Add --fetch to download the published model.')
            from huggingface_hub import hf_hub_download
            hf_hub_download('hazyresearch/ncm-checkpoints',path.relative_to(ROOT/'checkpoints').as_posix(),
                            local_dir=ROOT/'checkpoints')
    runtime=Generator(cfg,folder,args,trajectory=args.trajectory)
    tok=runtime.tokenizer.pre_tokenizer
    n=cfg.model.prefix_len
    initial=None
    if task.startswith('sudoku'):
        puzzle=''.join((args.input or PUZZLE).split()).replace('.','0').replace('_','0')
        if len(puzzle)!=81 or not set(puzzle)<=set('0123456789'):
            p.error('Use 81 digits, with 0 for a blank')
        prefix=[11]+tok.encode('|'.join(puzzle[i:i+9] for i in range(0,81,9)))+[11]
        print('Puzzle', puzzle)
    elif n>1:
        ids=tok.encode(args.input)
        if len(ids)>n:
            print(f'Source truncated to {n} tokens')
        prefix=ids[:n]+[runtime.pad]*max(0,n-len(ids))
    else:
        prefix=[runtime.eos]
        if runtime.initial_probabilities is not None:
            initial=torch.multinomial(runtime.initial_probabilities,runtime.model.levels[0],replacement=True)[None]
    output=runtime.generate_tokens(torch.tensor([prefix],device=runtime.device),initial)
    if args.trajectory:
        output,latents=output
        for level,length,ids in runtime.decode_trajectory(latents,output):
            print(f'{level:2d}  {length:4d} codes  {runtime.decode(ids[0])}')
    result=runtime.decode(output[0].tolist())
    print('Prediction',result)
    if args.refine:
        from refinement import Refiner
        print('Refined', Refiner(args.refine)(result))
    elif args.conservative:
        from refinement import conservative_edit
        print('Refined', conservative_edit(result))
    if task.startswith('sudoku'):
        print('Valid solution',valid(puzzle,result))


if __name__=='__main__':
    main()
