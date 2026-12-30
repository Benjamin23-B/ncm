import pytest
import torch

from train import config, TASKS, token_loss, concept_loss, corrupt, VQVAE, NextConceptTransformer
from predict import valid, PUZZLE


@pytest.mark.parametrize('task', TASKS)
def test_pipeline(task):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    c = config(task)
    v, m = c.codec, c.model
    levels = list(v.vector_quantizer_config.levels.manual_levels)
    assert len(levels) == dict(owt=32, xsum=8, wmt14=11).get(task, 12)
    assert levels[-1] == v.context_length
    assert m.n_embd == (512 if task=='sudoku' else 768)
    assert list(m.vocab_size) == list(v.vqvae_vocab_size)
    # Keep the task-specific branches but reduce channel sizes for CI.
    if task=='owt':
        levels = [1,4,9,16,25,36,49,64]
        v.context_length=64
        m.context_length=65
        v.vector_quantizer_config.levels.manual_levels=levels
    v.embed_dim=16
    v.n_layers=2
    v.in_vocab_size=32
    v.vqvae_vocab_size=[16]*len(levels)
    m.vocab_size=[16]*len(levels)
    m.n_layer=1
    m.n_embd=32
    m.n_head=2
    x=torch.randint(0,32,(1,v.context_length))
    p=torch.ones(1,m.prefix_len,dtype=torch.long)
    codec=VQVAE(**v)
    loss=token_loss(codec,x,task=='lm1b')
    loss.backward()
    assert torch.isfinite(loss) and codec.encoder.wte.weight.grad is not None
    codec.zero_grad(set_to_none=True)
    codec.eval().requires_grad_(False)
    model=NextConceptTransformer(codec,m)
    loss=concept_loss(codec,model,p,x,alpha=1.)
    loss.backward()
    assert torch.isfinite(loss) and model.l0_queries.grad is not None
    assert all(param.grad is None for param in codec.parameters())
    with torch.inference_mode():
        codes,z=model.eval().generate(None,p,top_k=1,return_latent=True)
        assert codes.shape==(1,sum(levels))
        assert codec.decoder(z).shape==(1,v.context_length,32)


def test_clean_labels():
    x=torch.zeros((2,10),dtype=torch.long)
    y=corrupt(x,[4,6],[10,10],1.)
    assert not x.any() and not y[:,4:].any()
    assert torch.equal(x,corrupt(x,[4,6],[10,10],0.))


def test_sudoku():
    solution='921647385|764835291|583912764|452369178|179458623|836721549|217584936|698173452|345296817'
    assert valid(PUZZLE,solution)
    assert not valid('1'+PUZZLE[1:],solution)
    assert not valid(PUZZLE,solution.replace('9','8'))


@pytest.mark.parametrize('task', TASKS)
def test_full_dimensions(task):
    c = config(task)
    expected = {
        'owt': (50304, 1024, 4096, 1, 12, 12),
        'lm1b': (30528, 128, 8192, 1, 12, 12),
        'tinystories': (8192, 128, 4096, 1, 12, 12),
        'xsum': (50304, 48, 4096, 512, 12, 12),
        'wmt14': (151680, 64, 4096, 96, 12, 12),
        'sudoku': (12, 89, 16, 91, 8, 8)
    }
    v,m = c.codec,c.model
    assert (v.in_vocab_size, v.context_length, v.vqvae_vocab_size[0],
            m.prefix_len, m.n_layer, m.n_head) == expected[task]
    with torch.device('meta'):
        codec=VQVAE(**v)
        model=NextConceptTransformer(codec,m)
        assert model.L == sum(v.vector_quantizer_config.levels.manual_levels)
