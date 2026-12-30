# Next-Concept Modeling

[Architecture diagram](architecture.pdf) · [Actual Sudoku run](examples/sudoku.txt) · [Original project documentation](UPSTREAM.md)

[CPU benchmark and 16 paired TinyStories samples](comparison/README.md)

This PyTorch project implements the two training stages in Kumbong et al., *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*. It builds on [HazyResearch/ncm](https://github.com/HazyResearch/ncm/tree/d1acbf2acbac25a790b6c178a9aad1a7e32580a4) under the included MIT license. The new work includes the training pipeline, training presets, cutoff loss and LM1B dual reconstruction path, custom-input inference, Sudoku validation, examples and tests.

## Run a pretrained model

From the cloned or extracted ncm directory, use Python 3.12 and a virtual environment. These commands target Linux CPU. For GPU use the appropriate PyTorch wheel for your hardware.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt pytest
python predict.py --fetch --trajectory
python -m pytest -q
```

The GitHub checkout downloads both [Sudoku easy weights](https://huggingface.co/hazyresearch/ncm-checkpoints/tree/main/sudoku/easy) on the first run with --fetch. The default example is the first puzzle in the [easy evaluation split](https://huggingface.co/datasets/hazyresearch/ncm-datasets/tree/main/sudoku/easy). For your own puzzle pass 81 digits in row order with zeros for blanks. The validator checks every clue, row, column and 3×3 box. It never repairs a prediction.

```bash
python predict.py sudoku-easy --input 530070000600195000098000060800060003400803001700020006060000280000419005000080079
python predict.py tinystories --fetch --trajectory
python predict.py lm1b-small --fetch
python predict.py owt --fetch
python predict.py xsum --fetch --input "The rail line reopened on Friday after a month of repairs. Trains will run every hour."
python predict.py wmt14 --fetch --input "Der Zug kommt heute um acht Uhr an."
```

Use --fetch on first use for other models or with the source-only archive. It downloads the selected checkpoint from Hugging Face. Text tokenizers may also require network access. Additional choices include sudoku-medium, sudoku-hard, lm1b-medium and lm1b-large. Use only trusted tokenizer and evaluation files because the upstream BPE and dataset readers use pickle.

## Train both stages

```bash
python train.py sudoku examples/pair.npz runs/demo --steps 2 --batch 1
python predict.py --run runs/demo --ids examples/pair.npz --trajectory
```

This checks the optimizer, checkpoint save and reload, and inference on one pair. Two updates cannot teach Sudoku. The trained run is independent of the bundled pretrained weights. Pick a new output directory each time. Use --codec runs/demo/tokenizer.pt to reuse stage one. Local inference reads the first prefix of an NPZ and prints integer predictions.

Use a NumPy NPZ with two integer matrices named prefix and target, with equal row counts and the widths below. Supply already tokenized data. For example, use `numpy.savez("train.npz", prefix=prefix_ids, target=target_ids)`. Use the matching pre-tokenizer in config/eval. For unconditional generation use the tokenizer EOS as the one-token prefix. Right-pad or truncate sources and targets to their configured lengths. For Sudoku use digits 1–9, blank 0 and separator 10 between rows. Wrap the puzzle in token 11 on both ends. Only the solution goes in target.

| Preset | Task | Prefix | Target | Levels | Codes per book | Codec / generator parameters (M) |
|---|---|---:|---:|---:|---:|---:|
| tinystories | Story generation | 1 | 128 | 12 | 4096 | 36.43 / 88.90 |
| lm1b | Sentence generation | 1 | 128 | 12 | 8192 | 111.40 / 97.07 |
| owt | OpenWebText generation | 1 | 1024 | 32 | 4096 | 111.20 / 94.95 |
| xsum | Article summarization | 512 | 48 | 8 | 4096 | 58.62 / 87.72 |
| wmt14 | German to English | 96 | 64 | 11 | 4096 | 144.00 / 119.97 |
| sudoku | Puzzle solving | 91 | 89 | 12 | 16 | 14.90 / 25.46 |

## How the implementation follows the paper

1. **Tokenizer, Eq. 9.** models/vae.py embeds tokens and positions with zero encoder transformer blocks. models/quant.py quantizes the residual at increasing lengths, updates codebooks by EMA and adds the upsampled corrections. train.py computes reconstruction and quantization losses at the nested dropout cutoff. LM1B weights complete and truncated reconstructions 0.7 and 0.3.
2. **Generator, Eq. 10 and Algorithm 1.** Freeze the tokenizer. Independently replace conditioning codes within their codebooks while preserving clean labels. Resize the previous cumulative reconstruction to each next length. The generator uses level embeddings, RoPE, QK normalization, a shared prefix and block-diagonal target attention. All levels train in one pass. Use --alpha 0 for equal position weights or --alpha 1 for equal level weights. The default corruption probability decreases linearly from --peak 0.5 to zero, an implementation choice based on Appendix F.3.
3. **Inference, Algorithm 2.** models/next_concept.py predicts a complete level in parallel and updates the latent before predicting the next. The decoder can show every partial reconstruction. Released presets preserve the authors' sampling choices, including soft embeddings, first-level sampling and optional classifier-free guidance where supported.

## Configuration differences and limits

The six config/paper presets follow Tables 5 and 6 for widths, heads, depths, dropout, level counts and optimizer settings. The parameter counts above were measured from the model definitions. The separate config/eval presets preserve checkpoint compatibility. Do not interchange the two formats.

- The released XSum schedule has nine levels. To implement the table's eight, the training preset omits length 6 and uses 4, 10, 14, 20, 26, 32, 40, 48. This choice gives fewer parameters than the reported 60.63M / 88.02M.
- The OWT training preset uses 4096 codes, 12 blocks, width 768 and no extra post-resize convolution. The release uses 8192 codes, 16 blocks and width 1024. Training uses a learned first-level query for every task. This adds a prediction head relative to the released TinyStories and OWT unigram starts. WMT14 also uses a query instead of reading the first code from the prefix. Sudoku generator dropout is 0.1 for training and 0.2 in the released config.
- This is a single-device FP32 trainer with AdamW, warmup, cosine decay to 10% of peak, gradient clipping at 1 and seed 42. The defaults use the large paper update and batch budgets. Start with explicit small --batch and --steps values. Use --micro to accumulate gradients, with EMA updated per microbatch. Long OWT sequences require substantial memory even at batch one because attention masks are dense. NPZ data is loaded into RAM. Distributed training, benchmark-scale mixed precision runs and dataset acquisition are outside this trainer.
- CPU verification used PyTorch 2.8.0 and Python 3.12. All 54 tests passed, including full preset construction on PyTorch's metadata device and reduced-size forward, backward and generation tests for all six tasks. Full-size Sudoku ran two updates per stage, reloaded the saved models and generated IDs. Released Sudoku easy inference solved the included puzzle in 12 levels. Other pretrained models and the paper's aggregate accuracy, quality and speed measurements were not verified here.

## Why the AR refinement experiment has its own branch

The `main` branch preserves the original NCM benchmark. Five of the 16 TinyStories drafts contained adjacent repeated words. On `experiment/ar-refinement`, GPT-Neo can score edits to those drafts after NCM generates them. Keeping this change separate makes it easy to measure the extra latency and compare edits against the same unmodified outputs.

The prototype removed all nine repeats in those drafts, but the same examples motivated the rule. Before merging, test on unseen stories and compare against simple duplicate removal. Check whether GPT-Neo preserves intentional repetition well enough to justify its extra processing time.

Try optional [GPT-Neo duplicate-word refinement](comparison/README.md#experimental-ar-refinement) with `python predict.py tinystories --fetch --refine`.

[Follow-up on 64 new drafts](comparison/README.md#follow-up-on-64-new-drafts) compares GPT-Neo with two deletion rules. Both editing modes remain opt-in.
