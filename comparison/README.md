# TinyStories generation comparison

Run the commands below from the repository root. Use the repository's CPU setup and transformers 4.56.2. The first command fetches the published NCM weights. The script downloads the AR model or accepts a local checkpoint via --ar.

```bash
python predict.py tinystories --fetch
python comparison/compare.py --out samples.json
```

## What the experiment measures

The [NCM checkpoint](https://huggingface.co/hazyresearch/ncm-checkpoints/tree/main/tinystories) samples its first level from a learned frequency distribution, then predicts the remaining levels with the transformer. Its VQ decoder converts the resulting latent into token IDs. The [GPT-Neo baseline](https://huggingface.co/roneneldan/TinyStories-33M) predicts one token per call using a KV cache. The baseline differs from the authors' matched TinyStories AR training run. Model widths, tokenizers, total parameters and training procedures differ. These times compare two implementations on one CPU.

The script alternates execution order. It runs two warmups per model, then uses seeds 42–57 for each model at batch size one, float32, two CPU threads and temperature 1 with unrestricted sampling. It starts each sample with the model's boundary token and no prompt. Each timed run generates 128 native tokens, even if the model starts a new story. Timing includes sampling and the NCM neural decoder but excludes model loading and conversion of IDs to strings. Each sample records segments split on end-of-text, raw IDs, elapsed milliseconds, a word count and the fraction of word trigrams repeated after their first occurrence. The word count uses English letter sequences and allows internal apostrophes. Words per second uses total words divided by total elapsed time.

## Published results

Kumbong et al., *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*, Tables 8 and 2. Standard NCM uses no guidance or candidate selection here.

| Task | Metric | AR | NCM | AR / NCM evaluations |
|---|---|---:|---:|---:|
| TinyStories | Generative perplexity, lower is better | 8.89 | 15.41 | 128 / 12 |
| OpenWebText | Generative perplexity, lower is better | 35.45 | 83.12 | 1024 / 32 |
| XSum | ROUGE-L, higher is better | 24.4 | 28.0 | 64 / 8 |
| WMT14 German to English | BLEU, higher is better | 25.2 | 22.6 | 64 / 11 |

The first two rows use sampled AR. GPT-2-large scored generated text, and the paper reports corresponding AR / NCM unigram entropy of 4.01 / 3.98 and 5.58 / 5.42. This supports comparison at broadly similar lexical diversity. Generative perplexity alone cannot establish factual accuracy or coherence. The paper reports no AR score for LM1B in Table 8. Its 21× LM1B and 31× XSum time comparisons are against diffusion baselines. With candidate selection, NCM matches the WMT14 AR score at 132 evaluations versus 64 for AR.

## Local results

On an AMD EPYC 9V45 cloud CPU, the median latency was 1.530 seconds for NCM and 2.444 seconds for AR. NCM finished first in all 16 pairs. Aggregate word throughput was 65.9 versus 41.0 words per second. NCM used 88.61M generator parameters and a 36.43M codec. The AR checkpoint named TinyStories-33M had 68.51M total parameters including embeddings.

Five of 16 NCM outputs and zero of 16 AR outputs had an immediately repeated word. This exploratory check counted samples matching the case-insensitive regular expression `\b(\w+)\s+\1\b` in the generated text. It can count intentional repetition. Repetition of longer phrases was similar, with repeated word trigrams averaging 1.17% and 0.99% respectively. No reference model was used for the local test. Open stories.html to inspect the 16 pairs.

## Experimental AR refinement

Run a new draft or replay all 16 stored drafts with the following commands.

```bash
python predict.py tinystories --fetch --refine
python comparison/replay.py > replay.jsonl
```

The first command prints the original and edited story. The second emits one JSON record per draft. Use --refine PATH or --ar PATH respectively for a local GPT-Neo TinyStories checkpoint. The default model downloads on first use.

For up to three adjacent repeated word pairs per segment, the refiner tries keeping or deleting the second word. GPT-Neo scores all candidates together in one causal forward pass. The best edit must reduce average negative log likelihood by more than 0.02 nats per token. This initial threshold is a heuristic. Drafts without matches skip the model.

[Replay results](refined.jsonl) show that all nine adjacent repeats across five drafts were removed. The other eleven drafts were unchanged. Mean additional CPU time over all 16 drafts was 304 ms after warmup, ranging from 383 ms to 2.05 seconds for drafts that required scoring. This measures postprocessing alone. The sample set motivated this rule, so it cannot establish generalization. The method can delete intentional emphasis or valid phrases like “had had” and cannot fix plot contradictions or general grammar. A useful next check is a blinded comparison on unseen drafts against simple deletion without GPT-Neo.

## Follow-up on 64 new drafts

**Keep editing optional.** GPT-Neo repaired every planted duplicate, but also removed intentional repetition in seven of twelve preservation examples. For example, it reduced “very very happy” to “very happy.” It correctly retained “had had lunch.” The conservative rule missed all 13 pairs in the generated drafts.

| Editor | Drafts edited / 64 | Pairs removed / 13 | Correct repairs / 12 | Intended repeats kept / 12 | Mean added time per draft |
|---|---:|---:|---:|---:|---:|
| Delete every detected pair's second word | 12 | 13 | 12 | 0 | 0.028 ms |
| Conservative word list | 0 | 0 | 9 | 12 | 0.023 ms |
| GPT-Neo | 9 | 10 | 12 | 5 | 99.6 ms |

We generated 64 distinct [drafts](drafts.json) with seeds 1000–1015 and four samples per seed. Each run generated 128 native tokens and we kept text up to the first story boundary. We applied each editor to the same text. The original detector found 13 non-overlapping adjacent English word pairs across 12 drafts. Removing a pair does not guarantee a better story. The [masked review sheet](review.md) includes every draft where the methods differ. Identical versions appear once. The [answer key](review_key.json) lists which methods produced each version. No human preference scores have been collected.

The [24 authored controls](controls.json) specify which repetitions to keep and which to repair. These are diagnostic examples, not a representative sample of natural error rates. The conservative list was developed with these examples available. The GPT-Neo threshold stayed at 0.02. [Results](edit_results.json) include per-example timings and edits. A null output means no change. Timing covers editing alone on two CPU threads after warmup, including drafts that skipped the model. Each method ran once per text, so small timing differences between rules are unreliable.

To repeat the experiment, run the following from the project root in a disposable checkout with TinyStories weights installed. The commands regenerate the tracked data and review files.

```bash
python -m comparison.drafts
python -m comparison.evaluate_edits --out comparison/edit_results.json
python -m comparison.review
```

To try the lightweight editor, run `python predict.py tinystories --fetch --conservative`. It applies a fixed word list without loading GPT-Neo. The normal prediction command leaves the draft untouched.
