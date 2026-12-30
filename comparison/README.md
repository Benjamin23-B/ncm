# TinyStories generation comparison

Run from the [NCM project](https://github.com/Benjamin23-B/ncm/tree/1c4de46abe8849f7a47aa6077da738d65dcb5539) from the repository root. Use the repository's CPU setup and transformers 4.56.2. The first command fetches the published NCM weights. The script downloads the AR model or accepts a local checkpoint via --ar.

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
