# N-grams vs. Transformers on TinyStories

How well can count-based n-gram models explain what a small transformer has learned,
and (later) which neurons implement that n-gram behaviour?

**Phase 1 (this scaffold):** train a small transformer and KN-smoothed n-gram models
(n = 1..5) on TinyStories using the **same tokenizer**, then compare their next-token
distributions on the same positions.
**Phase 2 (todo):** mech interp with TransformerLens. The transformer is trained as a
`HookedTransformer`, so `model.run_with_cache(...)` works on any checkpoint with no conversion.

## Setup

```bash
uv sync                 # Python 3.11 venv + deps (TransformerLens pinned <4: v4 removed HookedTransformer)
uv run pytest           # n-gram implementation vs. a brute-force reference
```

## Pipeline

```bash
# 1. Data: download TinyStories, fit a 4096-token BPE, write data/{train,val}.bin
uv run python -m ngramtf.data                       # full (~2.1M stories, a while)
uv run python -m ngramtf.data --max_stories 20000   # dev subset (~4.5M tokens)

# 2. N-grams: count 1..5-grams, report val perplexity per order
uv run python -m ngramtf.train_ngram --max_order 5

# 3. Transformer: train a HookedTransformer (checkpoints/<name>/{best,final,step_*}.pt)
uv run python -m ngramtf.train_transformer --name l2_d256
uv run python -m ngramtf.train_transformer --name l1_attn --n_layers 1 --attn_only

# 4. Compare: CE, KL(transformer || n-gram), top-1 agreement per order
uv run python -m ngramtf.compare --ckpt checkpoints/l2_d256/best.pt
```

All scripts take `--help`.

## Layout

```
src/ngramtf/
  common.py             paths, tokenizer/data loading, device + seed helpers
  data.py               download → BPE tokenizer → flat uint16 token files
  ngram.py              NGramCounts (vectorised counting) + KneserNeyLM (interpolated KN)
  train_ngram.py        count n-grams, evaluate val perplexity
  model.py              ModelConfig → HookedTransformer, checkpoint save/load, sampling
  train_transformer.py  training loop (AdamW, warmup + cosine, periodic eval/samples)
  compare.py            per-position transformer vs. n-gram comparison → results/
tests/test_ngram.py
data/ checkpoints/ results/     generated (gitignored)
```

## Design decisions

- **Shared small tokenizer (BPE, V=4096).** Distributions must share a vocabulary to be
  compared. A small vocab also keeps n-gram tables dense and makes full-distribution
  metrics like KL cheap (4096-dim rather than 50k).
- **Token stream format.** Every story is preceded by `<|endoftext|>`, which serves as both
  BOS and EOS. Both models see the same stream, and both may use context that crosses
  a story boundary.
- **N-gram storage.** Each k-gram is an int64 key (`t1·V^(k-1)+…+tk`) in a sorted array, so
  all continuations of a context form one contiguous slice. Counting is `np.unique` over
  chunks, and lookup is `searchsorted`. Counts for every order are saved once
  (`data/ngram_counts.npz`), and a KN model of any order ≤ max_order is built from that file.
- **Smoothing.** Interpolated Kneser-Ney with a per-order discount `D = n1/(n1+2·n2)`.
  `KneserNeyLM.next_token_dist` returns full, normalised [B, V] distributions.
  `NGramCounts.continuations(ctx)` gives the raw, unsmoothed counts.
- **Model size.** The default is 2 layers, d_model 256 (~3.75M params). The TinyStories
  paper reports coherent text from ~1–30M-param models. Smaller and attention-only
  models (`--attn_only`) are easier to interpret, so it's worth training a few sizes.

## Smoke-test numbers (20k-story subset, 300 training steps; not real results)

| model | val CE (nats) |
|---|---|
| unigram / bigram / trigram / 5-gram KN | 6.03 / 3.70 / 3.14 / 3.00 |
| transformer, 300 steps | 3.90 |

Even this undertrained transformer agreed with the **bigram** argmax 59% of the time,
more than with any other order.

## Next steps / ideas

- Train on the full data and for longer. Save intermediate checkpoints (`--save_every`)
  to track how n-gram agreement changes during training.
- Bucket positions by whether the n-gram context was seen often, rarely, or never.
  Where does the transformer deviate from the n-gram?
- For each position, find the best-matching order: argmin_n KL(tf‖n-gram).
- Phase 2: attribute n-gram-like predictions to specific heads and neurons, e.g. with direct
  logit attribution or by ablating MLP neurons and measuring the change in KL to the
  n-gram distribution.
