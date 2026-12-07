# N-grams vs. Transformers on TinyStories

How well can count-based n-gram models explain what a small transformer has learned,
and (later) which neurons implement that n-gram behaviour?

**Phase 1 (done):** train a small transformer and Kneser-Ney n-gram models (n = 1..4) on
TinyStories with the **same tokenizer**, then compare their next-token distributions on
the same positions. Results: [`results/l2_d256/REPORT.md`](results/l2_d256/REPORT.md).
**Phase 2 (todo):** mech interp with TransformerLens. The transformer is trained as a
`HookedTransformer`, so `model.run_with_cache(...)` works on any checkpoint with no conversion.

## Quick start (for groupmates)

The trained transformer checkpoints and the tokenizer are committed. The token files and
n-gram counts are too large for git (~1 GB each), but they're deterministic given the
committed tokenizer, so regenerating them gives identical results.

```bash
uv sync                                               # Python 3.11 venv + deps
uv run python -m ngramtf.data                         # ~2.1M stories -> data/{train,val}.bin (reuses committed tokenizer)
uv run python -m ngramtf.train_ngram --max_order 4    # ~10 min, ~4 GB RAM -> data/ngram_counts.npz
```

Load the transformer (no data needed):

```python
from ngramtf.model import load_checkpoint
model, cfg, _ = load_checkpoint("checkpoints/l2_d256/final.pt")   # HookedTransformer + tokenizer
logits, cache = model.run_with_cache("Once upon a time, there was a little")
```

Load an n-gram model (needs `data/ngram_counts.npz`):

```python
from ngramtf.ngram import NGramCounts, KneserNeyLM
counts = NGramCounts.load("data/ngram_counts.npz")
lm3 = KneserNeyLM(counts, order=3)
lm3.next_token_dist(context_token_ids)   # [B, 4096]
```

## What's committed

| path | what |
|---|---|
| `data/tokenizer/`, `data/meta.json` | 4096-token byte-level BPE (fit on 200k train stories) + dataset stats |
| `checkpoints/l2_d256/final.pt` | final transformer (step 5000, val CE 2.04) |
| `checkpoints/l2_d256/step_*.pt` | intermediate checkpoints at steps 0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000 |
| `results/l2_d256/` | analysis report, plots, and `positions_final.npz` (per-position KL etc.) |
| `results/ngram_eval.json` | n-gram val perplexities |

## Models

**N-grams:** interpolated Kneser-Ney, orders 1–4, counted on all 486M training tokens.
We stopped at 4 because 5-grams would roughly triple the memory needed (>12 GB on a 16 GB machine).

**Transformer:** GPT-2-style, 2 layers, d_model 256, 8 heads, d_mlp 1024, context 256,
3.75M params. AdamW with lr 1e-3, warmup then cosine decay, batch 64×256 tokens.
Training was **stopped early at step 5000 of a planned 15000** (~82M tokens, ~50 min on an
M2). Val loss was still falling, but only ~0.03 nats per 500 steps. Resuming isn't
possible because optimizer state isn't saved; retrain with
`--max_steps 5000` for a properly annealed run.

| model | val CE (nats/token) | perplexity |
|---|---:|---:|
| 1-gram KN | 6.03 | 415.4 |
| 2-gram KN | 3.62 | 37.3 |
| 3-gram KN | 2.84 | 17.1 |
| 4-gram KN | 2.50 | 12.2 |
| transformer (step 5000) | **2.04** | **7.7** |

## Headline findings

See [`results/l2_d256/REPORT.md`](results/l2_d256/REPORT.md) for the plots and tables.

1. **The transformer moves through n-gram orders during training.** At step 50 its top
   prediction matches the unigram 96% of the time. KL to the bigram is lowest around step 500
   and KL to the trigram around step 2000, while KL to the 4-gram is still falling at step 5000.
2. **At the end, it's closest to the higher orders, but no single order explains it.**
   Per position, the 4-gram is the closest order 43% of the time, the 3-gram 37%, and the
   2-gram 19%. Even when each position gets its best-matching order, the mean KL is still
   ~1.0 nats (median 0.79).
3. **The more often a context appeared in training, the closer the match** (3-/4-grams).
   KL to the 4-gram drops from ~1.6 for rare contexts to ~0.9 for contexts seen 100k+ times.
4. **Most n-gram-like contexts:** near-deterministic ones (` couldn` → `'t`, `Once upon` → ` a`),
   and also uncertain ones where the transformer reproduces the whole distribution
   (` was so happy` → ` and`/` that`/` to` at ~0.25/0.2/0.18 in both models).
   **Least n-gram-like:** contexts that depend on longer context, like ` the`, `. The`, ` took the`.
   The transformer's averaged distribution matches the n-gram's, but each individual
   prediction is sharpened by earlier tokens, e.g. which objects are in the story.

## Pipeline

```bash
uv run python -m ngramtf.data                          # download + tokenize
uv run python -m ngramtf.train_ngram --max_order 4     # count n-grams, val perplexity
uv run python -m ngramtf.train_transformer --name l2_d256 --max_steps 5000
uv run python -m ngramtf.analyze --run l2_d256         # all plots/tables -> results/l2_d256/
uv run pytest                                          # n-gram code vs. brute-force reference
```

Other variants to try: `--n_layers 1 --attn_only` (easier to interpret). All scripts take `--help`.

## Layout

```
src/ngramtf/
  common.py             paths, tokenizer/data loading, device + seed helpers
  data.py               download → BPE tokenizer → flat uint16 token files
  ngram.py              NGramCounts (vectorised counting) + KneserNeyLM (interpolated KN, sampling)
  train_ngram.py        count n-grams, evaluate val perplexity
  model.py              ModelConfig → HookedTransformer, checkpoint save/load, sampling
  train_transformer.py  training loop (AdamW, warmup + cosine, log-spaced checkpoints)
  analyze.py            KL over training, distribution comparisons, generations, top contexts
  compare.py            lighter single-checkpoint comparison
tests/test_ngram.py
```

## Design decisions

- **Shared small tokenizer (BPE, V=4096).** Distributions must share a vocabulary to be
  compared. A small vocab also keeps n-gram tables dense and makes full-distribution KL cheap.
- **Token stream format.** Every story is preceded by `<|endoftext|>`, which serves as both
  BOS and EOS. Both models see the same stream, and both may use context that crosses
  a story boundary.
- **N-gram storage.** Each k-gram is an int64 key (`t1·V^(k-1)+…+tk`) in a sorted array, so
  all continuations of a context form one contiguous slice. Counting is `np.unique` over
  chunks, and lookup is `searchsorted`.
- **Smoothing.** Interpolated Kneser-Ney with a per-order discount `D = n1/(n1+2·n2)`.
  `KneserNeyLM.next_token_dist` returns full, normalised distributions.
  `NGramCounts.continuations(ctx)` gives the raw counts.
- **Data quirk.** TinyStories contains mojibake (garbled text from a broken character
  encoding), e.g. `â€™` for `’`. That's why tokens like `â` and `€` show up in the results.

## Next steps / ideas

- Phase 2: attribute n-gram-like predictions to specific heads and neurons, e.g. with direct
  logit attribution, or by ablating MLP neurons and measuring the change in KL to the
  n-gram distribution. The uncertain-but-matching contexts in `top_contexts.md` are good
  places to start.
- Check whether the direct path (`W_E → W_U`) alone implements the bigram table.
- Train an attention-only model and compare its n-gram agreement with the MLP model's.
