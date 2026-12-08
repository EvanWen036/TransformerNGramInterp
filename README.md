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
  interp.py             phase 2 helpers: val windows, n-gram tables (disk-cached), mean/resample
                        ablation hooks (layer or single head), kl_to_ngram, bootstrap CIs
  exp1_direct_path.py   Experiment 1 (direct path vs. bigram)
  exp2_prev_token_heads.py  Experiment 2 (heads that build the n-gram context)
  exp3_ngram_neurons.py Experiment 3 (MLP neurons for specific n-grams)
  exp4_in_context_copying.py  Experiment 4 (in-context copying / induction)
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

## Phase 2: planned experiments

The model has 2 layers with 8 attention heads and 1024 MLP neurons each: 16 heads and
2048 neurons in total. Each experiment pairs a **correlational** study (what lines up
with n-gram behavior?) with a **causal** study (what changes when we intervene?). They
share one yardstick: **KL(transformer ‖ k-gram)** on the val positions from
`analyze.py`, before vs. after an intervention.

**Ablation convention:** use mean ablation (replace an activation with its mean over the
val set), not zero ablation. Zeroing pushes activations off-distribution and overstates
effects. Report every intervention next to a control: the same number of randomly chosen
heads or neurons.

### Experiment 1: Where does the bigram table live? (the direct path)

**Status: done.** `uv run python -m ngramtf.exp1_direct_path` (~30 s) →
[`results/l2_d256/exp1/REPORT.md`](results/l2_d256/exp1/REPORT.md). Short answer: **no**, the
direct path alone is far from the bigram (KL ≈ 5.9 nats, CE worse than uniform). The bigram lives in
the direct path **plus MLP 0**: with everything else ablated, KL to the bigram is 1.49, lower than
the full model's 1.71. Attention 0 and MLP 1 are what pull the model from bigram toward the 3-/4-gram.

- **Question:** does the path that skips both blocks (`W_E → W_U`, through the final
  LayerNorm) implement the bigram model on its own?
- **Correlational:**
  - Compute the direct-path logit table: embed each token, apply the final LN, then
    unembed. That gives a 4096 × 4096 matrix.
  - For each context token, compute the Spearman correlation between that row and
    the KN bigram log-probs. Also report KL(softmax(row) ‖ bigram).
  - Repeat on every checkpoint in `checkpoints/l2_d256/step_*.pt` to see when the direct
    path becomes bigram-like. Compare that with the step-500 bigram peak in `training_curve.png`.
- **Causal:**
  - Mean-ablate all attention and MLP outputs (`blocks.*.hook_attn_out`,
    `blocks.*.hook_mlp_out`), so only the direct path is left.
  - Does KL to the bigram fall close to 0, and KL to the 3- and 4-gram rise?
  - Then add back one component at a time (each attention layer, each MLP) to see which
    ones move the model off the bigram and toward higher orders.
- **Goal:** test whether bigram statistics sit almost entirely in the embedding and
  unembedding matrices, and get a baseline for what the blocks add.

### Experiment 2: Previous-token heads build the n-gram context

**Status: done.** `uv run python -m ngramtf.exp2_prev_token_heads` (~70 min on a laptop CPU, the
first run also caches the n-gram tables in `data/interp_cache/`; `--stages` reruns single stages) →
[`results/l2_d256/exp2/REPORT.md`](results/l2_d256/exp2/REPORT.md). Short answer: **yes, but the
heads are blurry, and they work through MLP 0.**

- **One main head, L0H6, plus three weaker ones (L0H0, L0H5, L0H3), all in layer 0.** Mean-ablating
  L0H6 alone: KL to 2-gram −0.19, 3-gram +0.35, 4-gram +0.53 (CIs exclude 0), the predicted
  "fall back to a lower order" pattern; the effect is ~9× larger where the 3-gram and 2-gram
  disagree. Top-k heads by attention beat all 25 random k-head groups for k = 1..4; resample
  ablation gives the same picture.
- **No sharp previous-token head.** L0H6 puts 37% of its attention on −1 (argmax there 69% of the
  time) but spreads the rest over 0/−2/−3; the others are similar but weaker. Attention sinks are
  negligible (≤5%).
- **Route: layer-0 attention at the current position, then MLP 0.** Patching on 256 mined minimal
  pairs: after layer 0, position t already holds 89% (t−1 swap) / 75% (t−2 swap) of the difference.
  L0H6 alone carries 49% of the t−1 information. Path patching: these heads' effect goes
  almost entirely **into MLP 0** (0.47 of 0.49 for L0H6), none directly to the logits or via
  layer-1 attention. Composition scores are at chance level; the t−2 information is spread over
  several heads.
- **Layer 1 is not part of it:** ablating any L1 head makes the model *more* n-gram-like.
- **Over training:** fixed-offset attention appears between steps 300 and 1000 (before the 3-gram
  KL minimum at ~2000), and L0H6's ablation effect on the 4-gram keeps growing up to step 5000.
  Early on (step 100–300), ablating all of layer-0 attention also hurts the bigram fit; after step 500
  it helps it.

- **Question:** a 3- or 4-gram needs the last 2–3 tokens at the current position. Which
  heads move them there, and does removing those heads turn the model into a bigram?
- **Correlational:**
  - For each of the 16 heads, use `blocks.{l}.attn.hook_pattern` to measure average
    attention to offsets −1, −2 and −3: a "previous-token score" for each offset.
  - Correlate each head's scores with how much its output lowers KL to the 3- and 4-gram,
    using direct logit attribution of that head toward the n-gram's top tokens.
- **Causal:**
  - Mean-ablate the top previous-token heads.
  - Prediction: KL to the 3- and 4-gram rises while KL to the bigram falls, i.e. the
    model loses its n-gram order.
  - Activation patching: run "… was so **happy**" and "… is so **happy**", swap one
    head's output between the runs, and check whether the next-token distribution moves
    toward the other context's n-gram distribution.
- **Goal:** identify the circuit that gives the transformer more than one token of
  context, and show it is necessary for its 3- and 4-gram behavior.

### Experiment 3: Neurons for specific n-grams

**Status: done.** `uv run python -m ngramtf.exp3_ngram_neurons` (~30 min on a laptop CPU plus a one-time
n-gram scoring step; resumes if interrupted) →
[`results/l2_d256/exp3/REPORT.md`](results/l2_d256/exp3/REPORT.md). Short answer: **there are clean,
interpretable n-gram neurons, but no single one does the job: each n-gram is carried by tens to hundreds
of neurons in both MLPs.**

- **Setup.** 16 contexts picked automatically where the extra token changes the KN prediction most
  (8 trigram, e.g. ` heard a` → ` loud`; 8 4-gram, e.g. ` moral of the` → ` story`). Each is compared with
  *hard negatives*: the same suffix after a different token (` a` not after ` heard`), so a neuron that only
  tracks the last token can't score. The model's context-specific "gap" is 3–11 nats for every context.
  Neurons are ranked by attribution patching, then tested by intervention against random neurons
  from the same layers.
- **Selective neurons exist.** Every context has neurons with AUROC ≈ 1.0 against hard negatives (18–272 of
  them with AUROC > 0.9), often with readable max-activating text and output weights that favour the
  n-gram's continuation: e.g. N1.470 fires on `heard [a]` and promotes ` knock`/` bark`/` noise`; N1.697 on
  `moral of [the]`; N1.715 on `Tom [and]`/`Ben [and]`.
- **…but the computation is distributed.** One neuron removes ≤ 9% of a context's gap (mean 4%); the top 10
  remove 20% and the top 30 42% on average. Random neurons: 0%. Sufficiency is weaker still: adding the top-10
  neurons' context shift at hard negatives induces 9% of the gap (22% for the top 30). Dose-response is smooth
  and monotonic in both directions.
- **Specific.** The same top-10 ablation changes the output 3.5–20× more at the context than at random text
  (usually ~10×). Steering random positions with it raises the context's continuation 1.5–20× (from a tiny base).
- **Both MLPs.** Of the top-30 attribution, MLP 0 holds 28–70% (more for the 4-gram contexts
  ` moral of the`, ` asked, "`), MLP 1 the rest.
- **Built on Experiment 2's heads.** With all layer-0 attention heads mean-ablated, the top neurons' context
  selectivity drops to ~0 (0–19% left) for every context; L0H6 alone accounts for a varying part of it
  (8–85%). So the circuit is: layer-0 heads move the earlier tokens to position t → MLP neurons read the
  combination.
- **Reuse is semantic.** Some neurons serve several related contexts: N0.315 for names at sentence edges
  (`Tom and`, ` Timmy.`, ` Lily. She`, ` on, Lily`); N0.239 / N1.976 / N1.978 for ` It was so` and ` it was very`.
- **Over training.** Context-specific behaviour switches on between steps 300 and 750 (gap 0.6 → 4.5 nats);
  the best neuron's selectivity jumps from AUROC 0.75 to 0.96 at step 500, the same window in which
  Experiment 2's context heads form.

- **Question:** are there MLP neurons that fire for particular 3- or 4-gram contexts and
  push up the n-gram's predicted continuation?
- **Correlational (discovery):**
  - Record all 2048 neuron activations (`blocks.{l}.mlp.hook_post`) on val.
  - For each neuron and each frequent context in `top_contexts.md` (start with the
    "uncertain but matching" ones, e.g. ` was so happy`, ` She loved to`, ` there was a`),
    compute AUROC: does the neuron separate positions where that context appears from
    positions where it doesn't?
  - Keep neurons with high AUROC whose output weights (`W_out @ W_U`) also favor
    that context's top n-gram continuations. Activation alone isn't enough; the neuron
    should also write the n-gram's answer.
- **Causal:**
  - **Necessity:** mean-ablate the candidate neurons for a context. KL to the
    n-gram should rise sharply at that context and barely change at control contexts.
  - **Sufficiency (steering):** add the neuron's typical activation at an unrelated
    position. The model's next-token distribution should shift toward the n-gram's
    continuation for the neuron's context.
  - **Dose-response:** scale the neuron's activation from 0× to 2× and plot KL to the
    n-gram. A smooth, monotonic curve is stronger evidence than a single ablation.
- **Goal:** answer the project's second question directly with a list of neurons, the
  n-gram each one encodes, and evidence that each is both necessary and sufficient.

### Experiment 4: Where the transformer departs from n-grams (in-context copying)

**Status: done.** `uv run python -m ngramtf.exp4_in_context_copying` (~25 min the first time, mostly the
n-gram cache; it reuses exp2's cache if that exists). Design: [`results/l2_d256/exp4/DESIGN.md`](results/l2_d256/exp4/DESIGN.md),
numbers: [`results/l2_d256/exp4/REPORT.md`](results/l2_d256/exp4/REPORT.md). Short answer: **yes, mostly.** Positions
whose target is already in the window are 52% of positions but carry 78% of the transformer's advantage over
the 4-gram (adjusted for frequency and position: +0.82 nats more advantage at `A B … A → B` positions than at
novel ones). There are **no classic induction heads** (the synthetic repeated-token test is flat). Instead,
one layer-1 head, **L1H3**, does soft copying on natural text. Mean-ablating it with L1H1 and L1H4 removes 60% of that
induction-specific advantage and makes the model more 4-gram-like there, beyond all layer-matched controls.
KL to the 4-gram is *not* higher at seen positions: the model departs from the 4-gram everywhere, but only
the in-context departures pay off.

- **Question:** the least n-gram-like positions (` the`, ` took the`, `. The`) are the
  ones where the story's earlier text decides the next word. Is that in-context copying,
  done by induction heads, and is it the main thing the transformer does that n-grams can't?
- **Correlational:**
  - For each val position, record whether the true next token already appeared earlier in
    the 256-token window, and the gap Δ = (4-gram CE − transformer CE).
  - Correlate Δ and KL(transformer ‖ 4-gram) with "token seen earlier in context".
  - Score heads for induction behavior on repeated random-token sequences (the
    standard TransformerLens induction test).
- **Causal:**
  - Mean-ablate the induction heads.
  - Prediction: at positions where the next token appeared earlier, the transformer's
    CE gets worse and its KL to the 4-gram falls, i.e. it becomes more n-gram-like.
  - At other positions, little should change.
  - Control: ablate an equal number of non-induction heads.
- **Goal:** measure how much of the gap between the transformer and the n-grams is
  in-context copying. This complements Experiments 2–3, which cover where the
  transformer behaves like an n-gram.

### Suggested split and shared tooling

- One person per experiment. Experiments 1 and 2 are the quickest to start; Experiment 3
  benefits from Experiment 2's head list.
- Write one shared helper first, e.g. `kl_to_ngram(model, hooks, orders)` in `analyze.py`.
  It should run the model with TransformerLens hooks on the standard val windows and
  return per-position KL to each n-gram order. Every causal result above is then just
  this function called with different hooks.
