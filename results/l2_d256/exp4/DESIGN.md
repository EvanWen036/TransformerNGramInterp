# Experiment 4 design: where the transformer departs from n-grams (in-context copying)

Code: `src/ngramtf/exp4_in_context_copying.py`. Results: [REPORT.md](REPORT.md).
This file was written **before** the evaluation-set results were computed. It fixes the
hypotheses, the predictions, the selection rules and the test statistics in advance. The one
exception is noted under "Deviations from the original plan".

## Question

The [top-contexts analysis](../top_contexts.md) found that the least n-gram-like positions (` the`,
` took the`, `. The`) are the ones where earlier story text decides the next word. Is that
**in-context copying** (predicting a token because it already appeared in the context)? Is it done by
**induction heads**? And how much of the transformer's advantage over the 4-gram does it account for?

## Hypotheses and predictions

| # | hypothesis | prediction (what would support it) | what would refute it |
|---|---|---|---|
| H1 | The transformer's advantage over the 4-gram is concentrated where the target already occurs in the context | Δ = CE₄ − CE_tf is larger at *seen* positions than at *novel* ones, **after** adjusting for target frequency and position. KL(tf ‖ 4-gram) is also larger there. The transformer puts more probability mass on in-context tokens than the 4-gram does. | Adjusted difference ≈ 0 or negative |
| H2 | Some heads implement copying, and specifically induction (`… A B … A → B`) | Some layer-1 heads attend to "the token after the previous occurrence of the current token" well above the uniform-attention rate. | No head is above chance |
| H3 | Those heads are causally responsible for the copying advantage | Mean-ablating them **raises CE and lowers KL to the 4-gram at induction positions**, with little change at novel positions (DiD > 0 for ΔCE, DiD < 0 for ΔKL₄). The effect is larger than for layer-matched random head groups. | DiD indistinguishable from controls |
| H4 | Copying accounts for much of the transformer–n-gram gap | Ablating the copy heads removes a large share of the gap at induction positions. The seen positions carry more of the total gap than their share of positions. | Small share |

## Data

All windows are random 256-token val windows from `interp.val_windows` (the model's full context).
Three **disjoint roles**, each with 64 windows:

| role | windows | used for |
|---|---|---|
| **Evaluation** | `val_windows(64, seed=0)` (the same as exp1/exp2) | all reported correlational and causal results |
| **Mean** | `val_windows(64, seed=1)` (same as exp1/exp2) | the mean activations that mean ablation substitutes |
| **Selection** | `val_windows(64, seed=2)` | head scoring and choosing head sets A and B, so the heads are not chosen on the positions they are tested on |

Scored positions: t = 2…255 in each window (`FIRST = 2`, as in `analyze.py`), 16,256 per set. The
target is y = x[t+1]; the model sees x[0..t].

## Definitions

**Position types** (on the model's own window, which may include the end of the previous story):

- **novel**: y ∉ x[0..t].
- **repeat**: y ∈ x[0..t], but there is no earlier j with x[j−1] = x[t] and x[j] = y.
- **induction**: ∃ j ≤ t with x[j−1] = x[t] and x[j] = y. The pattern `A B … A` predicts `B`.
- **seen** = repeat ∪ induction.

**Per-position metrics:**

- CE_tf = −log p_tf(y), and CE_k = −log p_k-gram(y) (interpolated KN, orders 2–4, the same tables as exp2).
- **Δ = CE₄ − CE_tf** is the transformer's advantage over the 4-gram on the true token (positive means the transformer is better).
- **KL₄ = KL(p_tf ‖ p_4gram)**, the main measure in all the experiments.
- **In-context mass** = Σ_{v ∈ x[0..t]} p(v), computed for the transformer and the 4-gram. It is target-agnostic: it measures how much a model favours tokens it has already seen, whatever the true answer. The difference (tf − 4-gram) isolates the boost that n-gram statistics don't explain.

**Confounds and the adjustment.** Seen positions are not a random subset:
(a) **frequent targets** (`.`, ` the`) are trivially "seen" and are also easy for any model;
(b) **later positions** are more often seen and give the transformer more context in general. So
every seen-vs-novel comparison is also reported **adjusted**: positions are split into 20 strata
(target-unigram-frequency quintile × position-in-window quartile). Within each stratum we take
mean(seen) − mean(novel), then average over strata weighted by the number of seen (or induction)
positions. This is the effect on the seen positions, compared like-for-like. CIs: 1000
bootstraps resampling whole windows, since positions in a window are not independent.

## 4.1 Correlational

On the evaluation set, unablated model:

1. Mean CE_tf, CE₄, Δ, KL₂/₃/₄ and in-context mass, for each position type.
2. Raw and adjusted differences, (induction | repeat | seen) − novel, for Δ, KL₄ and the mass gap.
   Also the point-biserial correlation of the seen indicator with Δ and with KL₄. These are the
   correlations from our original plan.
3. Share of the total Σ Δ that falls on each position type, compared with that type's share of positions.
4. Δ and KL₄ binned by distance to the target's most recent earlier occurrence (1, 2–3, 4–7, … 128–255 tokens).
5. Δ by type within frequency quintiles (plot), and for example contexts (` the`, ` a`, …).

## 4.2 Head scoring and selection (selection set only)

Scores for all 16 heads:

| score | how |
|---|---|
| **Synthetic induction** (the standard TransformerLens test) | 64 sequences of BOS + R + R, where R is 50 tokens drawn uniformly from the 2,000 most frequent val tokens (not the whole vocab, because rare BPE junk tokens are barely trained). Score = mean attention from the second copy to the position right after the token's first occurrence. We also report attention to the first occurrence itself (duplicate) and to t−1, and the model's loss on copy 1 vs. copy 2. |
| **Natural induction ×uniform** | On real text, for queries t where x[t] occurred before: attention mass on keys j with x[j−1] = x[t], divided by the mass uniform attention over x[0..t] would give them. |
| **Natural duplicate ×uniform** | The same, for keys j < t with x[j] = x[t]. |
| **OV copying** | Re(Σλ)/Σ\|λ\| over the eigenvalues of W_E W_OV W_U (1 means the head copies the token it attends to). Weights only; LayerNorm ignored. |
| **DLA** | Direct logit attribution of the head's output to the true target (relative to the mean logit, through ln_final's scale and weight), averaged separately over induction and novel positions. |
| **Selection-set ablation DiD** | Mean-ablate the head. DiD = adjusted [ΔCE at induction positions − ΔCE at novel positions]. |

**Head sets (fixed rules, applied to the selection set):**

- **Set A, induction heads (attention-based):** layer-1 heads with natural induction ratio ≥ 3×,
  ranked by that ratio, at most 3. Layer 1 only, because an induction head needs to compose with a
  previous-token head in an earlier layer: a layer-0 head's keys contain only x[j], never x[j−1].
  If no head passes, use the top layer-1 head and flag it.
- **Set B, copy heads (causal, any layer):** heads whose selection-set ablation DiD has a lower 95% CI > 0,
  ranked by DiD, at most 3. This catches copying done by heads that aren't classic induction heads.

## 4.3 Causal (evaluation set)

Mean ablation of `blocks.{l}.attn.hook_z` for the chosen heads (same as exp2), using means from the mean set.

- **Every single head**, **set A**, **set B**, and **all layer-1 heads** (reference).
- For each, the change in CE, KL₄, KL₂ and in-context mass, by position type, plus the adjusted DiD
  (induction − novel) and (seen − novel).
- **Primary test statistic (pre-specified):** the adjusted DiD of ΔCE for set A, with its 95% CI, and
  its rank among the controls. **Secondary:** the adjusted DiD of ΔKL₄. H3 predicts it is *negative*:
  the model becomes more 4-gram-like where copying would have helped.
- **Controls:** every group of the same size drawn from the same layer(s), excluding all heads in A ∪ B.
  We use all combinations if there are ≤ 25, otherwise 25 random ones (our original plan's "equal number of
  non-induction heads", made layer-matched to be stricter). We report the share of controls with a
  smaller DiD.
- **Robustness:** resample ablation of the same sets (each window gets the heads' output from another window).
- **Mechanism check:** the synthetic repeat loss with the set ablated. If the heads do induction, the
  copy-2 advantage should shrink.
- **Gap accounting (H4):** share of the gap removed = mean ΔCE / mean Δ, per position type. Caveat:
  ablation removes whatever else the heads do too, so this is an upper bound on "copying via these
  heads" for novel positions and a rough estimate elsewhere.
- **Replication:** the Spearman correlation between selection-set and evaluation-set single-head DiDs
  across the 16 heads, and between natural induction ratio and evaluation DiD (the
  correlation of head score with effect).

## 4.4 Over training

For every checkpoint: the layer-1 natural induction ratios, the synthetic induction score and repeat
loss, and Δ by position type on the first 32 evaluation windows (the n-gram is fixed, so only the
transformer changes). Question: does the seen-vs-novel advantage grow when induction-like
attention forms, and does that line up with KL to the 4-gram still falling at step 5000?

## Deviations from the original plan, and why

1. **Head selection uses natural-text induction attention, not the synthetic test.** A pilot on the
   final checkpoint, run before this design was written, found that no head scores above 0.05 on
   repeated random tokens. The model's loss on the second copy is only about 0.4 nats lower than on
   the first, so this 2-layer, 82M-token model has no classic induction heads. Some layer-1 heads
   did attend to induction positions on natural text at about 3–4× uniform. The synthetic scores
   are still reported. The ≥ 3× threshold was set after seeing those pilot ratios (on different
   windows), so treat set A as partly informed by the pilot. Set B and the controls are not.
2. **Set B was added**, because copying could be done by heads that aren't classic induction heads.
3. **Three position types instead of a binary "seen"**, so token-level repetition (repeat) and
   pattern-completing induction can be told apart.
4. **The frequency × position adjustment was added**, because the raw seen-vs-novel comparison is
   confounded.

## Known limitations

- Windows can cross story boundaries. "Seen" is defined on the model's actual input, not the story.
- Mean ablation of a layer-1 head removes all of its function, not just copying. The
  controls and the novel-position effects measure that collateral damage.
- Induction needs a layer-0 previous-token head too. Ablating that head (exp2's subject) would also
  break the n-gram context, so it is not ablated here, and the copying circuit is only half-mapped.
- Exact-token copying only. Copying a name with a different tokenisation (` Lily` vs. `Lily`) counts as novel.

---

## Outcome vs. predictions (added after the run; numbers from [REPORT.md](REPORT.md))

| # | prediction | outcome | verdict |
|---|---|---|---|
| H1 | Δ larger at seen positions, after adjustment | Adjusted Δ: seen − novel **+0.56** [0.42, 0.79]; induction − novel **+0.82** [0.68, 1.02]. Seen positions are 52% of the positions but carry **78%** of the total gap. The transformer puts +0.16 more mass on in-context tokens than the 4-gram does at induction positions (adjusted). For ` the`, Δ is −0.18 at novel positions and +3.08 at induction positions. | **Supported** |
| H1 | KL₄ larger at seen positions | Adjusted −0.07 [−0.40, +0.17]: no difference. The transformer departs from the 4-gram about equally everywhere. At seen positions the departures *help* (lower CE); at novel ones they mostly don't. | **Not supported**, and this tells us something: KL alone doesn't separate "useful" departures from the others |
| H2 | Layer-1 heads attend to induction targets above chance | Synthetic test: max 0.043 attention, and the second copy is only 0.5 nats easier, so there are **no classic induction heads**. On natural text, L1H1 (4.0×), L1H4 (3.8×) and L1H3 (3.4×) are above chance. L1H3 is the real copy head: OV copying +0.64, DLA to the target 0.89 at induction positions vs. 0.23 at novel ones. | **Weakly supported** (soft, natural-text-only induction) |
| H3 | Ablating set A: DiD ΔCE > 0, DiD ΔKL₄ < 0, beyond the controls | Set A: DiD ΔCE **+0.50** [0.41, 0.60], above all 10 layer-matched controls (max −0.07). DiD ΔKL₄ **−0.10** [−0.16, −0.05], below all controls. The resample ablation agrees (+0.52 / −0.14). Set B (L1H3, L1H1, L0H1): +0.63, above all 25 controls. **But** ablating set A also raises CE at novel positions (+0.14) and lowers KL₄ everywhere, so the heads aren't copy-only. L1H4 alone does nothing (DiD −0.01): it attends to induction targets without writing them. Almost all of the effect is **L1H3** (+0.35 alone), with L1H1 second (+0.11). Selection → evaluation replication across heads: ρ = 0.94. | **Supported**, with the specificity caveat |
| H4 | Copying accounts for much of the gap | Set A removes **60%** of the adjusted excess advantage at induction positions; set B removes **76%**. Copying, done mainly by L1H3, accounts for most of the induction-position advantage. Those positions plus the repeat positions carry ~78% of the transformer's total advantage over the 4-gram. | **Supported** |
| 4.4 | — | The advantage at seen positions over novel ones appears early (adjusted DiD +0.46 by step 100, +0.63 by step 500), well before natural induction attention reaches 3× (step 3000). Synthetic induction only starts rising after step 2000. Early copying looks like token-level boosting of in-context tokens. Pattern-based induction emerges slowly and is still forming at step 5000, which fits KL to the 4-gram still falling there. | Descriptive |
