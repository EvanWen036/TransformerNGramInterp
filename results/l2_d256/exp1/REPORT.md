# Experiment 1: the direct path and the bigram

## A. Direct-path logit table vs. KN bigram, over training

Row t of the table = `W_U(ln_final(W_E[t]))`, the logits you get from token t with both blocks
skipped. Each row is compared with the KN bigram's log-probs for context t. Averages are weighted
by how often t appears in training (unweighted Spearman also shown).

![direct path](direct_path.png)

| step | Spearman | Spearman (unweighted) | KL(direct ‖ bigram) | top-1 agree |
|---:|---:|---:|---:|---:|
| 0 | 0.002 | 0.000 | 7.606 | 0.0% |
| 50 | 0.003 | 0.001 | 7.602 | 0.0% |
| 100 | 0.010 | 0.008 | 7.580 | 0.0% |
| 200 | 0.056 | 0.051 | 7.444 | 0.5% |
| 300 | 0.125 | 0.122 | 7.268 | 0.6% |
| 500 | 0.210 | 0.204 | 7.180 | 1.3% |
| 750 | 0.244 | 0.243 | 7.226 | 1.5% |
| 1000 | 0.260 | 0.263 | 7.257 | 1.1% |
| 1500 | 0.273 | 0.279 | 7.358 | 1.3% |
| 2000 | 0.279 | 0.287 | 7.457 | 1.2% |
| 3000 | 0.269 | 0.288 | 7.721 | 0.6% |
| 5000 | 0.266 | 0.283 | 8.068 | 0.7% |

The grey "full model" line in the plot is the whole model's KL to the bigram from `training_curve.json`
(computed on actual val positions, so it's not quite the same quantity, but it's the same units).

## B. Mean-ablating the blocks (final checkpoint)

16,256 val positions. Ablated components are replaced by their mean over separate val windows.
"direct path + X" = everything except X is ablated. "full model - X" = only X is ablated.

| config | CE | KL to 1-gram | KL to 2-gram | KL to 3-gram | KL to 4-gram |
|---|---:|---:|---:|---:|---:|
| full model | 2.008 | 3.944 | 1.713 | 1.237 | 1.201 |
| direct path only | 11.403 | 1.830 | 5.878 | 7.546 | 8.546 |
| direct path + attn 0 | 10.695 | 1.807 | 5.794 | 7.432 | 8.421 |
| direct path + MLP 0 | 5.349 | 2.559 | 1.492 | 2.869 | 3.609 |
| direct path + attn 1 | 8.565 | 1.614 | 5.659 | 7.340 | 8.361 |
| direct path + MLP 1 | 8.837 | 1.385 | 5.479 | 7.180 | 8.200 |
| full model - attn 0 | 4.282 | 2.989 | 1.258 | 2.577 | 3.311 |
| full model - MLP 0 | 7.170 | 1.292 | 5.502 | 7.206 | 8.242 |
| full model - attn 1 | 2.692 | 3.356 | 1.154 | 0.934 | 1.136 |
| full model - MLP 1 | 2.797 | 3.177 | 2.184 | 2.387 | 2.679 |
