# Transformer vs. n-gram: `l2_d256`

Evaluated on 130,048 validation positions (512 random windows of 256 tokens),
with the same positions used for every model.

## Final checkpoint (step 5,000)

Transformer val cross-entropy: **2.037 nats/token**
(perplexity 7.67).

| model | val CE | mean KL(tf ‖ ng) | median KL | top-1 agree | closest order | context unseen in train |
|---|---:|---:|---:|---:|---:|---:|
| 1-gram KN | 6.002 | 3.937 | 3.583 | 8.4% | 0.9% | 0.0% |
| 2-gram KN | 3.603 | 1.701 | 1.488 | 31.9% | 19.4% | 0.0% |
| 3-gram KN | 2.813 | 1.242 | 1.001 | 47.2% | 36.7% | 0.1% |
| 4-gram KN | 2.451 | 1.212 | 0.932 | 52.2% | 42.9% | 1.4% |

- **mean / median KL:** extra nats per token lost by describing the transformer's next-token
  distribution with the n-gram's.
- **closest order:** share of positions where that order has the lowest KL to the transformer.

## 1. KL by training step

![training curve](training_curve.png)

## 2. Comparing the distributions

![KL by context frequency](kl_by_context_freq.png)

![best order](best_order.png)

## 3. Generations

See [generations.md](generations.md).

## 4. Most and least n-gram-like contexts

See [top_contexts.md](top_contexts.md).
