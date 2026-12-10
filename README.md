# N-grams vs. Transformers on TinyStories

Aadit Mital, August Hao, Evan Wen

How much of what a small transformer learns can be explained by n-gram statistics, and which
parts of the network are responsible?

We train Kneser-Ney n-gram models (n = 1 to 4) and a 2-layer transformer on TinyStories with the
same tokenizer, and compare their next-token distributions at the same positions. We then run
four interpretability experiments on the transformer to find which components act like an n-gram
and which do something else.

The slides are in [`ngram_vs_transformer.pdf`](ngram_vs_transformer.pdf).

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m ngramtf.data                         # download and tokenize TinyStories
uv run python -m ngramtf.train_ngram --max_order 4    # about 10 min and 4 GB of RAM
```

The tokenizer and the transformer checkpoints are in the repo. The token files and n-gram counts
are too big for git, so the last two commands rebuild them in `data/`.

## Reproducing the results

```bash
uv run python -m ngramtf.analyze --run l2_d256         # main comparison
uv run python -m ngramtf.exp1_direct_path              # about 30 s
uv run python -m ngramtf.exp2_prev_token_heads         # about 70 min on a laptop CPU
uv run python -m ngramtf.exp3_ngram_neurons            # about 30 min, plus scoring n-grams the first time
uv run python -m ngramtf.exp4_in_context_copying       # about 25 min
uv run pytest                                          # checks the n-gram code against a simple version
```

Everything is written to `results/l2_d256/`. Experiments 2 to 4 cache n-gram tables in
`data/interp_cache/`, so later runs are faster.

To train a new transformer:

```bash
uv run python -m ngramtf.train_transformer --name my_run --max_steps 5000
```

## Models

**N-grams:** interpolated Kneser-Ney, orders 1 to 4, counted on all 486M training tokens. We
stopped at 4 because 5-grams needed more memory than we had (over 12 GB).

**Transformer:** GPT-2 style, 2 layers, 8 heads per layer, d_model 256, d_mlp 1024, context
length 256, 3.75M parameters. We trained with AdamW (peak learning rate 1e-3, warmup then cosine
decay) on batches of 64 × 256 tokens. The schedule was set for 15,000 steps, but we stopped at
5,000 (about 82M tokens), when validation loss was improving by only about 0.03 nats per 500 steps.

| model       | val CE (nats/token) | perplexity |
| ----------- | ------------------: | ---------: |
| 1-gram      |                6.03 |      415.4 |
| 2-gram      |                3.62 |       37.3 |
| 3-gram      |                2.84 |       17.1 |
| 4-gram      |                2.50 |       12.2 |
| transformer |            **2.04** |    **7.7** |

The n-gram rows use the first 2M validation tokens. The numbers in the reports differ slightly
because they use random validation windows.

Both models use a 4096-token BPE vocabulary, since the distributions have to be over the same
tokens to be compared. Every story starts with `<|endoftext|>`, and contexts can cross story
boundaries for both models. TinyStories has some badly encoded characters (`â€™` instead of `’`),
which is why tokens like `â` show up in a few tables.

## Results

Our main measure is KL(transformer ‖ n-gram): how far the transformer's prediction is from the
n-gram's at the same position. `L0H6` means layer 0, head 6, and `N1.470` means layer 1, neuron 470. Unless noted, we ablate a component by replacing its output with its mean over separate
validation windows.

### Main comparison

[Full report](results/l2_d256/REPORT.md)

- The transformer moves through the n-gram orders during training. It is closest to the bigram
  around step 500 and to the trigram around step 2000. KL to the 4-gram is still falling at
  step 5000.
- No single order explains the final model. The 4-gram is the closest at 43% of positions, the
  3-gram at 37% and the 2-gram at 19%. Even using the best order at each position, the mean KL is
  about 1.0 nats.
- The match to the 3- and 4-gram is better for contexts that were common in training.
- The least n-gram-like contexts are ones like ` the` and ` took the`, where the next word depends
  on what happened earlier in the story.

### Experiment 1: Where are the bigrams stored?

[Full report](results/l2_d256/exp1/REPORT.md)

We tested whether the direct path from the embedding to the unembedding acts as a bigram model.
We compared its logit table to the bigram at every checkpoint, then ablated all attention and MLP
layers and added them back one at a time.

It doesn't: the direct path alone has a KL of 5.88 to the bigram. Adding back MLP 0 brings this
down to 1.49, which is lower than the full model (1.71). No other single component does this.

### Experiment 2: Which heads bring in the earlier tokens?

[Full report](results/l2_d256/exp2/REPORT.md)

A 3- or 4-gram needs the last two or three tokens, so some head has to move that information to
the current position. We measured where each head attends, ablated heads one at a time and in
groups, and did activation and path patching on pairs of contexts that differ in one token.

- L0H6 matters most. Ablating it raises KL to the 3-gram by 0.35 and to the 4-gram by 0.53, and
  lowers KL to the bigram by 0.19. L0H0, L0H3 and L0H5 have weaker effects.
- It isn't a clean previous-token head. Only 37% of its attention goes to the previous token.
- When the previous token is swapped, L0H6 carries 49% of the change in the prediction, almost all
  of it through MLP 0. Information from two tokens back is spread over more heads.
- Fixed-offset attention appears between steps 300 and 1000.

### Experiment 3: Are there neurons for specific n-grams?

[Full report](results/l2_d256/exp3/REPORT.md)

We picked 16 contexts where the first token changes the n-gram prediction a lot, such as
` heard a`, and compared them to the same ending after a different token (` a` not after
` heard`). We ranked neurons by attribution patching, then ablated and steered the top ones,
with random neurons as a control.

- Some neurons are very selective. N1.470 fires on ` heard a` and promotes ` knock` and ` bark`.
- No single neuron is responsible for an n-gram. On average, ablating the top neuron removes 4% of
  the effect, the top 10 remove 20% and the top 30 remove 42%. Random neurons remove about 0%.
- The neurons depend on the heads from Experiment 2. With all layer-0 heads ablated, the top
  neurons lose almost all of their selectivity.

### Experiment 4: Where does the transformer beat the n-grams?

[Design](results/l2_d256/exp4/DESIGN.md) · [Full report](results/l2_d256/exp4/REPORT.md)

We tested whether the transformer's advantage over the 4-gram comes from copying words that
already appeared in the story. We grouped positions by whether the next token was already in the
context, scored each head for copying, and ablated the top heads.

- Positions where the next token was already in the context are 52% of all positions, but they
  account for 78% of the transformer's advantage.
- Ablating L1H1, L1H3 and L1H4 removes 60% of the extra advantage at positions that follow an
  `A B … A → B` pattern. L1H3 does most of the work. The heads aren't only for copying, since
  predictions at other positions get somewhat worse too.
- These aren't classic induction heads. They barely work on repeated random tokens.
- KL to the 4-gram isn't higher at these positions. The transformer differs from the 4-gram
  everywhere, but the differences help most when the answer is in the context.

### Limitations

We studied one small model with one seed on one simple dataset, and training was stopped early.
The n-grams only go up to order 4, and they were counted on more data than the transformer saw.

## Repository layout

```
src/ngramtf/
  data.py                      download TinyStories, tokenize
  ngram.py, train_ngram.py     n-gram counts and Kneser-Ney models
  model.py                     transformer config, checkpoints, sampling
  train_transformer.py         training loop
  analyze.py                   main comparison over training
  compare.py                   quick comparison for a single checkpoint
  interp.py                    ablation, KL and bootstrap helpers for the experiments
  exp1_direct_path.py          Experiment 1
  exp2_prev_token_heads.py     Experiment 2
  exp3_ngram_neurons.py        Experiment 3
  exp4_in_context_copying.py   Experiment 4
  common.py                    paths and loading helpers
checkpoints/l2_d256/           final model and 11 earlier checkpoints
data/                          tokenizer and dataset stats
results/                       reports, plots and raw numbers
tests/                         tests for the n-gram code
```
