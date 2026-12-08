# Experiment 3: neurons for specific n-grams

Final checkpoint. 16 contexts; each compared with **hard negatives**: the same suffix after a different token (e.g. ` upon a` vs. other ` a`). Each example is a 64-token val window ending at the position. m = KL(model ‖ n-gram(suffix)) − KL(model ‖ n-gram(context)); **gap** = mean m at the context − mean m at hard negatives (the model's context-specific behaviour, in nats). Neurons are ranked by attribution patching. Random controls: same number of neurons from the same layers, 5 draws.

## Contexts

| context | n-gram | val count | KL(ctx ‖ suffix n-gram) | n-gram next (ctx) | n-gram next (suffix) | model gap |
|---|---:|---:|---:|---|---|---:|
| `' big,'` | 3 | 1619 | 3.70 | `' red'` 0.07, `' scary'` 0.06, `' shiny'` 0.04 | `' "'` 0.14, `' but'` 0.08, `' there'` 0.06 | 7.63 |
| `'Tom and'` | 3 | 1231 | 3.26 | `' Lily'` 0.44, `' Mia'` 0.16, `' Sam'` 0.11 | `' said'` 0.05, `' the'` 0.05, `' he'` 0.02 | 9.80 |
| `' heard a'` | 3 | 1815 | 2.96 | `' loud'` 0.35, `' voice'` 0.22, `' noise'` 0.14 | `' time'` 0.11, `' big'` 0.10, `' little'` 0.08 | 7.41 |
| `' Timmy.'` | 3 | 1561 | 2.63 | `' Timmy'` 0.64, `' He'` 0.10, `'\n'` 0.05 | `'\n'` 0.15, `' She'` 0.12, `' He'` 0.12 | 4.70 |
| `' put it'` | 3 | 1251 | 2.52 | `' in'` 0.40, `' on'` 0.31, `' back'` 0.10 | `' was'` 0.18, `'.'` 0.16, `' to'` 0.04 | 7.89 |
| `' was time'` | 3 | 1176 | 2.41 | `' to'` 0.73, `' for'` 0.26, `'.'` 0.00 | `','` 0.58, `' there'` 0.15, `'.'` 0.06 | 8.64 |
| `' are you'` | 3 | 1255 | 2.34 | `' doing'` 0.43, `'?"'` 0.08, `' so'` 0.05 | `','` 0.09, `'.'` 0.07, `' can'` 0.07 | 6.96 |
| `' was the'` | 3 | 1412 | 2.13 | `' best'` 0.23, `' most'` 0.12, `' perfect'` 0.05 | `' park'` 0.04, `' little'` 0.02, `' sky'` 0.01 | 3.59 |
| `' moral of the'` | 4 | 573 | 2.42 | `' story'` 1.00, `' ta'` 0.00, `' wise'` 0.00 | `' story'` 0.09, `' day'` 0.06, `' tree'` 0.02 | 11.12 |
| `' asked, "'` | 4 | 746 | 1.83 | `'What'` 0.38, `'Can'` 0.16, `'Why'` 0.13 | `'I'` 0.15, `'Yes'` 0.07, `'You'` 0.05 | 5.29 |
| `' Lily. She'` | 4 | 2517 | 1.77 | `' loved'` 0.68, `' had'` 0.14, `' was'` 0.06 | `' was'` 0.12, `' said'` 0.06, `' loved'` 0.05 | 3.74 |
| `' It was so'` | 4 | 763 | 1.51 | `' much'` 0.15, `' big'` 0.11, `' pretty'` 0.07 | `' happy'` 0.35, `' excited'` 0.22, `' proud'` 0.07 | 3.60 |
| `' on, Lily'` | 4 | 761 | 1.35 | `' always'` 0.19, `' and'` 0.16, `' learned'` 0.11 | `'.'` 0.17, `"'s"` 0.16, `' and'` 0.09 | 3.17 |
| `' outside in the'` | 4 | 508 | 1.32 | `' sunshine'` 0.19, `' sun'` 0.18, `' park'` 0.16 | `' park'` 0.14, `' sky'` 0.07, `' garden'` 0.06 | 3.90 |
| `' asked her mom'` | 4 | 676 | 1.32 | `','` 0.28, `' if'` 0.28, `' for'` 0.13 | `'.'` 0.17, `' and'` 0.14, `' said'` 0.09 | 5.18 |
| `' it was very'` | 4 | 484 | 1.30 | `' pretty'` 0.08, `' cold'` 0.07, `' hot'` 0.05 | `' happy'` 0.18, `' excited'` 0.09, `' sad'` 0.08 | 3.25 |

## Necessity and sufficiency of the top-k neurons

![concentration](concentration.png)

Share of the gap removed (necessity: top-k set to their hard-negative mean at the context) and induced (sufficiency: the pos − hard-negative shift added at hard negatives). Random = mean over random sets.

| context | nec. k=1 | nec. k=3 | nec. k=10 | nec. k=30 | nec. random k=10 | suff. k=1 | suff. k=3 | suff. k=10 | suff. k=30 | suff. random k=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `' big,'` | 0.04 | 0.12 | 0.38 | 0.67 | 0.00 | 0.01 | 0.03 | 0.13 | 0.55 | -0.00 |
| `'Tom and'` | 0.02 | 0.05 | 0.12 | 0.22 | -0.00 | -0.00 | 0.01 | 0.03 | 0.10 | 0.00 |
| `' heard a'` | 0.05 | 0.09 | 0.21 | 0.42 | 0.00 | 0.00 | 0.02 | 0.05 | 0.10 | 0.00 |
| `' Timmy.'` | 0.03 | 0.11 | 0.42 | 0.67 | -0.00 | -0.01 | -0.01 | -0.02 | -0.06 | 0.00 |
| `' put it'` | 0.01 | 0.04 | 0.10 | 0.21 | -0.00 | 0.02 | 0.07 | 0.13 | 0.26 | 0.00 |
| `' was time'` | 0.01 | 0.03 | 0.17 | 0.69 | 0.00 | 0.04 | 0.05 | 0.09 | 0.27 | -0.00 |
| `' are you'` | 0.01 | 0.02 | 0.09 | 0.32 | 0.00 | 0.00 | -0.00 | 0.05 | 0.12 | 0.00 |
| `' was the'` | 0.08 | 0.15 | 0.32 | 0.56 | -0.00 | 0.01 | 0.04 | 0.07 | 0.18 | 0.00 |
| `' moral of the'` | 0.00 | 0.01 | 0.07 | 0.45 | 0.00 | 0.00 | 0.01 | 0.07 | 0.17 | 0.00 |
| `' asked, "'` | 0.02 | 0.04 | 0.13 | 0.33 | 0.00 | 0.02 | 0.02 | 0.09 | 0.34 | 0.00 |
| `' Lily. She'` | 0.04 | 0.08 | 0.16 | 0.25 | -0.01 | -0.01 | 0.01 | 0.08 | 0.17 | 0.00 |
| `' It was so'` | 0.08 | 0.16 | 0.34 | 0.73 | 0.00 | 0.04 | 0.07 | 0.18 | 0.50 | -0.00 |
| `' on, Lily'` | 0.02 | 0.06 | 0.13 | 0.23 | 0.00 | 0.00 | 0.03 | 0.02 | 0.09 | 0.00 |
| `' outside in the'` | 0.09 | 0.13 | 0.19 | 0.26 | -0.00 | 0.03 | 0.05 | 0.09 | 0.18 | 0.00 |
| `' asked her mom'` | 0.02 | 0.05 | 0.15 | 0.29 | 0.00 | 0.02 | 0.06 | 0.10 | 0.13 | -0.00 |
| `' it was very'` | 0.06 | 0.13 | 0.24 | 0.39 | 0.00 | 0.06 | 0.12 | 0.22 | 0.38 | 0.00 |
| **mean** | 0.04 | 0.08 | 0.20 | 0.42 | 0.00 | 0.02 | 0.04 | 0.09 | 0.22 | 0.00 |

Attribution concentration: share of all positive attribution held by the top-k neurons.

| context | top 1 | top 3 | top 10 | top 30 | top 100 | top 300 | best AUROC | neurons AUROC > 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `' big,'` | 0.05 | 0.13 | 0.24 | 0.41 | 0.65 | 0.88 | 1.00 | 110 |
| `'Tom and'` | 0.06 | 0.13 | 0.24 | 0.38 | 0.61 | 0.85 | 0.99 | 79 |
| `' heard a'` | 0.04 | 0.09 | 0.16 | 0.29 | 0.54 | 0.83 | 1.00 | 150 |
| `' Timmy.'` | 0.02 | 0.07 | 0.17 | 0.31 | 0.55 | 0.82 | 1.00 | 70 |
| `' put it'` | 0.03 | 0.08 | 0.16 | 0.30 | 0.55 | 0.82 | 1.00 | 86 |
| `' was time'` | 0.03 | 0.06 | 0.16 | 0.32 | 0.60 | 0.86 | 1.00 | 272 |
| `' are you'` | 0.02 | 0.05 | 0.12 | 0.27 | 0.52 | 0.81 | 1.00 | 62 |
| `' was the'` | 0.04 | 0.08 | 0.17 | 0.31 | 0.57 | 0.86 | 0.98 | 42 |
| `' moral of the'` | 0.04 | 0.08 | 0.19 | 0.33 | 0.59 | 0.86 | 1.00 | 190 |
| `' asked, "'` | 0.03 | 0.07 | 0.17 | 0.35 | 0.62 | 0.88 | 0.99 | 97 |
| `' Lily. She'` | 0.03 | 0.07 | 0.15 | 0.28 | 0.52 | 0.80 | 0.97 | 133 |
| `' It was so'` | 0.07 | 0.14 | 0.24 | 0.38 | 0.63 | 0.87 | 0.98 | 50 |
| `' on, Lily'` | 0.02 | 0.06 | 0.15 | 0.30 | 0.55 | 0.83 | 1.00 | 135 |
| `' outside in the'` | 0.08 | 0.11 | 0.18 | 0.32 | 0.58 | 0.85 | 0.98 | 42 |
| `' asked her mom'` | 0.04 | 0.07 | 0.17 | 0.32 | 0.57 | 0.82 | 1.00 | 97 |
| `' it was very'` | 0.07 | 0.14 | 0.23 | 0.37 | 0.62 | 0.86 | 0.96 | 18 |

## Dose-response (top-10 neurons)

![dose](dose.png)

| context | α=0.0 | α=0.25 | α=0.5 | α=0.75 | α=1.0 | α=1.5 | α=2.0 (at context) | α=0.0 | α=0.25 | α=0.5 | α=0.75 | α=1.0 | α=1.5 | α=2.0 (at hard neg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `' big,'` | 0.62 | 0.79 | 0.90 | 0.97 | 1.00 | 1.03 | 1.04 | 0.00 | 0.01 | 0.02 | 0.06 | 0.13 | 0.46 | 0.82 |
| `'Tom and'` | 0.88 | 0.92 | 0.96 | 0.98 | 1.00 | 1.02 | 1.03 | 0.00 | 0.01 | 0.01 | 0.02 | 0.03 | 0.07 | 0.12 |
| `' heard a'` | 0.79 | 0.86 | 0.92 | 0.97 | 1.00 | 1.04 | 1.06 | 0.00 | 0.01 | 0.02 | 0.03 | 0.05 | 0.10 | 0.18 |
| `' Timmy.'` | 0.58 | 0.73 | 0.86 | 0.95 | 1.00 | 1.05 | 1.07 | 0.00 | -0.01 | -0.01 | -0.02 | -0.02 | -0.03 | -0.04 |
| `' put it'` | 0.90 | 0.94 | 0.97 | 0.99 | 1.00 | 1.02 | 1.03 | 0.00 | 0.02 | 0.04 | 0.08 | 0.13 | 0.26 | 0.40 |
| `' was time'` | 0.83 | 0.92 | 0.96 | 0.99 | 1.00 | 1.01 | 1.01 | 0.00 | 0.01 | 0.03 | 0.06 | 0.09 | 0.18 | 0.31 |
| `' are you'` | 0.91 | 0.95 | 0.97 | 0.99 | 1.00 | 1.02 | 1.03 | 0.00 | 0.01 | 0.02 | 0.03 | 0.05 | 0.10 | 0.17 |
| `' was the'` | 0.68 | 0.77 | 0.86 | 0.93 | 1.00 | 1.11 | 1.19 | 0.00 | 0.01 | 0.03 | 0.04 | 0.07 | 0.13 | 0.22 |
| `' moral of the'` | 0.93 | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.01 | 0.02 | 0.04 | 0.07 | 0.18 | 0.36 |
| `' asked, "'` | 0.87 | 0.91 | 0.94 | 0.98 | 1.00 | 1.04 | 1.06 | 0.00 | 0.02 | 0.04 | 0.06 | 0.09 | 0.18 | 0.29 |
| `' Lily. She'` | 0.84 | 0.88 | 0.92 | 0.96 | 1.00 | 1.06 | 1.09 | 0.00 | 0.02 | 0.04 | 0.06 | 0.08 | 0.13 | 0.18 |
| `' It was so'` | 0.66 | 0.77 | 0.87 | 0.95 | 1.00 | 1.07 | 1.10 | 0.00 | 0.02 | 0.06 | 0.11 | 0.18 | 0.41 | 0.72 |
| `' on, Lily'` | 0.87 | 0.90 | 0.93 | 0.97 | 1.00 | 1.06 | 1.10 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.04 | 0.07 |
| `' outside in the'` | 0.81 | 0.85 | 0.90 | 0.95 | 1.00 | 1.08 | 1.14 | 0.00 | 0.02 | 0.04 | 0.06 | 0.09 | 0.15 | 0.24 |
| `' asked her mom'` | 0.85 | 0.90 | 0.94 | 0.98 | 1.00 | 1.03 | 1.04 | 0.00 | 0.02 | 0.04 | 0.07 | 0.10 | 0.20 | 0.33 |
| `' it was very'` | 0.76 | 0.84 | 0.91 | 0.96 | 1.00 | 1.05 | 1.08 | 0.00 | 0.04 | 0.09 | 0.15 | 0.22 | 0.42 | 0.64 |

## Specificity, steering at unrelated positions, and dependence on the exp2 heads

Specificity: mean KL(clean ‖ edited) when the top-10 are set to their hard-negative mean, at the context vs. at random val positions. Steering: the pos − hard-negative shift added at random positions; probability of the context n-gram's top continuation before → after. Head dependence: the top-10 neurons' context selectivity (pos − hard-neg activation, signed) left when the heads are mean-ablated (1 = unaffected, 0 = gone).

| context | KL change at context | at random | steer token | p before | p after | selectivity left w/o L0H6 | w/o all L0 heads |
|---|---:|---:|---|---:|---:|---:|---:|
| `' big,'` | 0.787 | 0.038 | `' red'` | 0.0003 | 0.0012 | 0.48 | 0.00 |
| `'Tom and'` | 0.333 | 0.016 | `' Lily'` | 0.0054 | 0.0102 | 0.69 | 0.06 |
| `' heard a'` | 0.340 | 0.034 | `' loud'` | 0.0001 | 0.0012 | 0.71 | 0.04 |
| `' Timmy.'` | 0.562 | 0.027 | `' Timmy'` | 0.0006 | 0.0023 | 0.92 | 0.01 |
| `' put it'` | 0.200 | 0.008 | `' in'` | 0.0096 | 0.0383 | 0.84 | 0.01 |
| `' was time'` | 0.207 | 0.010 | `' to'` | 0.0193 | 0.0529 | 0.39 | -0.00 |
| `' are you'` | 0.120 | 0.034 | `' doing'` | 0.0000 | 0.0002 | 0.48 | 0.03 |
| `' was the'` | 0.306 | 0.028 | `' best'` | 0.0008 | 0.0029 | 0.15 | 0.02 |
| `' moral of the'` | 0.070 | 0.004 | `' story'` | 0.0001 | 0.0022 | 0.27 | 0.01 |
| `' asked, "'` | 0.137 | 0.008 | `'What'` | 0.0018 | 0.0033 | 0.86 | 0.05 |
| `' Lily. She'` | 0.274 | 0.017 | `' loved'` | 0.0007 | 0.0018 | 0.83 | 0.01 |
| `' It was so'` | 0.399 | 0.025 | `' much'` | 0.0002 | 0.0004 | 0.34 | 0.06 |
| `' on, Lily'` | 0.226 | 0.018 | `' always'` | 0.0010 | 0.0018 | 0.88 | 0.19 |
| `' outside in the'` | 0.351 | 0.022 | `' sunshine'` | 0.0004 | 0.0006 | 0.68 | 0.00 |
| `' asked her mom'` | 0.249 | 0.021 | `','` | 0.0366 | 0.0728 | 0.73 | 0.02 |
| `' it was very'` | 0.263 | 0.026 | `' pretty'` | 0.0004 | 0.0006 | 0.41 | 0.08 |

## Layers

![layers](layers.png)

## Top neurons per context

Attribution = estimated drop in m (nats) when the neuron alone is set to its hard-negative mean. AUROC hard = context vs. hard negatives; AUROC rand = context vs. random positions. out corr = correlation of the neuron's direct logit effect (W_out W_U) with log p_ctx − log p_suffix over relevant tokens.

**`' big,'`** → `' red'` 0.07, `' scary'` 0.06, `' shiny'` 0.04

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N0.134 | +0.149 | 1.00 | 0.98 | 2.37 / -0.09 / 0.12 | +0.40 | `' surprise'`, `' day'`, `' chance'`, `'u'`, `' adventure'` |
| N1.940 | +0.130 | 0.99 | 0.98 | 2.82 / 0.09 / 0.13 | +0.83 | `' delicious'`, `' juicy'`, `' beautiful'`, `' scary'`, `' impressive'` |
| N0.154 | +0.126 | 0.99 | 1.00 | 2.09 / -0.03 / -0.03 | +0.48 | `'arian'`, `'ards'`, `'umbers'`, `'ture'`, `'ier'` |
| N0.244 | +0.063 | 0.09 | 0.70 | 0.14 / 1.04 / 0.07 | -0.67 | `'ag'`, `'k'`, `'ages'`, `' but'`, `' enjoying'` |
| N0.968 | +0.058 | 0.99 | 0.96 | 1.34 / -0.09 / 0.04 | +0.62 | `'ying'`, `'ish'`, `' safe'`, `' right'`, `'ished'` |

**`'Tom and'`** → `' Lily'` 0.44, `' Mia'` 0.16, `' Sam'` 0.11

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.715 | +0.141 | 0.99 | 1.00 | 2.52 / 0.30 / 0.02 | +0.07 | `' pret'`, `' might'`, `' Sue'`, `' van'`, `' yellow'` |
| N0.166 | +0.109 | 0.99 | 1.00 | 1.68 / 0.10 / -0.04 | +0.50 | `' stronger'`, `' badly'`, `' okay'`, `' sick'`, `' faster'` |
| N1.546 | +0.067 | 0.39 | 0.51 | -0.00 / 0.52 / 0.08 | -0.49 | `' Leo'`, `'Ben'`, `' Buddy'`, `'Max'`, `' Ben'` |
| N1.399 | +0.052 | 0.97 | 0.99 | 1.63 / 0.22 / 0.02 | -0.04 | `'op'`, `'id'`, `' Mummy'`, `' kissed'`, `' okay'` |
| N1.819 | +0.038 | 0.91 | 0.96 | 1.58 / 0.38 / 0.11 | +0.30 | `'na'`, `'\x12'`, `' Bella'`, `'urb'`, `'comfortable'` |

**`' heard a'`** → `' loud'` 0.35, `' voice'` 0.22, `' noise'` 0.14

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.470 | +0.220 | 1.00 | 1.00 | 3.84 / 0.04 / -0.01 | +0.45 | `' knock'`, `' bark'`, `' spe'`, `' giggle'`, `'ts'` |
| N1.621 | +0.125 | 1.00 | 0.99 | 2.39 / 0.06 / 0.05 | +0.54 | `' noise'`, `' problem'`, `' sound'`, `'era'`, `' times'` |
| N0.635 | +0.085 | 0.96 | 0.99 | 1.31 / 0.14 / -0.01 | +0.22 | `' loud'`, `' words'`, `' time'`, `' job'`, `'ct'` |
| N1.605 | +0.081 | 0.06 | 0.29 | -0.12 / 1.15 / 0.06 | -0.22 | `'as'`, `' torn'`, `'ce'`, `' tiger'`, `'pp'` |
| N0.84 | +0.058 | 1.00 | 1.00 | 1.91 / 0.17 / -0.04 | +0.15 | `'ies'`, `'ick'`, `'ars'`, `' kept'`, `'ssed'` |

**`' Timmy.'`** → `' Timmy'` 0.64, `' He'` 0.10, `'\n'` 0.05

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.1019 | +0.104 | 0.73 | 0.84 | 0.95 / 0.33 / 0.11 | -0.25 | `'akes'`, `'oph'`, `' neckl'`, `' decor'`, `' brace'` |
| N0.315 | +0.103 | 0.46 | 0.59 | -0.02 / 1.26 / 0.65 | -0.26 | `' helm'`, `' themselves'`, `' sudden'`, `' mistake'`, `' Lee'` |
| N1.414 | +0.096 | 0.21 | 0.27 | -0.10 / 0.69 / 0.21 | -0.10 | `'d'`, `'pt'`, `'k'`, `'€™'`, `'ye'` |
| N1.566 | +0.083 | 0.21 | 0.20 | -0.12 / 0.83 / 0.23 | +0.23 | `'ge'`, `'aid'`, `'age'`, `'She'`, `'He'` |
| N1.848 | +0.065 | 0.42 | 0.57 | -0.06 / 0.29 / 0.05 | +0.26 | `'ff'`, `"'t"`, `'cer'`, `' yet'`, `'at'` |

**`' put it'`** → `' in'` 0.40, `' on'` 0.31, `' back'` 0.10

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.534 | +0.073 | 1.00 | 1.00 | 2.78 / 0.16 / -0.03 | +0.42 | `'�'`, `' near'`, `'uit'`, `' against'`, `' hill'` |
| N1.287 | +0.053 | 0.98 | 1.00 | 2.63 / 0.39 / 0.02 | +0.60 | `' near'`, `' far'`, `' in'`, `'d'`, `' away'` |
| N1.145 | +0.043 | 0.99 | 1.00 | 2.92 / 0.33 / 0.06 | +0.54 | `'am'`, `'os'`, `'ars'`, `'erly'`, `' there'` |
| N0.108 | +0.038 | 0.99 | 1.00 | 2.45 / 0.54 / 0.03 | +0.40 | `' jack'`, `'ies'`, `' sounds'`, `' around'`, `'co'` |
| N1.745 | +0.028 | 0.99 | 0.99 | 2.22 / 0.05 / 0.01 | +0.40 | `'Give'`, `'side'`, `'No'`, `'Come'`, `'Bye'` |

**`' was time'`** → `' to'` 0.73, `' for'` 0.26, `'.'` 0.00

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.6 | +0.047 | 0.07 | 0.22 | -0.14 / 1.42 / 0.11 | -0.66 | `' there'`, `'owed'`, `' Nemo'`, `'ant'`, `' Fin'` |
| N0.641 | +0.034 | 0.99 | 0.99 | 1.89 / -0.05 / 0.01 | +0.13 | `'ophone'`, `'owed'`, `'ared'`, `'other'`, `'aby'` |
| N0.435 | +0.034 | 1.00 | 0.98 | 0.81 / -0.12 / -0.04 | +0.30 | `'€™'`, `'ely'`, `'ro'`, `'r'`, `' work'` |
| N1.991 | +0.027 | 0.98 | 0.99 | 2.10 / 0.22 / 0.06 | +0.33 | `'on'`, `'id'`, `' met'`, `'ared'`, `'ied'` |
| N0.614 | +0.026 | 1.00 | 1.00 | 1.74 / 0.33 / -0.02 | +0.43 | `'as'`, `'y'`, `'c'`, `'ak'`, `' work'` |

**`' are you'`** → `' doing'` 0.43, `'?"'` 0.08, `' so'` 0.05

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.220 | +0.042 | 0.25 | 0.32 | -0.10 / 0.70 / 0.16 | -0.46 | `' reach'`, `' keep'`, `' ride'`, `' hold'`, `' watch'` |
| N0.888 | +0.040 | 0.86 | 0.99 | 1.92 / 0.70 / -0.03 | +0.09 | `' welcome'`, `'ets'`, `'ies'`, `' okay'`, `'ased'` |
| N1.165 | +0.035 | 0.29 | 0.40 | -0.00 / 0.94 / 0.31 | -0.46 | `' and'`, `' forgive'`, `' call'`, `' learn'`, `' whisp'` |
| N1.310 | +0.030 | 0.19 | 0.46 | -0.01 / 0.79 / 0.07 | -0.53 | `'ting'`, `' mean'`, `' them'`, `' us'`, `' can'` |
| N1.477 | +0.028 | 0.95 | 1.00 | 2.40 / 0.61 / 0.01 | +0.43 | `' ready'`, `' having'`, `' determined'`, `' up'`, `'ould'` |

**`' was the'`** → `' best'` 0.23, `' most'` 0.12, `' perfect'` 0.05

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N0.5 | +0.233 | 0.98 | 1.00 | 2.86 / 1.04 / -0.02 | +0.29 | `'time'`, `' birthday'`, `' chance'`, `' right'`, `'s'` |
| N1.106 | +0.143 | 0.93 | 0.88 | 1.35 / -0.06 / 0.06 | +0.52 | `'?"'`, `'?'`, `'ted'`, `' The'`, `' true'` |
| N1.64 | +0.079 | 0.90 | 1.00 | 2.12 / 0.94 / 0.00 | +0.34 | `'hip'`, `' great'`, `' wonderful'`, `' fast'`, `' fun'` |
| N1.702 | +0.075 | 0.97 | 0.98 | 1.89 / 0.10 / 0.03 | +0.21 | `'ater'`, `' seal'`, `' best'`, `' end'`, `' monkey'` |
| N0.134 | +0.071 | 0.13 | 0.83 | 0.37 / 1.22 / 0.12 | +0.08 | `' surprise'`, `' day'`, `' chance'`, `'u'`, `' adventure'` |

**`' moral of the'`** → `' story'` 1.00, `' ta'` 0.00, `' wise'` 0.00

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.697 | +0.020 | 1.00 | 1.00 | 2.78 / 0.09 / 0.01 | +0.20 | `' end'`, `' story'`, `' it'`, `' set'`, `' care'` |
| N0.796 | +0.009 | 1.00 | 1.00 | 1.77 / 0.21 / -0.01 | +0.16 | `'arian'`, `'ook'`, `'king'`, `'round'`, `'b'` |
| N0.250 | +0.009 | 0.98 | 0.99 | 1.45 / 0.01 / -0.02 | +0.11 | `' remember'`, `'ward'`, `' forward'`, `'ead'`, `' whenever'` |
| N0.733 | +0.009 | 1.00 | 0.99 | 1.53 / 0.06 / 0.08 | +0.26 | `'ing'`, `'led'`, `'ings'`, `'ling'`, `' more'` |
| N0.979 | +0.008 | 1.00 | 1.00 | 2.56 / 0.35 / 0.01 | +0.24 | `'apping'`, `'ister'`, `'cks'`, `'ck'`, `'ut'` |

**`' asked, "'`** → `'What'` 0.38, `'Can'` 0.16, `'Why'` 0.13

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.144 | +0.078 | 0.98 | 0.99 | 1.60 / 0.00 / 0.02 | +0.43 | `'pping'`, `'ight'`, `'ood'`, `' sees'`, `' many'` |
| N0.14 | +0.061 | 0.98 | 0.99 | 1.18 / 0.13 / 0.03 | +0.38 | `'Mum'`, `'bble'`, `"'t"`, `'lp'`, `'ball'` |
| N0.817 | +0.052 | 0.07 | 0.64 | 0.28 / 1.01 / 0.20 | -0.31 | `'pt'`, `'p'`, `'ces'`, `'g'`, `'eezed'` |
| N0.654 | +0.046 | 0.98 | 0.95 | 0.85 / 0.18 / 0.04 | +0.64 | `'d'`, `'ny'`, `'er'`, `' repair'`, `'What'` |
| N0.935 | +0.044 | 0.97 | 0.95 | 0.57 / -0.07 / -0.03 | +0.21 | `'ric'`, `'ross'`, `' Inside'`, `'€™'`, `' frag'` |

**`' Lily. She'`** → `' loved'` 0.68, `' had'` 0.14, `' was'` 0.06

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N0.315 | +0.107 | 0.26 | 0.32 | 0.15 / 1.62 / 0.65 | +0.14 | `' helm'`, `' themselves'`, `' sudden'`, `' mistake'`, `' Lee'` |
| N0.655 | +0.075 | 0.91 | 0.92 | 0.81 / -0.03 / -0.02 | +0.20 | `'n'`, `'zy'`, `'et'`, `' love'`, `' you'` |
| N1.215 | +0.067 | 0.94 | 0.91 | 0.72 / -0.05 / -0.01 | +0.27 | `' girl'`, `' amazing'`, `','`, `' young'`, `' people'` |
| N1.242 | +0.043 | 0.95 | 0.93 | 0.82 / -0.08 / -0.02 | +0.06 | `'room'`, `'!'`, `' stop'`, `' ag'`, `' seat'` |
| N1.346 | +0.043 | 0.93 | 0.85 | 0.62 / -0.04 / 0.11 | +0.29 | `'ment'`, `'ive'`, `'ct'`, `' themselves'`, `' likes'` |

**`' It was so'`** → `' much'` 0.15, `' big'` 0.11, `' pretty'` 0.07

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N0.239 | +0.196 | 0.96 | 0.99 | 1.80 / 0.19 / 0.02 | +0.59 | `'ar'`, `' incredible'`, `'mer'`, `'and'`, `' brighter'` |
| N1.976 | +0.132 | 0.05 | 0.21 | -0.12 / 1.83 / 0.14 | -0.68 | `'gged'`, `' into'`, `' asleep'`, `' by'`, `'owed'` |
| N1.978 | +0.049 | 0.11 | 0.54 | 0.10 / 1.11 / 0.04 | -0.72 | `'ut'`, `'aut'`, `'av'`, `'bb'`, `'led'` |
| N1.552 | +0.046 | 0.09 | 0.89 | 0.44 / 1.50 / 0.05 | -0.53 | `'ted'`, `' compassionate'`, `' safe'`, `' okay'`, `' important'` |
| N0.849 | +0.044 | 0.05 | 0.64 | -0.00 / 0.64 / 0.03 | -0.37 | `'amed'`, `'ey'`, `'ze'`, `'ment'`, `'sting'` |

**`' on, Lily'`** → `' always'` 0.19, `' and'` 0.16, `' learned'` 0.11

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.791 | +0.057 | 0.13 | 0.33 | -0.05 / 0.64 / 0.01 | -0.45 | `'it'`, `' everywhere'`, `'.'`, `',"'`, `' asking'` |
| N1.644 | +0.054 | 0.98 | 0.95 | 1.50 / 0.00 / 0.04 | +0.27 | `' no'`, `'owed'`, `' happ'`, `"'t"`, `' The'` |
| N1.626 | +0.052 | 0.96 | 0.98 | 2.03 / 0.37 / -0.00 | +0.49 | `' it'`, `' that'`, `' waiting'`, `'ent'`, `' going'` |
| N0.573 | +0.041 | 0.92 | 0.95 | 1.25 / 0.44 / 0.02 | -0.01 | `'ide'`, `'itty'`, `' job'`, `'cod'`, `'uggled'` |
| N1.37 | +0.040 | 0.96 | 0.93 | 1.03 / 0.02 / 0.08 | +0.24 | `'�'`, `'icop'`, `' embar'`, `'�'`, `'�'` |

**`' outside in the'`** → `' sunshine'` 0.19, `' sun'` 0.18, `' park'` 0.16

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.314 | +0.308 | 0.93 | 1.00 | 3.32 / 1.10 / -0.02 | +0.56 | `' sun'`, `' sunshine'`, `' sunny'`, `' s'`, `' sea'` |
| N1.276 | +0.075 | 0.22 | 0.99 | 1.41 / 2.13 / -0.02 | -0.39 | `' window'`, `' yard'`, `' backyard'`, `' fence'`, `' garage'` |
| N1.274 | +0.057 | 0.93 | 0.99 | 2.23 / 0.65 / 0.02 | +0.45 | `' long'`, `' badly'`, `' tem'`, `' dreamed'`, `' resp'` |
| N1.802 | +0.053 | 0.86 | 0.98 | 1.32 / 0.55 / 0.02 | +0.26 | `' the'`, `' lots'`, `' a'`, `' such'`, `'ug'` |
| N0.833 | +0.047 | 0.96 | 0.97 | 0.78 / 0.15 / -0.02 | +0.07 | `' welcome'`, `' course'`, `' thinking'`, `' nowhere'`, `'ly'` |

**`' asked her mom'`** → `','` 0.28, `' if'` 0.28, `' for'` 0.13

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N1.304 | +0.101 | 0.95 | 0.95 | 1.54 / 0.01 / 0.03 | +0.30 | `','`, `',"'`, `' â'`, `' sister'`, `'ite'` |
| N1.693 | +0.040 | 0.97 | 0.96 | 1.66 / -0.05 / -0.00 | +0.44 | `' what'`, `'-'`, `'ow'`, `' name'`, `'ast'` |
| N0.683 | +0.037 | 0.99 | 0.99 | 1.84 / 0.43 / 0.01 | +0.37 | `'ily'`, `'�'`, `'zy'`, `'�'`, `'cil'` |
| N1.353 | +0.036 | 0.98 | 1.00 | 2.22 / 0.28 / 0.02 | +0.04 | `' much'`, `'own'`, `' bad'`, `' heard'`, `' rain'` |
| N1.165 | +0.034 | 0.21 | 0.21 | -0.10 / 0.72 / 0.31 | -0.55 | `' and'`, `' forgive'`, `' call'`, `' learn'`, `' whisp'` |

**`' it was very'`** → `' pretty'` 0.08, `' cold'` 0.07, `' hot'` 0.05

| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |
|---|---:|---:|---:|---|---:|---|
| N0.239 | +0.139 | 0.96 | 0.99 | 1.82 / 0.19 / 0.02 | +0.65 | `'ar'`, `' incredible'`, `'mer'`, `'and'`, `' brighter'` |
| N1.976 | +0.087 | 0.06 | 0.26 | -0.10 / 1.93 / 0.14 | -0.72 | `'gged'`, `' into'`, `' asleep'`, `' by'`, `'owed'` |
| N1.870 | +0.050 | 0.95 | 0.96 | 1.59 / 0.06 / 0.01 | +0.85 | `' so'`, `'y'`, `' lot'`, `' night'`, `' snow'` |
| N1.978 | +0.035 | 0.07 | 0.37 | -0.03 / 1.13 / 0.04 | -0.76 | `'ut'`, `'aut'`, `'av'`, `'bb'`, `'led'` |
| N0.584 | +0.027 | 0.94 | 0.97 | 0.66 / 0.03 / -0.05 | +0.28 | `' sunny'`, `'ile'`, `'ement'`, `' dangerous'`, `'my'` |

## Neuron reuse across contexts

Neurons in the top-10 of more than one context (how many contexts, which).

| neuron | contexts | which |
|---|---:|---|
| N0.315 | 4 | `'Tom and'`, `' Timmy.'`, `' Lily. She'`, `' on, Lily'` |
| N0.134 | 3 | `' big,'`, `' heard a'`, `' was the'` |
| N0.384 | 2 | `' Timmy.'`, `' Lily. She'` |
| N0.504 | 2 | `' was time'`, `' it was very'` |
| N1.165 | 2 | `' are you'`, `' asked her mom'` |
| N1.791 | 2 | `' asked, "'`, `' on, Lily'` |
| N0.683 | 2 | `' asked, "'`, `' asked her mom'` |
| N0.239 | 2 | `' It was so'`, `' it was very'` |
| N1.976 | 2 | `' It was so'`, `' it was very'` |
| N1.978 | 2 | `' It was so'`, `' it was very'` |
| N0.849 | 2 | `' It was so'`, `' it was very'` |
| N1.870 | 2 | `' It was so'`, `' it was very'` |

## What the top neurons fire on (random val text)

Top-5 activations of each context's best neuron over all positions of the random windows (the bracketed token is where it fires).

- **N0.134** (top for `' big,'`): `'ation, Mia chose a[ bright]'` 5.15; `'\n"Is this[ a]'` 5.02; `' revealing an[ incredible]'` 4.84; `' \n\nSuddenly, a[ brave]'` 4.44; `' star fell and chose a[ whole]'` 4.41
- **N1.715** (top for `'Tom and'`): `' lucky!"\n\nTom[ and]'` 3.20; `' kids.\n\nTom[ and]'` 3.09; `'. "We are Tom[ and]'` 2.97; `' said.\n\nTom[ and]'` 2.90; `'. It decided that Ben[ and]'` 2.84
- **N1.470** (top for `' heard a'`): `'\nSuddenly, Sally heard[ a]'` 4.56; `'Just then, he heard[ a]'` 4.50; `'\n\nThen they heard[ a]'` 4.16; `'by, he heard a[ gentle]'` 4.16; `', the little girl heard[ a]'` 4.10
- **N1.1019** (top for `' Timmy.'`): `' looking. Jack ran over[ to]'` 3.96; `', who took him away[.]'` 3.74; `' buy the rainbow. He[ gave]'` 3.60; `'. \n\nWhen Jack[ thanked]'` 3.56; `' that he was the boss[.]'` 3.39
- **N1.534** (top for `' put it'`): `'ron. She put[ it]'` 3.34; `'. When she put the[ coin]'` 3.17; `' smile. They put their[ mug]'` 3.06; `' loved the picture and put[ it]'` 3.04; `' new. He threw the[ cube]'` 3.03
- **N1.6** (top for `' was time'`): `' seemed like a magical spell[ that]'` 4.44; `' make you happy, even[ if]'` 4.32; `' okay but warned her that[ if]'` 4.10; `' can be dangerous, even[ if]'` 4.01; `' the story is that even[ if]'` 3.84
- **N1.220** (top for `' are you'`): `' and smiled. They decided[ to]'` 6.96; `' swing now. You need[ to]'` 6.72; `' years old and she wanted[ to]'` 6.69; `' bored, so he decided[ to]'` 6.63; `' a lion. They decided[ to]'` 6.61
- **N0.5** (top for `' was the'`): `' loud voice. It was[ the]'` 3.38; `" dark dog. You're[ the]"` 3.38; `' He knew it was not[ their]'` 3.30; `'. She knew it was[ the]'` 3.30; `' was reading. It was[ the]'` 3.23
- **N1.697** (top for `' moral of the'`): `' \n\nThe moral of[ the]'` 3.19; `'You are a baby,[ you]'` 3.16; `'\n\nThe moral of[ the]'` 3.15; `'"Shh,[ sh]'` 3.11; `', doggy,[ you]'` 3.01
- **N1.144** (top for `' asked, "'`): `' scared and asked her fish[y]'` 3.29; `' went to the hospital for[ a]'` 3.20; `' fisherman asked with[ a]'` 3.00; `' They wanted the 3 year[ old]'` 2.92; `' Do you want to play[ a]'` 2.86
- **N0.315** (top for `' Lily. She'`): `' They clap fast and slow[.]'` 6.98; `'. They are happy.[<|endoftext|>]'` 6.94; `'.\n\nAnna and[ Ben]'` 6.93; `' cries and chases[ Tom]'` 6.89; `' and toast for themselves.[ They]'` 6.73
- **N0.239** (top for `' It was so'`): `' and tomato juice that it[ was]'` 3.88; `' too. It thinks it[ is]'` 3.84; `' too. She thinks it[ is]'` 3.75; `' the rocket to make it[ go]'` 3.46; `' of our house. It[ is]'` 3.46
- **N1.791** (top for `' on, Lily'`): `', so she asked her[ friend]'` 3.24; `'"I know," said[ Timmy]'` 3.02; `"avid's brother,[ Tommy]"` 2.98; `"'t find it anywhere.[ Lily]"` 2.91; `'\n\n"No,[ Anna]'` 2.77
- **N1.314** (top for `' outside in the'`): `'Lily loved to play in[ the]'` 4.25; `' park. It was a[ sunny]'` 3.76; `'. She loved to explore[ the]'` 3.30; `' eat carrots and play in[ the]'` 3.29; `' He was excited to feel[ the]'` 3.19
- **N1.304** (top for `' asked her mom'`): `' mint noticed her and[ said]'` 5.11; `' a man came over and[ said]'` 5.04; `' came into her room and[ said]'` 4.81; `'The shopkeeper smiled and[ said]'` 4.75; `' a brave knight appeared and[ said]'` 4.70
- **N0.239** (top for `' it was very'`): `' and tomato juice that it[ was]'` 3.88; `' too. It thinks it[ is]'` 3.84; `' too. She thinks it[ is]'` 3.75; `' the rocket to make it[ go]'` 3.46; `' of our house. It[ is]'` 3.46

## Over training

![checkpoints](checkpoints.png)

Each checkpoint ranks its own neurons. Gap and removed are means over contexts (nats).

| step | gap | removed by top-10 | median best AUROC |
|---:|---:|---:|---:|
| 0 | 0.00 | 0.00 | 0.73 |
| 50 | 0.00 | 0.00 | 0.75 |
| 100 | 0.01 | 0.02 | 0.75 |
| 200 | 0.10 | 0.06 | 0.76 |
| 300 | 0.57 | 0.18 | 0.75 |
| 500 | 1.86 | 0.57 | 0.96 |
| 750 | 4.54 | 1.09 | 0.99 |
| 1000 | 5.00 | 1.15 | 0.99 |
| 1500 | 5.69 | 1.08 | 0.99 |
| 2000 | 5.75 | 1.06 | 1.00 |
| 3000 | 5.94 | 0.92 | 1.00 |
| 5000 | 6.02 | 1.08 | 1.00 |
