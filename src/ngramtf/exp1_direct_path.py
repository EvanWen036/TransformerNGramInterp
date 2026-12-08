"""Experiment 1: does the direct path (W_E -> ln_final -> W_U) implement the bigram?

    uv run python -m ngramtf.exp1_direct_path

Part A (correlational): build the 4096 x 4096 direct-path logit table and compare each row
with the KN bigram for that context token, for every checkpoint.
Part B (causal): mean-ablate attention + MLP outputs so only the direct path is left, then
add back one component at a time, and measure KL to each n-gram order.

Writes results/l2_d256/exp1/ (REPORT.md, results.json, direct_path.png).
"""
import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import TEXT2, draw_end_labels, label_line_end, list_checkpoints, setup_axes
from .common import RESULTS_DIR
from .interp import (RUN_DIR, ablate, kl_to_ngram, load_counts, load_model, load_ngrams,
                     mean_acts, ngram_logprobs, val_windows)

OUT = RESULTS_DIR / "l2_d256" / "exp1"
BLUE = "#257de0"
COMPONENTS = ["blocks.0.hook_attn_out", "blocks.0.hook_mlp_out",
              "blocks.1.hook_attn_out", "blocks.1.hook_mlp_out"]
SHORT = {"blocks.0.hook_attn_out": "attn 0", "blocks.0.hook_mlp_out": "MLP 0",
         "blocks.1.hook_attn_out": "attn 1", "blocks.1.hook_mlp_out": "MLP 1"}


# ----------------------------------------------------------------------------- part A


@torch.no_grad()
def direct_path_logits(model):
    """[V, V]: row t = logits from embedding token t and going straight to the unembed.

    Only W_E goes in (no positional embedding), and ln_final normalises it on its own,
    which is an approximation: in the real model it normalises the whole residual stream.
    """
    x = model.W_E[:, None, :]  # ln_final wants [batch, pos, d_model]
    return model.unembed(model.ln_final(x))[:, 0]


def spearman_rows(a, b):
    """Spearman correlation between matching rows of a and b."""
    ra = a.argsort(-1).argsort(-1).float()
    rb = b.argsort(-1).argsort(-1).float()
    ra = ra - ra.mean(-1, keepdim=True)
    rb = rb - rb.mean(-1, keepdim=True)
    return (ra * rb).sum(-1) / (ra.norm(dim=-1) * rb.norm(dim=-1))


def compare_to_bigram(logits, bigram_logp, weights):
    """Per-row Spearman, KL(softmax(row) || bigram) and top-1 agreement, averaged with `weights`."""
    logp = torch.log_softmax(logits, -1)
    rho = spearman_rows(logits, bigram_logp)
    kl = (logp.exp() * (logp - bigram_logp)).sum(-1)
    agree = (logits.argmax(-1) == bigram_logp.argmax(-1)).float()
    return {"spearman": float(rho @ weights), "kl": float(kl @ weights), "top1_agree": float(agree @ weights),
            "spearman_unweighted": float(rho.mean())}


def part_a(counts, lm2):
    V = counts.vocab_size
    bigram_logp = torch.from_numpy(np.log(lm2.next_token_dist(np.arange(V)[:, None]))).float()

    # weight each context token by how often it shows up in training, so rare junk tokens don't dominate
    weights = np.zeros(V)
    weights[counts.keys[0]] = counts.counts[0]
    weights = torch.from_numpy(weights / weights.sum()).float()

    rows = []
    for step, path in list_checkpoints(RUN_DIR):
        r = compare_to_bigram(direct_path_logits(load_model(path)), bigram_logp, weights)
        rows.append({"step": step, **r})
        print(f"step {step:5d}: spearman {r['spearman']:.3f} | KL {r['kl']:.3f} | top-1 agree {r['top1_agree']:.3f}")
    return rows


# ----------------------------------------------------------------------------- part B


def part_b(lms):
    model = load_model()
    windows = val_windows()
    ng_logp = ngram_logprobs(lms, windows)
    means = mean_acts(model, val_windows(seed=1), COMPONENTS)

    configs = {"full model": [], "direct path only": COMPONENTS}
    for c in COMPONENTS:
        configs[f"direct path + {SHORT[c]}"] = [x for x in COMPONENTS if x != c]
    for c in COMPONENTS:
        configs[f"full model - {SHORT[c]}"] = [c]

    rows = []
    for name, ablated in configs.items():
        res = kl_to_ngram(model, windows, ng_logp, hooks=ablate(means, ablated))
        row = {"config": name, "ce": float(res["ce"].mean()),
               **{f"kl_{n}": float(kl.mean()) for n, kl in res["kl"].items()}}
        rows.append(row)
        print(f"{name:24s} CE {row['ce']:.3f} | " + " | ".join(f"KL{n} {row[f'kl_{n}']:.3f}" for n in lms))
    return rows, len(res["ce"])


# ----------------------------------------------------------------------------- outputs


def plot(rows_a, full_model_kl2, out):
    steps = [r["step"] for r in rows_a]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(steps, [r["spearman"] for r in rows_a], color=BLUE, lw=2, marker="o", ms=4)
    setup_axes(ax1, "Direct path vs. bigram: rank correlation", "training step", "Spearman (freq-weighted)")
    ax1.set_xscale("log")

    ax2.plot(steps, [r["kl"] for r in rows_a], color=BLUE, lw=2)
    ax2.plot(steps, full_model_kl2, color=TEXT2, lw=2)
    label_line_end(ax2, steps[-1], rows_a[-1]["kl"], "direct path", BLUE)
    label_line_end(ax2, steps[-1], full_model_kl2[-1], "full model", TEXT2)
    setup_axes(ax2, "KL to the bigram (nats)", "training step", "KL(model ‖ bigram)")
    ax2.set_xscale("log")
    ax2.set_ylim(bottom=0)
    draw_end_labels(ax2)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_report(rows_a, rows_b, n_pos, orders, out):
    table_a = "\n".join(f"| {r['step']} | {r['spearman']:.3f} | {r['spearman_unweighted']:.3f} | {r['kl']:.3f} "
                        f"| {r['top1_agree']:.1%} |" for r in rows_a)
    head_b = " | ".join(f"KL to {n}-gram" for n in orders)
    table_b = "\n".join(f"| {r['config']} | {r['ce']:.3f} | " + " | ".join(f"{r[f'kl_{n}']:.3f}" for n in orders) + " |"
                        for r in rows_b)
    out.write_text(f"""# Experiment 1: the direct path and the bigram

## A. Direct-path logit table vs. KN bigram, over training

Row t of the table = `W_U(ln_final(W_E[t]))`, the logits you get from token t with both blocks
skipped. Each row is compared with the KN bigram's log-probs for context t. Averages are weighted
by how often t appears in training (unweighted Spearman also shown).

![direct path](direct_path.png)

| step | Spearman | Spearman (unweighted) | KL(direct ‖ bigram) | top-1 agree |
|---:|---:|---:|---:|---:|
{table_a}

The grey "full model" line in the plot is the whole model's KL to the bigram from `training_curve.json`
(computed on actual val positions, so it's not quite the same quantity, but it's the same units).

## B. Mean-ablating the blocks (final checkpoint)

{n_pos:,} val positions. Ablated components are replaced by their mean over separate val windows.
"direct path + X" = everything except X is ablated. "full model - X" = only X is ablated.

| config | CE | {head_b} |
|---|---:|{'---:|' * len(orders)}
{table_b}
""")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading n-gram counts...")
    counts = load_counts()
    lms = load_ngrams(counts)

    print("\nPart A: direct path vs. bigram over training")
    rows_a = part_a(counts, lms[2])

    print("\nPart B: mean ablations")
    rows_b, n_pos = part_b(lms)

    curve = json.loads((RESULTS_DIR / "l2_d256" / "training_curve.json").read_text())
    full_model_kl2 = [kl[curve["orders"].index(2)] for kl in curve["kl"]]
    assert curve["steps"] == [r["step"] for r in rows_a]

    plot(rows_a, full_model_kl2, OUT / "direct_path.png")
    write_report(rows_a, rows_b, n_pos, list(lms), OUT / "REPORT.md")
    (OUT / "results.json").write_text(json.dumps({"part_a": rows_a, "part_b": rows_b}, indent=2))
    print(f"\nDone -> {OUT}")


if __name__ == "__main__":
    main()
