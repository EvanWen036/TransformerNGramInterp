"""Transformer-vs-n-gram analysis over a training run.

    uv run python -m ngramtf.analyze --run l2_d256

Writes results/<run>/ :
    REPORT.md                 everything below, in one place
    training_curve.{json,png} KL(transformer || n-gram), top-1 agreement and CE per checkpoint
    comparison.json           final-checkpoint metrics per n-gram order
    kl_by_context_freq.png    KL vs. how often the n-gram context occurred in training
    best_order.png            which order best explains the transformer, per position
    top_contexts.md           contexts where the transformer is most / least n-gram-like
    generations.md            stories from a shared prefix: transformer vs. 2/3/4-gram
    positions_final.npz       per-position arrays for the final checkpoint (for your own analysis)

All metrics use the same val positions for every model: random length-n_ctx windows,
scoring only positions where every n-gram order has a full context.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm

from .common import CKPT_DIR, DATA_DIR, EOS, RESULTS_DIR, get_device, load_tokenizer, load_tokens
from .model import load_checkpoint, sample
from .ngram import KneserNeyLM, NGramCounts, encode

# categorical slots from the reference palette (validated, fixed order), keyed by n-gram order
ORDER_COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600", 5: "#ee7fac"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
PREFIXES = [
    "Once upon a time, there was a little",
    "Tom and his dog went to the park. They",
    "Lily found a shiny red ball under her bed. She",
]


# ----------------------------------------------------------------------------- helpers


def list_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    ckpts = [(int(m.group(1)), p) for p in run_dir.glob("step_*.pt") if (m := re.match(r"step_(\d+)\.pt", p.name))]
    final = run_dir / "final.pt"
    if final.exists():
        ckpts.append((int(torch.load(final, map_location="cpu", weights_only=False)["step"]), final))
    return sorted(ckpts)


def contexts_for(x: np.ndarray, n: int, first: int) -> np.ndarray:
    """Rows = context (last n-1 tokens) used to predict x[t+1], for t = first..len(x)-1."""
    T = len(x)
    if n == 1:
        return np.zeros((T - first, 0), np.int64)
    return sliding_window_view(x, n - 1)[first - n + 2 : T - n + 2]


def show(tok, ids) -> str:
    """Readable, markdown-table-safe rendering of a token sequence."""
    s = tok.decode(list(ids)).replace("\n", "\\n").replace("|", "\\|").replace(EOS, "⟨eos⟩")
    return f"`` {s} ``" if "`" in s else f"`{s}`"


def setup_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)


def label_line_end(ax, x, y, text, color):
    """Mark a line's end; the text is placed later by draw_end_labels (which avoids collisions)."""
    ax.plot([x], [y], "o", ms=4, color=color)
    if not hasattr(ax, "_end_labels"):
        ax._end_labels = []
    ax._end_labels.append((x, y, text))


def draw_end_labels(ax, min_gap_frac=0.035):
    items = sorted(getattr(ax, "_end_labels", []), key=lambda t: t[1])
    lo, hi = ax.get_ylim()
    gap = min_gap_frac * (hi - lo)
    placed = []
    for x, y, text in items:
        ty = max(y, placed[-1] + gap) if placed else y
        placed.append(ty)
        ax.text(x * 1.15, ty, text, va="center", fontsize=9, color=TEXT, clip_on=False)  # log x: 1.15 = nudge right


# ----------------------------------------------------------------------------- main pass


def run_pass(ckpts, lms, counts, val, n_ctx, n_windows, batch_windows, device, seed):
    """One pass over the val windows, evaluating every checkpoint against every n-gram order."""
    orders = sorted(lms)
    max_order = max(orders)
    first = max(max_order - 2, 0)
    models = [load_checkpoint(p, device=device, with_tokenizer=False)[0] for _, p in ckpts]
    C = len(models)

    sums = {"kl": np.zeros((C, len(orders))), "agree": np.zeros((C, len(orders))), "ce": np.zeros(C)}
    ng_ce_sum = np.zeros(len(orders))
    n_pos = 0
    final = {k: [] for k in ["tf_lp", "tf_top_ids", "tf_top_p"]
             + [f"{m}_{n}" for n in orders for m in ("kl", "ng_lp", "ctx_key", "ctx_count")]}

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(val) - n_ctx - 1, size=n_windows)
    for b in tqdm(range(0, n_windows, batch_windows), desc="windows"):
        wins = np.stack([np.asarray(val[s : s + n_ctx + 1], dtype=np.int64) for s in starts[b : b + batch_windows]])
        X, Y = wins[:, :-1], wins[:, 1:]
        tgt = Y[:, first:].reshape(-1)
        P = len(tgt)
        rows = np.arange(P)

        ng_logp = {}
        for n in orders:
            ctx = np.concatenate([contexts_for(x, n, first) for x in X])
            ng_logp[n] = np.log(np.maximum(lms[n].next_token_dist(ctx), 1e-300))
            ng_ce_sum[orders.index(n)] -= ng_logp[n][rows, tgt].sum()
            if n > 1:
                final[f"ctx_key_{n}"].append(encode(ctx, counts.vocab_size))
                final[f"ctx_count_{n}"].append(counts.count_keys(final[f"ctx_key_{n}"][-1], n - 1))
            else:
                final[f"ctx_key_{n}"].append(np.zeros(P, np.int64))
                final[f"ctx_count_{n}"].append(np.full(P, counts.counts[0].sum()))
            final[f"ng_lp_{n}"].append(ng_logp[n][rows, tgt])
        ng_argmax = {n: ng_logp[n].argmax(-1) for n in orders}

        Xt = torch.from_numpy(X).to(device)
        for c, model in enumerate(models):
            with torch.no_grad():
                logits = model(Xt)[:, first:].reshape(P, -1)
                tf_logp = torch.log_softmax(logits.float().cpu().double(), -1).numpy()
            tf_p = np.exp(tf_logp)
            sums["ce"][c] -= tf_logp[rows, tgt].sum()
            tf_argmax = tf_logp.argmax(-1)
            for i, n in enumerate(orders):
                kl = (tf_p * (tf_logp - ng_logp[n])).sum(-1)
                sums["kl"][c, i] += kl.sum()
                sums["agree"][c, i] += (tf_argmax == ng_argmax[n]).sum()
                if c == C - 1:
                    final[f"kl_{n}"].append(kl)
            if c == C - 1:
                final["tf_lp"].append(tf_logp[rows, tgt])
                top = np.argsort(-tf_logp, -1)[:, :5]
                final["tf_top_ids"].append(top)
                final["tf_top_p"].append(np.take_along_axis(tf_p, top, -1))
        n_pos += P

    curve = {
        "steps": [s for s, _ in ckpts],
        "orders": orders,
        "kl": (sums["kl"] / n_pos).tolist(),
        "top1_agree": (sums["agree"] / n_pos).tolist(),
        "tf_ce": (sums["ce"] / n_pos).tolist(),
        "ngram_ce": dict(zip(map(str, orders), (ng_ce_sum / n_pos).tolist())),
        "positions": n_pos,
    }
    return curve, {k: np.concatenate(v) for k, v in final.items()}


# ----------------------------------------------------------------------------- outputs


def plot_training_curve(curve, out: Path):
    import matplotlib.pyplot as plt

    steps = np.array(curve["steps"])
    x = np.maximum(steps, 1)  # log axis; step 0 (init) drawn at 1
    orders = curve["orders"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    setup_axes(ax, "KL(transformer ‖ n-gram) over training", "training step (log)", "mean KL (nats)")
    for i, n in enumerate(orders):
        y = np.array(curve["kl"])[:, i]
        ax.plot(x, y, color=ORDER_COLORS[n], lw=2, label=f"{n}-gram")
        label_line_end(ax, x[-1], y[-1], f"{n}-gram", ORDER_COLORS[n])

    ax = axes[1]
    setup_axes(ax, "Top-1 agreement with n-gram", "training step (log)", "fraction of positions")
    for i, n in enumerate(orders):
        y = np.array(curve["top1_agree"])[:, i]
        ax.plot(x, y, color=ORDER_COLORS[n], lw=2, label=f"{n}-gram")
        label_line_end(ax, x[-1], y[-1], f"{n}-gram", ORDER_COLORS[n])
    ax.set_ylim(0, 1)

    ax = axes[2]
    setup_axes(ax, "Val cross-entropy", "training step (log)", "nats / token")
    ax.plot(x, curve["tf_ce"], color=TEXT, lw=2, label="transformer")
    label_line_end(ax, x[-1], curve["tf_ce"][-1], "transformer", TEXT)
    for n in orders:
        ce = curve["ngram_ce"][str(n)]
        ax.axhline(ce, color=ORDER_COLORS[n], lw=1.5, ls="--", label=f"{n}-gram KN")
    ax.set_ylim(top=min(max(curve["tf_ce"]), 9))

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(right=x[-1] * 3)
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
        draw_end_labels(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_kl_by_freq(pos, orders, out: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    setup_axes(ax, "KL vs. how often the n-gram context appeared in training",
               "times the (n−1)-token context appeared in training (log bins)", "mean KL(transformer ‖ n-gram)")
    edges = np.array([0, 1, 10, 100, 1_000, 10_000, 100_000, np.inf])
    labels = ["0", "1–9", "10–99", "100–999", "1k–10k", "10k–100k", "100k+"]
    xs = np.arange(len(labels))
    for n in orders:
        if n == 1:
            continue
        cnt, kl = pos[f"ctx_count_{n}"], pos[f"kl_{n}"]
        b = np.digitize(cnt, edges[1:])
        means = np.array([kl[b == i].mean() if (b == i).sum() >= 50 else np.nan for i in range(len(labels))])
        ax.plot(xs, means, color=ORDER_COLORS[n], lw=2, marker="o", ms=5, label=f"{n}-gram")
    ax.set_xticks(xs, labels)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_best_order(pos, orders, out: Path):
    import matplotlib.pyplot as plt

    kl = np.stack([pos[f"kl_{n}"] for n in orders], 1)
    frac = np.bincount(kl.argmin(1), minlength=len(orders)) / len(kl)
    fig, ax = plt.subplots(figsize=(6, 4))
    setup_axes(ax, "Which n-gram order is closest to the transformer?", "n-gram order",
               "fraction of positions (lowest KL)")
    bars = ax.bar([f"{n}-gram" for n in orders], frac, color=[ORDER_COLORS[n] for n in orders], width=0.6,
                  edgecolor="white", linewidth=2)
    for b, f in zip(bars, frac):
        ax.annotate(f"{f:.0%}", (b.get_x() + b.get_width() / 2, f), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9, color=TEXT)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return dict(zip(map(str, orders), frac.tolist()))


def top_contexts(pos, lms, tok, orders, min_occ: int, k: int, min_entropy: float = 1.0) -> str:
    """Contexts (n-1 tokens) ranked by mean KL(transformer || n-gram) over their val occurrences."""
    V = next(iter(lms.values())).V
    lines = [
        "# Where the transformer is most / least n-gram-like\n",
        "Each row is a context: the n−1 tokens an n-gram model conditions on. The score is the mean "
        "KL(transformer ‖ n-gram) over every val occurrence of that context, so a low score means that, "
        f"whatever longer context the transformer saw, it predicted close to the n-gram table. Only contexts "
        f"with ≥ {min_occ} occurrences are ranked. *Transformer top-3* averages the transformer's top-5 "
        "probabilities across occurrences. *n-gram entropy* (nats) shows how spread out the n-gram's "
        "prediction is: near 0 means a near-certain next token.\n",
    ]
    for n in orders:
        if n == 1:
            continue
        keys, kl = pos[f"ctx_key_{n}"], pos[f"kl_{n}"]
        uk, inv, occ = np.unique(keys, return_inverse=True, return_counts=True)
        mean_kl = np.bincount(inv, weights=kl) / occ
        ok = np.nonzero(occ >= min_occ)[0]
        order = ok[np.argsort(mean_kl[ok])]

        def avg_tf_top(ctx_idx):
            sel = inv == ctx_idx
            acc = np.zeros(V)
            np.add.at(acc, pos["tf_top_ids"][sel].ravel(), pos["tf_top_p"][sel].ravel())
            acc /= sel.sum()
            top = np.argsort(-acc)[:3]
            return ", ".join(f"{show(tok, [t])} {acc[t]:.2f}" for t in top)

        def ctx_tokens(i):
            return [int((uk[i] // V ** (n - 2 - j)) % V) for j in range(n - 1)]

        def ng_top(ctx):
            p = lms[n].next_token_dist(np.array([ctx]))[0]
            top = np.argsort(-p)[:3]
            return ", ".join(f"{show(tok, [t])} {p[t]:.2f}" for t in top)

        # n-gram entropy per ranked context: low-KL contexts are mostly near-deterministic
        # (e.g. " couldn" -> "'t"), so also rank among contexts with a genuinely spread-out distribution
        P_ok = lms[n].next_token_dist(np.array([ctx_tokens(i) for i in order]))
        ent = -(P_ok * np.log(np.maximum(P_ok, 1e-300))).sum(1)
        uncertain = order[ent >= min_entropy]
        ent_of = dict(zip(order.tolist(), ent.tolist()))

        def table(idxs, title):
            out = [f"### {title}\n",
                   "| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |",
                   "|---|---:|---:|---:|---|---|"]
            for i in idxs:
                ctx = ctx_tokens(i)
                out.append(f"| {show(tok, ctx)} | {occ[i]} | {mean_kl[i]:.3f} | {ent_of[i]:.2f} "
                           f"| {ng_top(ctx)} | {avg_tf_top(i)} |")
            return "\n".join(out) + "\n"

        lines.append(f"\n## {n}-grams ({len(ok):,} contexts with ≥ {min_occ} occurrences)\n")
        lines.append(table(order[:k], "Most n-gram-like (lowest KL)"))
        lines.append(table(uncertain[:k], f"Most n-gram-like among uncertain contexts "
                                          f"(n-gram entropy ≥ {min_entropy:g} nats; {len(uncertain)} contexts)"))
        lines.append(table(order[::-1][:k], "Least n-gram-like (highest KL)"))
    return "\n".join(lines)


def generations(final_ckpt: Path, lms, tok, device, n_samples: int, seed: int) -> str:
    model, _, _ = load_checkpoint(final_ckpt, device=device)
    bos, eos = tok.bos_token_id, tok.eos_token_id
    lines = ["# Generations from a shared prefix\n",
             "All models sample with temperature 1.0 and top-k 50, up to 150 new tokens or ⟨eos⟩. "
             "N-gram models are interpolated Kneser-Ney.\n"]
    for prefix in PREFIXES:
        lines.append(f"\n## Prefix: “{prefix}”\n")
        ids = [bos] + tok.encode(prefix, add_special_tokens=False)
        for s in range(n_samples):
            lines.append(f"\n### Sample {s + 1}\n")
            torch.manual_seed(seed + s)
            text = sample(model, tok, prefix, max_new_tokens=150, top_k=50)
            lines.append(f"**Transformer:** {prefix}**{text[len(prefix):]}**\n")
            for n, lm in sorted(lms.items()):
                if n == 1:
                    continue
                out = lm.sample(ids, max_new_tokens=150, top_k=50, stop_token=eos,
                                rng=np.random.default_rng(seed + s))
                text = tok.decode(out[1:])
                lines.append(f"**{n}-gram:** {prefix}**{text[len(prefix):]}**\n")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="checkpoints/<run>")
    p.add_argument("--counts", default=str(DATA_DIR / "ngram_counts.npz"))
    p.add_argument("--orders", default=None, help="comma-separated n-gram orders (default: all in counts)")
    p.add_argument("--n_windows", type=int, default=512)
    p.add_argument("--batch_windows", type=int, default=8)
    p.add_argument("--min_occ", type=int, default=30, help="min val occurrences for a ranked context")
    p.add_argument("--top_k_contexts", type=int, default=20)
    p.add_argument("--n_samples", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = get_device(args.device)
    out_dir = RESULTS_DIR / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()

    print("Loading n-gram counts...")
    counts = NGramCounts.load(args.counts)
    orders = [int(o) for o in args.orders.split(",")] if args.orders else list(range(1, counts.max_order + 1))
    lms = {n: KneserNeyLM(counts, n) for n in orders}

    ckpts = list_checkpoints(CKPT_DIR / args.run)
    print(f"{len(ckpts)} checkpoints: steps {[s for s, _ in ckpts]}")
    n_ctx = load_checkpoint(ckpts[-1][1], with_tokenizer=False)[1].n_ctx
    curve, pos = run_pass(ckpts, lms, counts, load_tokens("val"), n_ctx, args.n_windows,
                          args.batch_windows, device, args.seed)

    (out_dir / "training_curve.json").write_text(json.dumps(curve, indent=2))
    np.savez_compressed(out_dir / "positions_final.npz", **pos)
    plot_training_curve(curve, out_dir / "training_curve.png")
    plot_kl_by_freq(pos, orders, out_dir / "kl_by_context_freq.png")
    best = plot_best_order(pos, orders, out_dir / "best_order.png")

    comparison = {"step": curve["steps"][-1], "positions": curve["positions"],
                  "transformer_ce": curve["tf_ce"][-1], "ngram": {}}
    for i, n in enumerate(orders):
        comparison["ngram"][n] = {
            "ce": curve["ngram_ce"][str(n)], "kl_tf_ng": curve["kl"][-1][i],
            "median_kl": float(np.median(pos[f"kl_{n}"])), "top1_agree": curve["top1_agree"][-1][i],
            "frac_best_match": best[str(n)],
            "frac_ctx_unseen": float((pos[f"ctx_count_{n}"] == 0).mean()),
        }
    (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))

    print("Ranking contexts...")
    (out_dir / "top_contexts.md").write_text(top_contexts(pos, lms, tok, orders, args.min_occ, args.top_k_contexts))
    print("Generating stories...")
    (out_dir / "generations.md").write_text(generations(ckpts[-1][1], lms, tok, device, args.n_samples, args.seed))

    rows = "\n".join(
        f"| {n}-gram KN | {c['ce']:.3f} | {c['kl_tf_ng']:.3f} | {c['median_kl']:.3f} | {c['top1_agree']:.1%} "
        f"| {c['frac_best_match']:.1%} | {c['frac_ctx_unseen']:.1%} |" for n, c in comparison["ngram"].items())
    (out_dir / "REPORT.md").write_text(f"""# Transformer vs. n-gram: `{args.run}`

Evaluated on {curve['positions']:,} validation positions ({args.n_windows} random windows of {n_ctx} tokens),
with the same positions used for every model.

## Final checkpoint (step {comparison['step']:,})

Transformer val cross-entropy: **{comparison['transformer_ce']:.3f} nats/token**
(perplexity {np.exp(comparison['transformer_ce']):.2f}).

| model | val CE | mean KL(tf ‖ ng) | median KL | top-1 agree | closest order | context unseen in train |
|---|---:|---:|---:|---:|---:|---:|
{rows}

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
""")
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
