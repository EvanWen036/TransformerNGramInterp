"""Experiment 3: are there MLP neurons for specific n-grams?

    uv run python -m ngramtf.exp3_ngram_neurons                 # everything
    uv run python -m ngramtf.exp3_ngram_neurons --stages main   # skip the checkpoint sweep

Design (see REPORT.md for the numbers):
  * Contexts. Frequent 2- and 3-token contexts in val where the extra (first) token changes the KN
    prediction a lot: KL(n-gram(context) || n-gram(suffix)) is large, e.g. " upon a" vs. " a".
  * Minimal contrast. For each context, positions where it occurs ("pos") vs. positions with the
    same suffix but a different first token ("hard negatives", e.g. " a" not after " upon").
    A neuron that only tracks the last token can't tell these apart; an n-gram neuron can.
    Every example is a 64-token val window ending at the position, so position is controlled.
  * Metric at a position: m = KL(model || n-gram(suffix)) - KL(model || n-gram(context))
    = E_model[log p_ctx - log p_suffix]. High when the model predicts like the longer context.
    gap = mean m at pos - mean m at hard negatives = the model's context-specific behaviour.
  * Ranking neurons. Attribution patching (gradient x (activation - hard-negative mean)) estimates,
    for each of the 2048 neurons, how much of the gap it carries, through every downstream path.
    AUROC (pos vs. hard negatives) and output-weight alignment are reported alongside.
  * Causal tests on the top-k neurons (k = 1, 3, 10, 30), each against random neurons from the
    same layers:
      necessity    set them to their hard-negative mean at pos: share of the gap removed
      sufficiency  add (pos mean - hard-negative mean) at hard negatives: share of the gap induced
      steering     same shift at random unrelated positions: does the context's continuation go up?
      dose         scale the context-specific part by 0..2x (at pos) / shift by 0..2x (at hard neg)
      specificity  same ablation at random positions: how much does the output change there?
  * Link to Experiment 2: how much of a top MLP0 neuron's context selectivity is left when the
    layer-0 context heads (L0H6, all of layer 0) are mean-ablated?
  * Over training: the gap and the share carried by each checkpoint's own top-10 neurons.

Writes results/l2_d256/exp3/ (REPORT.md, results.json, *.png). N-gram distributions for the candidate
contexts are cached in data/interp_cache/exp3_contexts/.
"""
import argparse
import json

import matplotlib
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import TEXT, TEXT2, list_checkpoints, setup_axes
from .common import EOS, RESULTS_DIR, load_tokenizer, load_tokens
from .interp import RUN_DIR, ablate_heads, cached_ngram_logprobs, load_model, mean_acts, val_windows, z_name
from .ngram import encode

OUT = RESULTS_DIR / "l2_d256" / "exp3"
L = 64              # window length; the context ends at the last position
MIN_COUNT = 100     # min val occurrences of the context and of its hard negatives
N_CAND = 400        # most frequent candidate contexts per length scored with the n-grams
N_PER_K = 8         # contexts kept per length (2-token -> 3-gram, 3-token -> 4-gram)
MIN_KL = 0.5        # min KL(n-gram(context) || n-gram(suffix)) for a context to be kept
N_SET = 256         # positions per set (pos, hard negatives)
N_SET_CKPT = 128    # positions per set in the checkpoint sweep
N_RAND = 512       # random val positions (specificity, steering, max-activating examples)
KS = (1, 3, 10, 30)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
N_CTRL = 5          # random neuron sets per k (their effects are ~0, so a few draws suffice)
D_MLP = 1024
POST = ("blocks.0.mlp.hook_post", "blocks.1.mlp.hook_post")
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b5b5b5"


def nname(g):
    return f"N{g // D_MLP}.{g % D_MLP}"


def to_json(x):
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return to_json(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ----------------------------------------------------------------------------- contexts and position sets


def candidate_contexts(val, tok, eos):
    """Frequent k-token contexts (k = 2, 3) with enough hard negatives, made of ordinary word tokens."""
    V = len(tok)
    ok_tok = np.array([t != eos and (s := tok.decode([t])).strip() != "" and "\n" not in s and s.isascii()
                       for t in range(V)])
    out = {}
    for k in (2, 3):
        uk, cnt = np.unique(encode(sliding_window_view(val, k), V), return_counts=True)
        sk, scnt = np.unique(encode(sliding_window_view(val, k - 1), V), return_counts=True)
        keep = cnt >= MIN_COUNT
        uk, cnt = uk[keep], cnt[keep]
        ctx = np.stack([(uk // V ** (k - 1 - i)) % V for i in range(k)], 1)
        hn = scnt[np.searchsorted(sk, encode(ctx[:, 1:], V))] - cnt
        keep = ok_tok[ctx].all(1) & (hn >= MIN_COUNT)
        ctx, cnt, hn = ctx[keep], cnt[keep], hn[keep]
        top = np.argsort(-cnt, kind="stable")[:N_CAND]
        out[k] = {"ctx": ctx[top], "count": cnt[top], "hn_count": hn[top]}
    return out


def select_contexts(cands, info, tok):
    """Per length, the contexts where the first token changes the n-gram prediction most (one per suffix)."""
    chosen = []
    for k in (2, 3):
        c = cands[k]
        lc, ll = info["extra"][f"k{k}_ctx"][k + 1], info["extra"][f"k{k}_low"][k]
        kl = (np.exp(lc) * (lc - ll)).sum(-1)
        seen = set()
        for i in np.argsort(-kl, kind="stable"):
            suf = tuple(c["ctx"][i, 1:])
            if kl[i] < MIN_KL or suf in seen:
                continue
            seen.add(suf)
            top_c, top_l = np.argsort(-lc[i])[:3], np.argsort(-ll[i])[:3]
            chosen.append({
                "tokens": c["ctx"][i].tolist(), "text": tok.decode(c["ctx"][i].tolist()),
                "suffix": tok.decode(c["ctx"][i, 1:].tolist()), "k": k, "order": k + 1,
                "count": int(c["count"][i]), "hn_count": int(c["hn_count"][i]), "ngram_kl": float(kl[i]),
                "top_next": [(tok.decode([int(v)]), float(np.exp(lc[i, v]))) for v in top_c],
                "suffix_top_next": [(tok.decode([int(v)]), float(np.exp(ll[i, v]))) for v in top_l],
                "lc": lc[i], "ll": ll[i]})
            if len(seen) == N_PER_K:
                break
    return chosen


def windows_at(val, p):
    return val[p[:, None] + np.arange(-L + 1, 1)], val[p + 1]


def build_sets(val, ctx, rng):
    """Windows ending where the context occurs (pos) / where its suffix follows another token (hard neg)."""
    k, n = len(ctx), len(val)
    suf = np.ones(n - k + 1, bool)
    for i in range(1, k):
        suf &= val[i : n - k + 1 + i] == ctx[i]
    first = val[: n - k + 1] == ctx[0]
    p = np.arange(n - k + 1) + k - 1
    ok = (p >= L - 1) & (p < n - 1)
    pick = lambda q: np.sort(rng.choice(q, min(N_SET, len(q)), replace=False))
    pos, hn = pick(p[suf & first & ok]), pick(p[suf & ~first & ok])
    (Xp, yp), (Xh, yh) = windows_at(val, pos), windows_at(val, hn)
    return {"Xp": Xp, "yp": yp, "Xh": Xh, "yh": yh}


# ----------------------------------------------------------------------------- model helpers


def last_logits(model, x, hooks=()):
    """Logits at the last position only: run the blocks (with hooks), then final LN + unembed on one
    position instead of all 64 (the unembed is most of the cost in this small model)."""
    resid = model.run_with_hooks(x, fwd_hooks=list(hooks), stop_at_layer=model.cfg.n_layers)
    return model.unembed(model.ln_final(resid[:, -1:]))[:, 0]


@torch.no_grad()
def forward_last(model, X, hooks_fn=None, acts=False, batch=128):
    """Log-probs at the last position [N, V] and (optionally) all 2048 neuron activations there [N, 2048]."""
    lps, A = [], []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i : i + batch])
        store = {}
        hk = list(hooks_fn(i, i + len(x))) if hooks_fn else []
        if acts:  # registered after any edit on the same hook point, so they record the edited values
            hk += [(POST[l], lambda a, hook, l=l: store.__setitem__(l, a[:, -1].clone())) for l in (0, 1)]
        lps.append(torch.log_softmax(last_logits(model, x, hk).float(), -1))
        if acts:
            A.append(torch.cat([store[0], store[1]], -1))
    return torch.cat(lps), (torch.cat(A) if acts else None)


def edit_fn(sel, base=None, alpha=0.0, shift=None):
    """Hooks setting neurons `sel` (global ids) at the last position to base + alpha*(cur - base) + shift.
    base / shift are full [2048] tensors (or None: keep current value / no shift)."""
    sel = np.asarray(sel, dtype=np.int64)
    hooks = []
    for l in (0, 1):
        g = sel[sel // D_MLP == l]
        if len(g) == 0:
            continue
        loc, gi = torch.from_numpy(g % D_MLP), torch.from_numpy(g)
        b = None if base is None else base[gi]
        s = None if shift is None else shift[gi]

        def hook(a, hook, loc=loc, b=b, s=s):
            new = a[:, -1, loc]
            if b is not None:
                new = b + alpha * (new - b)
            if s is not None:
                new = new + s
            a[:, -1, loc] = new
            return a
        hooks.append((POST[l], hook))
    return lambda i0, i1: hooks


def m_of(lp, d):
    """m = E_p[log p_ctx - log p_suffix] = KL(p || suffix n-gram) - KL(p || context n-gram), per row."""
    return (lp.exp() * d).sum(-1)


def auroc(a_pos, a_neg):
    """Per-column AUROC of a_pos vs. a_neg ([P, n], [Q, n])."""
    r = torch.cat([a_pos, a_neg]).argsort(0).argsort(0).double() + 1
    P, Q = len(a_pos), len(a_neg)
    return ((r[:P].sum(0) - P * (P + 1) / 2) / (P * Q)).float()


def attribution(model, X, d, base, batch=64):
    """Attribution patching: mean over X of (act - base) * d m / d act, for all 2048 neurons at the last
    position. Approximates how much m drops if each neuron alone is set to `base` (here: its
    hard-negative mean), counting every path from the neuron to the output."""
    tot = torch.zeros(2 * D_MLP, dtype=torch.float64)
    with torch.enable_grad():
        for i in range(0, len(X), batch):
            store = {}

            def h0(a, hook):
                a = a.detach().requires_grad_(True)
                store[0] = a
                return a

            def h1(a, hook):
                a.retain_grad()
                store[1] = a
                return a
            logits = last_logits(model, torch.from_numpy(X[i : i + batch]), [(POST[0], h0), (POST[1], h1)])
            m_of(torch.log_softmax(logits.float(), -1), d).sum().backward()
            for l in (0, 1):
                a, g = store[l][:, -1].detach(), store[l].grad[:, -1]
                tot[l * D_MLP : (l + 1) * D_MLP] += ((a - base[l * D_MLP : (l + 1) * D_MLP]) * g).sum(0).double()
    return (tot / len(X)).float()


def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ----------------------------------------------------------------------------- per-context analysis


def core(model, c, S):
    """Clean runs, gap, activation means, AUROC and attribution ranking for one context."""
    d = torch.from_numpy(c["lc"] - c["ll"]).float()
    lp_p, A_p = forward_last(model, S["Xp"], acts=True)
    lp_h, A_h = forward_last(model, S["Xh"], acts=True)
    m_p, m_h = m_of(lp_p, d), m_of(lp_h, d)
    hn_mean = A_h.mean(0)
    ap = attribution(model, S["Xp"], d, hn_mean)
    return {"d": d, "lp_p": lp_p, "lp_h": lp_h, "A_p": A_p, "A_h": A_h, "m_p": m_p.mean(), "m_h": m_h.mean(),
            "gap": float(m_p.mean() - m_h.mean()), "pos_mean": A_p.mean(0), "hn_mean": hn_mean,
            "auroc": auroc(A_p, A_h), "ap": ap, "rank": torch.argsort(-ap).numpy()}


def analyze_context(model, c, S, rand, A_rand, lp_rand, z_means, rng, tok):
    C = core(model, c, S)
    d, gap, rank = C["d"], C["gap"], C["rank"]
    delta = C["pos_mean"] - C["hn_mean"]

    def removed(sel):  # share of the gap removed by setting `sel` to the hard-negative mean at pos
        lp, _ = forward_last(model, S["Xp"], edit_fn(sel, base=C["hn_mean"]))
        return float((C["m_p"] - m_of(lp, d).mean()) / gap)

    def induced(sel, s=1.0):  # share of the gap created by adding the pos-vs-hard-neg shift at hard negatives
        lp, _ = forward_last(model, S["Xh"], edit_fn(sel, shift=s * delta))
        return float((m_of(lp, d).mean() - C["m_h"]) / gap)

    def random_like(sel):
        n0 = int((np.asarray(sel) < D_MLP).sum())
        pool0 = np.setdiff1d(np.arange(D_MLP), sel)
        pool1 = np.setdiff1d(np.arange(D_MLP, 2 * D_MLP), sel)
        return np.r_[rng.choice(pool0, n0, replace=False), rng.choice(pool1, len(sel) - n0, replace=False)]

    R = {"gap": gap, "m_pos": float(C["m_p"]), "m_hn": float(C["m_h"]), "by_k": {}}
    for k in KS:
        top = rank[:k]
        ctrl = [random_like(top) for _ in range(N_CTRL)]
        R["by_k"][k] = {"necessity": removed(top), "sufficiency": induced(top),
                        "necessity_random": [removed(s) for s in ctrl], "sufficiency_random": [induced(s) for s in ctrl],
                        "n_layer0": int((top < D_MLP).sum())}
    top10 = rank[:10]
    R["dose_pos"] = [float((m_of(forward_last(model, S["Xp"], edit_fn(top10, base=C["hn_mean"], alpha=a))[0], d).mean()
                            - C["m_h"]) / gap) for a in ALPHAS]
    R["dose_hn"] = [induced(top10, a) for a in ALPHAS]

    # specificity: the same ablation at random positions vs. at the context
    lp_abl_p, _ = forward_last(model, S["Xp"], edit_fn(top10, base=C["hn_mean"]))
    lp_abl_r, _ = forward_last(model, rand["X"], edit_fn(top10, base=C["hn_mean"]))
    kl = lambda a, b: float((a.exp() * (a - b)).sum(-1).mean())
    R["specificity"] = {"kl_change_at_context": kl(C["lp_p"], lp_abl_p), "kl_change_at_random": kl(lp_rand, lp_abl_r)}

    # steering at random positions: does the context's top continuation become more likely?
    lp_st, _ = forward_last(model, rand["X"], edit_fn(top10, shift=delta))
    v = int(np.argmax(c["lc"]))
    R["steer_random"] = {"token": c["top_next"][0][0], "p_before": float(lp_rand[:, v].exp().mean()),
                         "p_after": float(lp_st[:, v].exp().mean()), "dm": float((m_of(lp_st, d) - m_of(lp_rand, d)).mean())}

    # how concentrated is the attribution? (share of all positive attribution in the top k)
    pos_ap = C["ap"].clamp_min(0)
    R["ap_share"] = {k: float(pos_ap[rank[:k]].sum() / pos_ap.sum()) for k in (1, 3, 10, 30, 100, 300)}
    R["ap_total"] = float(C["ap"].sum())
    top30 = rank[:30]
    R["layer0_share_top30"] = float(pos_ap[top30[top30 < D_MLP]].sum() / max(pos_ap[top30].sum(), 1e-9))

    # link to exp2: context selectivity of the top-10 neurons with the layer-0 context heads ablated
    R["head_dependence"] = {}
    for name, heads in {"L0H6": [(0, 6)], "all L0 heads": [(0, h) for h in range(8)]}.items():
        fn = lambda i0, i1, heads=heads: ablate_heads(z_means, heads)
        _, Ap = forward_last(model, S["Xp"], fn, acts=True)
        _, Ah = forward_last(model, S["Xh"], fn, acts=True)
        dl = (Ap.mean(0) - Ah.mean(0))[top10]
        R["head_dependence"][name] = float((dl * delta[top10].sign()).sum() / delta[top10].abs().sum())

    W_U = model.W_U.detach()
    rel = torch.from_numpy((np.exp(c["lc"]) > 1e-3) | (np.exp(c["ll"]) > 1e-3))
    R["top_neurons"] = []
    for g in rank[:5]:
        u = model.W_out[g // D_MLP, g % D_MLP].detach() @ W_U
        R["top_neurons"].append({
            "neuron": nname(g), "attribution": float(C["ap"][g]), "auroc_hard": float(C["auroc"][g]),
            "auroc_random": float(auroc(C["A_p"][:, g : g + 1], A_rand[:, g : g + 1])[0]),
            "pos_mean": float(C["pos_mean"][g]), "hn_mean": float(C["hn_mean"][g]), "rand_mean": float(A_rand[:, g].mean()),
            "out_corr": float(np.corrcoef(u[rel].numpy(), d[rel].numpy())[0, 1]),
            "promotes": [tok.decode([int(t)]) for t in u.topk(5).indices]})
    R["top10"] = [nname(g) for g in top10]
    R["max_auroc_hard"] = float(C["auroc"].max())
    R["n_auroc_hard_90"] = int((C["auroc"] > 0.9).sum())
    return R


@torch.no_grad()
def max_activating(model, rand, neurons, tok, n_top=5):
    """Top activations of each neuron over all positions of the random windows, as text snippets."""
    out = {}
    X = rand["X"]
    acts = {l: [] for l in (0, 1)}
    for i in range(0, len(X), 128):
        store = {}
        hk = [(POST[l], lambda a, hook, l=l: store.__setitem__(l, a.clone())) for l in (0, 1)]
        model.run_with_hooks(torch.from_numpy(X[i : i + 128]), fwd_hooks=hk, stop_at_layer=model.cfg.n_layers)
        for l in (0, 1):
            acts[l].append(store[l])
    acts = {l: torch.cat(v) for l, v in acts.items()}
    for name in neurons:
        l, j = int(name[1]), int(name.split(".")[1])
        a = acts[l][:, 5:, j]  # [N, L-5]
        flat = a.flatten().topk(n_top)
        rows = []
        for val_, idx in zip(flat.values, flat.indices):
            w, p = divmod(int(idx), a.shape[1])
            p += 5
            rows.append({"act": float(val_), "text": tok.decode(X[w, p - 5 : p].tolist()) + "[" +
                         tok.decode([int(X[w, p])]) + "]"})
        out[name] = rows
    return out


# ----------------------------------------------------------------------------- checkpoints


def stage_ckpt(contexts, sets, rows, save):
    """Appends one row per checkpoint to `rows` (skipping steps already there) and saves after each."""
    done = {r["step"] for r in rows}
    for step, path in list_checkpoints(RUN_DIR):
        if step in done:
            continue
        m = freeze(load_model(path))
        gaps, removed, max_au = [], [], []
        for c, S in zip(contexts, sets):
            S = {k: v[:N_SET_CKPT] for k, v in S.items()}
            C = core(m, c, S)
            lp, _ = forward_last(m, S["Xp"], edit_fn(C["rank"][:10], base=C["hn_mean"]))
            gaps.append(C["gap"])
            removed.append(float(C["m_p"] - m_of(lp, C["d"]).mean()))
            max_au.append(float(C["auroc"].max()))
        rows.append({"step": step, "gap": gaps, "removed_top10": removed, "max_auroc": max_au})
        save("ckpt", sorted(rows, key=lambda r: r["step"]))
        print(f"  step {step:5d}: mean gap {np.mean(gaps):.2f} | removed by top-10 {np.mean(removed):.2f} "
              f"| median max AUROC {np.median(max_au):.2f}")


# ----------------------------------------------------------------------------- plots


def plot_concentration(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, color, title in ((axes[0], "necessity", BLUE, "Necessity: share of the gap removed"),
                                  (axes[1], "sufficiency", ORANGE, "Sufficiency: share of the gap induced")):
        Y = np.array([[r["by_k"][str(k)][key] for k in KS] for r in res])
        Yr = np.array([[np.mean(r["by_k"][str(k)][f"{key}_random"]) for k in KS] for r in res])
        for y in Y:
            ax.plot(KS, y, color=color, alpha=0.25, lw=1)
        ax.plot(KS, Y.mean(0), color=color, lw=2.5, marker="o", label="top-k neurons (mean over contexts)")
        ax.plot(KS, Yr.mean(0), "--", color=TEXT2, lw=1.5, marker="o", ms=3, label="random neurons, same layers")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.axhline(1, color=GREY, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(KS, [str(k) for k in KS])
        setup_axes(ax, title, "neurons edited (k)", "share of context-specific gap")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_dose(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, color, title, xl in (
            (axes[0], "dose_pos", BLUE, "At the context: scale the top-10 neurons' context part",
             "α (0 = hard-negative mean, 1 = clean)"),
            (axes[1], "dose_hn", ORANGE, "At hard negatives: add α × the context shift", "α (0 = clean)")):
        Y = np.array([r[key] for r in res])
        for y in Y:
            ax.plot(ALPHAS, y, color=color, alpha=0.25, lw=1)
        ax.plot(ALPHAS, Y.mean(0), color=color, lw=2.5, marker="o")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.axhline(1, color=GREY, lw=0.8, ls=":")
        setup_axes(ax, title, xl, "position on hard-neg (0) → context (1) scale")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_layers(contexts, res, out):
    names = [c["text"] for c in contexts]
    s0 = np.array([r["layer0_share_top30"] for r in res])
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(names) + 1.2))
    y = np.arange(len(names))
    ax.barh(y, s0, color=BLUE, label="MLP 0")
    ax.barh(y, 1 - s0, left=s0, color=ORANGE, label="MLP 1")
    ax.set_yticks(y, [repr(n) for n in names])
    ax.invert_yaxis()
    setup_axes(ax, "Where the top-30 neurons' attribution sits", "share of positive attribution", "")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_ckpt(rows, out):
    steps = [r["step"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(steps, [np.mean(r["gap"]) for r in rows], color=TEXT, lw=2, label="model's context-specific gap")
    ax1.plot(steps, [np.mean(r["removed_top10"]) for r in rows], color=BLUE, lw=2, label="removed by its top-10 neurons")
    setup_axes(ax1, "Context-specific behaviour over training (mean over contexts)", "training step", "nats")
    ax1.legend(frameon=False, fontsize=8)
    ax2.plot(steps, [np.median(r["max_auroc"]) for r in rows], color=ORANGE, lw=2)
    setup_axes(ax2, "Best single neuron: AUROC context vs. hard negatives", "training step", "median over contexts")
    for ax in (ax1, ax2):
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xlim(0, steps[-1] * 1.05)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- report


def write_report(R, out):
    ctxs, res = R["contexts"], R["main"]
    f2 = lambda x: f"{x:.2f}"
    L_ = ["# Experiment 3: neurons for specific n-grams", "",
          f"Final checkpoint. {len(ctxs)} contexts; each compared with **hard negatives**: the same suffix after a "
          "different token (e.g. ` upon a` vs. other ` a`). Each example is a 64-token val window ending at the "
          "position. m = KL(model ‖ n-gram(suffix)) − KL(model ‖ n-gram(context)); **gap** = mean m at the context − "
          "mean m at hard negatives (the model's context-specific behaviour, in nats). Neurons are ranked by "
          "attribution patching. Random controls: same number of neurons from the same layers, "
          f"{N_CTRL} draws.", "",
          "## Contexts", "",
          "| context | n-gram | val count | KL(ctx ‖ suffix n-gram) | n-gram next (ctx) | n-gram next (suffix) | model gap |",
          "|---|---:|---:|---:|---|---|---:|"]
    fmt_next = lambda xs: ", ".join(f"`{t!r}` {p:.2f}" for t, p in xs)
    for c, r in zip(ctxs, res):
        L_.append(f"| `{c['text']!r}` | {c['order']} | {c['count']} | {c['ngram_kl']:.2f} | {fmt_next(c['top_next'])} "
                  f"| {fmt_next(c['suffix_top_next'])} | {r['gap']:.2f} |")
    L_ += ["", "## Necessity and sufficiency of the top-k neurons", "", "![concentration](concentration.png)", "",
           "Share of the gap removed (necessity: top-k set to their hard-negative mean at the context) and induced "
           "(sufficiency: the pos − hard-negative shift added at hard negatives). Random = mean over random sets.", "",
           "| context | " + " | ".join(f"nec. k={k}" for k in KS) + " | nec. random k=10 | " +
           " | ".join(f"suff. k={k}" for k in KS) + " | suff. random k=10 |",
           "|---|" + "---:|" * (2 * len(KS) + 2)]
    for c, r in zip(ctxs, res):
        b = r["by_k"]
        L_.append(f"| `{c['text']!r}` | " + " | ".join(f2(b[str(k)]["necessity"]) for k in KS) +
                  f" | {np.mean(b['10']['necessity_random']):.2f} | " +
                  " | ".join(f2(b[str(k)]["sufficiency"]) for k in KS) + f" | {np.mean(b['10']['sufficiency_random']):.2f} |")
    mean_k = lambda key: " | ".join(f2(np.mean([r["by_k"][str(k)][key] for r in res])) for k in KS)
    L_ += [f"| **mean** | {mean_k('necessity')} | {np.mean([np.mean(r['by_k']['10']['necessity_random']) for r in res]):.2f} "
           f"| {mean_k('sufficiency')} | {np.mean([np.mean(r['by_k']['10']['sufficiency_random']) for r in res]):.2f} |", "",
           "Attribution concentration: share of all positive attribution held by the top-k neurons.", "",
           "| context | top 1 | top 3 | top 10 | top 30 | top 100 | top 300 | best AUROC | neurons AUROC > 0.9 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c, r in zip(ctxs, res):
        s = r["ap_share"]
        L_.append(f"| `{c['text']!r}` | " + " | ".join(f2(s[str(k)]) for k in (1, 3, 10, 30, 100, 300)) +
                  f" | {r['max_auroc_hard']:.2f} | {r['n_auroc_hard_90']} |")
    L_ += ["", "## Dose-response (top-10 neurons)", "", "![dose](dose.png)", "",
           "| context | " + " | ".join(f"α={a}" for a in ALPHAS) + " (at context) | " +
           " | ".join(f"α={a}" for a in ALPHAS) + " (at hard neg) |", "|---|" + "---:|" * (2 * len(ALPHAS))]
    for c, r in zip(ctxs, res):
        L_.append(f"| `{c['text']!r}` | " + " | ".join(f2(x) for x in r["dose_pos"]) + " | " +
                  " | ".join(f2(x) for x in r["dose_hn"]) + " |")
    L_ += ["", "## Specificity, steering at unrelated positions, and dependence on the exp2 heads", "",
           "Specificity: mean KL(clean ‖ edited) when the top-10 are set to their hard-negative mean, at the context "
           "vs. at random val positions. Steering: the pos − hard-negative shift added at random positions; "
           "probability of the context n-gram's top continuation before → after. Head dependence: the top-10 "
           "neurons' context selectivity (pos − hard-neg activation, signed) left when the heads are mean-ablated "
           "(1 = unaffected, 0 = gone).", "",
           "| context | KL change at context | at random | steer token | p before | p after | selectivity left w/o L0H6 | w/o all L0 heads |",
           "|---|---:|---:|---|---:|---:|---:|---:|"]
    for c, r in zip(ctxs, res):
        s, st, h = r["specificity"], r["steer_random"], r["head_dependence"]
        L_.append(f"| `{c['text']!r}` | {s['kl_change_at_context']:.3f} | {s['kl_change_at_random']:.3f} | `{st['token']!r}` "
                  f"| {st['p_before']:.4f} | {st['p_after']:.4f} | {h['L0H6']:.2f} | {h['all L0 heads']:.2f} |")
    L_ += ["", "## Layers", "", "![layers](layers.png)", "", "## Top neurons per context", "",
           "Attribution = estimated drop in m (nats) when the neuron alone is set to its hard-negative mean. "
           "AUROC hard = context vs. hard negatives; AUROC rand = context vs. random positions. out corr = "
           "correlation of the neuron's direct logit effect (W_out W_U) with log p_ctx − log p_suffix over relevant tokens.", ""]
    for c, r in zip(ctxs, res):
        L_ += [f"**`{c['text']!r}`** → {fmt_next(c['top_next'])}", "",
               "| neuron | attribution | AUROC hard | AUROC rand | act ctx / hard neg / random | out corr | promotes (direct) |",
               "|---|---:|---:|---:|---|---:|---|"]
        for n in r["top_neurons"]:
            L_.append(f"| {n['neuron']} | {n['attribution']:+.3f} | {n['auroc_hard']:.2f} | {n['auroc_random']:.2f} | "
                      f"{n['pos_mean']:.2f} / {n['hn_mean']:.2f} / {n['rand_mean']:.2f} | {n['out_corr']:+.2f} | "
                      + ", ".join(f"`{t!r}`" for t in n["promotes"]) + " |")
        L_.append("")
    if "reuse" in R:
        L_ += ["## Neuron reuse across contexts", "",
               "Neurons in the top-10 of more than one context (how many contexts, which).", "",
               "| neuron | contexts | which |", "|---|---:|---|"]
        for n, cs in R["reuse"]:
            L_.append(f"| {n} | {len(cs)} | " + ", ".join(f"`{x!r}`" for x in cs) + " |")
        L_.append("")
    if "max_act" in R:
        L_ += ["## What the top neurons fire on (random val text)", "",
               "Top-5 activations of each context's best neuron over all positions of the random windows "
               "(the bracketed token is where it fires).", ""]
        for c, r in zip(ctxs, res):
            n = r["top_neurons"][0]["neuron"]
            L_.append(f"- **{n}** (top for `{c['text']!r}`): " +
                      "; ".join(f"`{x['text']!r}` {x['act']:.2f}" for x in R["max_act"][n]))
        L_.append("")
    if "ckpt" in R:
        L_ += ["## Over training", "", "![checkpoints](checkpoints.png)", "",
               "Each checkpoint ranks its own neurons. Gap and removed are means over contexts (nats).", "",
               "| step | gap | removed by top-10 | median best AUROC |", "|---:|---:|---:|---:|"]
        for row in R["ckpt"]:
            L_.append(f"| {row['step']} | {np.mean(row['gap']):.2f} | {np.mean(row['removed_top10']):.2f} | "
                      f"{np.median(row['max_auroc']):.2f} |")
        L_.append("")
    out.write_text("\n".join(L_), encoding="utf-8")


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="main,ckpt")
    stages = ap.parse_args().stages.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / "results.json"
    R = json.loads(res_path.read_text()) if res_path.exists() else {}

    def save(key, v):
        R[key] = to_json(v)
        res_path.write_text(json.dumps(R, indent=1))

    tok = load_tokenizer()
    eos = tok.convert_tokens_to_ids(EOS)
    val = np.asarray(load_tokens("val"), dtype=np.int64)
    print("Finding candidate contexts...")
    cands = candidate_contexts(val, tok, eos)
    extra = {}
    for k in (2, 3):
        extra[f"k{k}_ctx"] = {k + 1: cands[k]["ctx"]}
        extra[f"k{k}_low"] = {k: cands[k]["ctx"][:, 1:]}
    print("Scoring them with the n-gram models (cached after the first run)...")
    _, info = cached_ngram_logprobs(val_windows(1, seed=0), "exp3_contexts", orders=(2, 3, 4), extra_contexts=extra)
    contexts = select_contexts(cands, info, tok)
    rng = np.random.default_rng(0)
    sets = [build_sets(val, np.array(c["tokens"]), rng) for c in contexts]
    rp = np.sort(rng.integers(L - 1, len(val) - 1, size=N_RAND))
    Xr, yr = windows_at(val, rp)
    rand = {"X": Xr, "y": yr}
    ctx_json = to_json([{k: v for k, v in c.items() if k not in ("lc", "ll")} for c in contexts])
    if R.get("contexts") != ctx_json:  # different contexts -> earlier partial results don't apply
        R.pop("main", None), R.pop("ckpt", None)
    save("contexts", ctx_json)
    for c in contexts:
        print(f"  {c['text']!r:28s} {c['order']}-gram  count {c['count']:5d}  KL {c['ngram_kl']:.2f}  "
              f"-> {c['top_next'][0][0]!r} (suffix -> {c['suffix_top_next'][0][0]!r})")

    model = freeze(load_model())
    if "main" in stages:
        z_means = mean_acts(model, val_windows(16, seed=1), [z_name(0)])
        lp_rand, A_rand = forward_last(model, rand["X"], acts=True)
        res = list(R.get("main", []))  # resume: contexts already analysed are kept
        for i, (c, S) in enumerate(zip(contexts, sets)):
            if i < len(res):
                continue
            r = to_json(analyze_context(model, c, S, rand, A_rand, lp_rand, z_means, np.random.default_rng(100 + i), tok))
            b = r["by_k"]
            print(f"  {c['text']!r:28s} gap {r['gap']:.2f} | necessity k=1/10/30 {b['1']['necessity']:.2f} "
                  f"{b['10']['necessity']:.2f} {b['30']['necessity']:.2f} (random k=10 "
                  f"{np.mean(b['10']['necessity_random']):.2f}) | sufficiency k=10 {b['10']['sufficiency']:.2f} "
                  f"| top {r['top10'][:3]}", flush=True)
            res.append(r)
            save("main", res)
        counts = {}
        for c, r in zip(contexts, res):
            for n in r["top10"]:
                counts.setdefault(n, []).append(c["text"])
        save("reuse", sorted([(n, cs) for n, cs in counts.items() if len(cs) > 1], key=lambda x: -len(x[1])))
        best = sorted({r["top_neurons"][0]["neuron"] for r in res})
        save("max_act", max_activating(model, rand, best, tok))
    if "ckpt" in stages:
        print("Checkpoints...")
        stage_ckpt(contexts, sets, list(R.get("ckpt", [])), save)

    if "main" in R:
        plot_concentration(R["main"], OUT / "concentration.png")
        plot_dose(R["main"], OUT / "dose.png")
        plot_layers(R["contexts"], R["main"], OUT / "layers.png")
    if "ckpt" in R:
        plot_ckpt(R["ckpt"], OUT / "checkpoints.png")
    write_report(R, OUT / "REPORT.md")
    print(f"\nDone -> {OUT}")


if __name__ == "__main__":
    main()
