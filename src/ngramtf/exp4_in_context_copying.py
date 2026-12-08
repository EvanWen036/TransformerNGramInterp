"""Experiment 4: where the transformer departs from n-grams. Is it in-context copying?

    uv run python -m ngramtf.exp4_in_context_copying                 # everything
    uv run python -m ngramtf.exp4_in_context_copying --stages ablate  # rerun one stage

The full experimental design (hypotheses, data splits, definitions, selection rules, controls,
test statistics) is in results/l2_d256/exp4/DESIGN.md. Short version:

  corr    4.1  per position: is the true next token already in the window? Does that line up
               with the transformer beating the 4-gram (Δ = CE_4gram − CE_tf) and with KL(tf ‖ 4-gram)?
               Raw and adjusted for target-token frequency and position in the window.
  heads   4.2  score all 16 heads for induction/copying: synthetic repeated random tokens (the
               standard test), natural-text induction attention, OV copying eigenvalues, direct
               logit attribution to the target, and single-head ablations, all on a SELECTION set
               of windows. Pick two head sets with fixed rules:
                 A = induction heads (attention-based), B = copy heads (ablation-based).
  ablate  4.3  on the EVALUATION windows: mean-ablate every single head, set A, set B, and
               layer-matched random control groups; measure ΔCE, ΔKL to the 4-gram and Δ copy mass
               separately at novel / repeated-token / induction positions. Also a resample-ablation
               check and the synthetic repeated-sequence loss with the heads ablated.
  ckpt    4.4  over training: natural induction attention and the "seen vs. novel" gap per checkpoint.

Writes results/l2_d256/exp4/ (REPORT.md, results.json, positions.npz, *.png).
Reuses the n-gram cache from exp2 (data/interp_cache/exp2_val64/) if it exists; otherwise builds
data/interp_cache/exp4_val64/ (orders 2-4, ~0.8 GB on disk).
"""
import argparse
import itertools
import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import ORDER_COLORS, TEXT, TEXT2, list_checkpoints, setup_axes, show
from .common import EOS, RESULTS_DIR, load_tokenizer, load_tokens
from .interp import (CACHE_DIR, FIRST, N_CTX, RUN_DIR, ablate_heads, bootstrap_ci, cached_ngram_logprobs,
                     load_model, mean_acts, resample_heads, val_windows, z_name)

OUT = RESULTS_DIR / "l2_d256" / "exp4"
N_WINDOWS = 64
EVAL_SEED, MEAN_SEED, SEL_SEED = 0, 1, 2   # evaluation windows (= exp1/exp2), ablation means, head selection
N_L, N_H = 2, 8
HEADS = [(l, h) for l in range(N_L) for h in range(N_H)]
PER = N_CTX - FIRST
N_VOCAB = 4096
ORDERS = (2, 3, 4)
CATS = ("novel", "repeat", "induction")
SYN_LEN, SYN_BATCH, SYN_POOL = 50, 64, 2000   # synthetic test: BOS + R + R, R = 50 tokens from the 2000 most frequent
IND_RATIO_MIN = 3.0     # set A: L1 heads with natural induction attention >= 3x the uniform-attention baseline
MAX_SET = 3             # at most 3 heads per set
N_CONTROL = 25          # random control groups per set
POS_EDGES = (64, 128, 192)
ALL_STAGES = "corr,heads,ablate,ckpt"
GREY = "#b5b5b5"
CAT_COLORS = {"novel": ORDER_COLORS[1], "repeat": ORDER_COLORS[3], "induction": ORDER_COLORS[2]}


def hn(l, h):
    return f"L{l}H{h}"


def parse_hn(s):
    return int(s[1]), int(s[3])


def to_json(x):
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return to_json(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


# ----------------------------------------------------------------------------- position features


def position_features(windows, unigram):
    """Per scored position (window-major, t = FIRST..N_CTX-1; target y = x[t+1]):
      cat       0 novel (y not in x[0..t]), 1 repeat (y in x[0..t], but no earlier "x[t] y"),
                2 induction (some j <= t with x[j-1] == x[t] and x[j] == y: copying the token that
                followed the previous occurrence of the current token gives the answer)
      dist      t - (last j <= t with x[j] == y), or -1 if novel
      t         position in the window
      tgt_freq  unigram count of y in val (for frequency stratification)
    """
    X, Y = windows[:, :-1], windows[:, 1:]
    T = X.shape[1]
    causal = np.tri(T, dtype=bool)  # [t, j]: j <= t
    cats, dists = [], []
    for x, y in zip(X, Y):
        eq_y = (x[None, :] == y[:, None]) & causal                         # x[j] == y_t
        prev_eq = np.zeros((T, T), bool)
        prev_eq[:, 1:] = x[None, :-1] == x[:, None]                         # x[j-1] == x[t]
        seen = eq_y.any(1)
        ind = (eq_y & prev_eq).any(1)
        last = np.where(seen, T - 1 - np.argmax(eq_y[:, ::-1], 1), -1)
        cats.append(np.where(ind, 2, np.where(seen, 1, 0))[FIRST:])
        dists.append(np.where(seen, np.arange(T) - last, -1)[FIRST:])
    t = np.tile(np.arange(FIRST, T), len(X))
    return {"cat": np.concatenate(cats), "dist": np.concatenate(dists), "t": t,
            "tgt_freq": unigram[Y[:, FIRST:].reshape(-1)]}


def masks(f):
    m = {c: f["cat"] == i for i, c in enumerate(CATS)}
    m["seen"] = f["cat"] > 0
    m["all"] = np.ones(len(f["cat"]), bool)
    return m


def strata(f, freq_edges):
    """Stratum id = target-frequency quintile x position-in-window quartile (20 strata)."""
    return np.searchsorted(freq_edges, f["tgt_freq"], side="right") * 4 + np.searchsorted(POS_EDGES, f["t"], side="right")


def adj_diff(values, a, b, strat, n_windows, n_boot=1000, seed=0):
    """(estimate, lo, hi): mean(values | a) − mean(values | b) within each stratum, averaged over strata
    weighted by how many `a` positions each has (strata missing a or b are dropped). 95% CI from
    resampling whole windows. Removes differences that are only due to target frequency / position."""
    values = np.asarray(values, np.float64)
    S = int(strat.max()) + 1
    w = np.repeat(np.arange(n_windows), len(values) // n_windows)
    key = w * S + strat

    def agg(m):
        s = np.bincount(key, weights=np.where(m, values, 0.0), minlength=n_windows * S).reshape(n_windows, S)
        c = np.bincount(key, weights=m.astype(float), minlength=n_windows * S).reshape(n_windows, S)
        return s, c

    (sa, ca), (sb, cb) = agg(a), agg(b)

    def stat(ix):
        A, CA, B, CB = sa[ix].sum(0), ca[ix].sum(0), sb[ix].sum(0), cb[ix].sum(0)
        ok = (CA > 0) & (CB > 0)
        d = A[ok] / CA[ok] - B[ok] / CB[ok]
        return float((d * CA[ok]).sum() / max(CA[ok].sum(), 1))

    boots = [stat(i) for i in np.random.default_rng(seed).integers(0, n_windows, size=(n_boot, n_windows))]
    return stat(np.arange(n_windows)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ----------------------------------------------------------------------------- model runs


def in_context(x):
    """[B, T, V] bool: token v occurs somewhere in x[0..t]."""
    occ = torch.zeros(*x.shape, N_VOCAB, dtype=torch.bool)
    occ.scatter_(2, x[..., None], True)
    return occ.cummax(1).values





@torch.no_grad()
def run(model, windows, ng=None, hooks=(), batch=8):
    """Per position: ce (model), mass (model probability on tokens already in the window),
    kl {order: KL(model ‖ n-gram)} if ng is given. hooks: list or fn(w0, w1) -> list."""
    W = len(windows)
    out = {"ce": np.empty(W * PER, np.float32), "mass": np.empty(W * PER, np.float32)}
    if ng is not None:
        out["kl"] = {n: np.empty(W * PER, np.float32) for n in ng}
    for w0 in range(0, W, batch):
        w1 = min(W, w0 + batch)
        sl = slice(w0 * PER, w1 * PER)
        X = torch.from_numpy(windows[w0:w1, :-1])
        tgt = torch.from_numpy(windows[w0:w1, 1:][:, FIRST:].reshape(-1))
        hk = hooks(w0, w1) if callable(hooks) else list(hooks)
        logits = model.run_with_hooks(X, fwd_hooks=hk) if hk else model(X)
        logp = torch.log_softmax(logits[:, FIRST:].float(), -1).reshape(-1, logits.shape[-1])
        p = logp.exp()
        out["ce"][sl] = -logp[torch.arange(len(tgt)), tgt].numpy()
        out["mass"][sl] = (p * in_context(X)[:, FIRST:].reshape(len(tgt), -1)).sum(-1).numpy()
        if ng is not None:
            neg_ent = (p * logp).sum(-1)
            for n, table in ng.items():
                out["kl"][n][sl] = (neg_ent - (p * torch.from_numpy(np.array(table[sl]))).sum(-1)).numpy()
    return out


def ngram_position_stats(windows, ng, batch=8):
    """CE of each n-gram on the true target, and the 4-gram's probability mass on in-context tokens."""
    W = len(windows)
    out = {"ce": {n: np.empty(W * PER, np.float32) for n in ng}, "mass": np.empty(W * PER, np.float32)}
    for w0 in range(0, W, batch):
        w1 = min(W, w0 + batch)
        sl = slice(w0 * PER, w1 * PER)
        tgt = windows[w0:w1, 1:][:, FIRST:].reshape(-1)
        for n, table in ng.items():
            rows = np.asarray(table[sl])
            out["ce"][n][sl] = -rows[np.arange(len(tgt)), tgt]
            if n == max(ng):
                X = torch.from_numpy(windows[w0:w1, :-1])
                mask = in_context(X)[:, FIRST:].reshape(len(tgt), -1).numpy()
                out["mass"][sl] = (np.exp(rows) * mask).sum(-1)
    return out


# ----------------------------------------------------------------------------- 4.1 correlational


def stage_corr(f, base, ngs, freq_edges, tok, windows):
    W = N_WINDOWS
    M, st = masks(f), strata(f, freq_edges)
    delta = ngs["ce"][4] - base["ce"]           # + = transformer beats the 4-gram on the true token
    dmass = base["mass"] - ngs["mass"]           # + = transformer puts more mass on in-context tokens
    metrics = {"ce_tf": base["ce"], "ce_4": ngs["ce"][4], "delta": delta, "kl_4": base["kl"][4],
               "kl_3": base["kl"][3], "kl_2": base["kl"][2], "mass_tf": base["mass"], "mass_4": ngs["mass"],
               "dmass": dmass}
    R = {"share": {c: float(M[c].mean()) for c in CATS + ("seen",)},
         "by_cat": {c: {k: bootstrap_ci(v, W, M[c]) for k, v in metrics.items()} for c in CATS + ("seen", "all")}}

    # seen − novel and induction − novel, raw and adjusted for target frequency x position
    R["diff"] = {}
    for a in ("seen", "induction", "repeat"):
        R["diff"][a] = {k: {"raw": bootstrap_ci(v, W, M[a])[0] - bootstrap_ci(v, W, M["novel"])[0],
                            "adj": adj_diff(v, M[a], M["novel"], st, W)}
                        for k, v in (("delta", delta), ("kl_4", base["kl"][4]), ("dmass", dmass))}
    R["pointbiserial"] = {k: float(np.corrcoef(M["seen"].astype(float), v)[0, 1])
                          for k, v in (("delta", delta), ("kl_4", base["kl"][4]))}

    # how much of the total gap sits at seen positions
    tot = delta.sum()
    R["gap_share"] = {c: {"positions": float(M[c].mean()), "gap": float(delta[M[c]].sum() / tot)} for c in CATS}
    R["gap_total"] = bootstrap_ci(delta, W)

    # by target-frequency quintile (for the plot)
    q = np.searchsorted(freq_edges, f["tgt_freq"], side="right")
    R["by_freq"] = {c: [bootstrap_ci(delta, W, M[c] & (q == i)) if (M[c] & (q == i)).any() else [np.nan] * 3
                        for i in range(5)] for c in CATS}
    R["freq_edges"] = freq_edges

    # by distance to the most recent earlier occurrence of the target
    edges = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    R["by_dist"] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f["dist"] >= lo) & (f["dist"] < hi)
        R["by_dist"].append({"lo": lo, "hi": hi, "n": int(m.sum()), "delta": bootstrap_ci(delta, W, m),
                             "kl_4": bootstrap_ci(base["kl"][4], W, m)})
    R["by_dist_novel"] = {"delta": bootstrap_ci(delta, W, M["novel"]), "kl_4": bootstrap_ci(base["kl"][4], W, M["novel"])}

    # the README's least-n-gram-like contexts: does copying show up there?
    R["by_last_token"] = {}
    X = windows[:, :-1][:, FIRST:].reshape(-1)
    for s in (" the", " a", " his", " her"):
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            continue
        m = X == ids[0]
        R["by_last_token"][s] = {"n": int(m.sum()), "share_seen": float(M["seen"][m].mean()),
                                 **{c: {"n": int((m & M[c]).sum()), "delta": float(delta[m & M[c]].mean()),
                                        "kl_4": float(base["kl"][4][m & M[c]].mean())}
                                    for c in CATS if (m & M[c]).any()}}

    # examples: induction positions where the transformer beats the 4-gram by the most
    ex = []
    for i in np.argsort(-np.where(M["induction"], delta, -np.inf))[:8]:
        w, t = divmod(int(i), PER)
        t += FIRST
        x = windows[w]
        ex.append({"context": show(tok, x[max(0, t - 15): t + 1]), "target": show(tok, [x[t + 1]]),
                   "dist": int(f["dist"][i]), "p_tf": float(np.exp(-base["ce"][i])),
                   "p_4": float(np.exp(-ngs["ce"][4][i]))})
    R["examples"] = ex
    return R


# ----------------------------------------------------------------------------- 4.2 head scores


def synthetic_tokens(eos_id, unigram, seed=0):
    """BOS + R + R for SYN_BATCH random sequences R of SYN_LEN tokens from the SYN_POOL most frequent tokens."""
    pool = np.argsort(-unigram)
    pool = pool[pool != eos_id][:SYN_POOL]
    r = torch.from_numpy(pool[np.random.default_rng(seed).integers(0, len(pool), (SYN_BATCH, SYN_LEN))])
    return torch.cat([torch.full((SYN_BATCH, 1), eos_id), r, r], 1)


@torch.no_grad()
def synthetic_loss(model, x, hooks=()):
    logits = model.run_with_hooks(x, fwd_hooks=list(hooks)) if hooks else model(x)
    lp = torch.log_softmax(logits.float(), -1)[:, :-1].gather(-1, x[:, 1:, None])[..., 0]
    # predicting tokens 2..L of the first copy vs. tokens 2..L of the second copy (both skip the first)
    return {"rep1": float(-lp[:, 1:SYN_LEN].mean()), "rep2": float(-lp[:, SYN_LEN + 1:].mean())}


@torch.no_grad()
def synthetic_scores(model, x):
    """Per head: mean attention from the second copy to the token after the earlier occurrence
    (induction), to the earlier occurrence itself (duplicate), and to the previous token."""
    _, cache = model.run_with_cache(x, names_filter=lambda n: n.endswith("hook_pattern"))
    out = {k: np.zeros((N_L, N_H)) for k in ("induction", "duplicate", "prev")}
    for l in range(N_L):
        p = cache[f"blocks.{l}.attn.hook_pattern"]
        out["induction"][l] = p.diagonal(offset=-(SYN_LEN - 1), dim1=2, dim2=3)[..., 1:].mean((0, 2)).numpy()
        out["duplicate"][l] = p.diagonal(offset=-SYN_LEN, dim1=2, dim2=3)[..., 1:].mean((0, 2)).numpy()
        out["prev"][l] = p.diagonal(offset=-1, dim1=2, dim2=3)[..., SYN_LEN:].mean((0, 2)).numpy()
    return out


@torch.no_grad()
def natural_scores(model, windows, cats_sel, batch=8):
    """On natural text (selection windows), per head:
      ind_ratio  attention to keys j with x[j-1] == x[t] (j <= t), averaged over queries that have such
                 a key, divided by what uniform attention over x[0..t] would give
      dup_ratio  same for keys j < t with x[j] == x[t]
      dla_*      direct logit attribution of the head's output to the true target (relative to the mean
                 logit, through ln_final), averaged over induction / novel positions
    """
    T = N_CTX
    q_idx, k_idx = torch.arange(T)[:, None], torch.arange(T)[None, :]
    s = {k: torch.zeros(N_L, N_H, dtype=torch.float64) for k in ("ind", "dup")}
    u = {"ind": 0.0, "dup": 0.0}
    nq = {"ind": 0, "dup": 0}
    dla = {c: torch.zeros(N_L, N_H, dtype=torch.float64) for c in ("induction", "novel")}
    nd = {"induction": 0, "novel": 0}
    W_U = model.W_U
    names = [f"blocks.{l}.attn.hook_pattern" for l in range(N_L)] + [z_name(l) for l in range(N_L)] + ["ln_final.hook_scale"]
    for w0 in range(0, len(windows), batch):
        x = torch.from_numpy(windows[w0 : w0 + batch, :-1])
        y = torch.from_numpy(windows[w0 : w0 + batch, 1:])
        _, cache = model.run_with_cache(x, names_filter=lambda n: n in names)
        same = x[:, :, None] == x[:, None, :]
        ind = torch.zeros_like(same)
        ind[:, :, 1:] = same[:, :, :-1]
        ind &= k_idx <= q_idx
        dup = same & (k_idx < q_idx)
        for key, m in (("ind", ind), ("dup", dup)):
            has = m.any(-1) & (q_idx[:, 0] >= FIRST)  # [b, q]
            u[key] += float(((m.sum(-1) / (q_idx[:, 0] + 1)) * has).sum())
            nq[key] += int(has.sum())
            for l in range(N_L):
                mass = (cache[f"blocks.{l}.attn.hook_pattern"].double() * m[:, None]).sum(-1)  # [b, h, q]
                s[key][l] += (mass * has[:, None]).sum((0, 2))
        # DLA to the target at scored positions
        c = torch.from_numpy(cats_sel[w0 * PER : (w0 + len(x)) * PER].reshape(len(x), PER))
        direc = model.ln_final.w * (W_U[:, y[:, FIRST:]].permute(1, 2, 0) - W_U.mean(1))  # [b, P, d]
        scale = cache["ln_final.hook_scale"][:, FIRST:]                                    # [b, P, 1]
        for l in range(N_L):
            out = torch.einsum("bphd,hdm->bphm", cache[z_name(l)][:, FIRST:], model.W_O[l])
            out = out - out.mean(-1, keepdim=True)
            d = torch.einsum("bphm,bpm->bph", out, direc) / scale                         # [b, P, h]
            for name, ci in (("induction", 2), ("novel", 0)):
                dla[name][l] += d[c == ci].double().sum(0)
        for name, ci in (("induction", 2), ("novel", 0)):
            nd[name] += int((c == ci).sum())
    return {"ind_ratio": (s["ind"] / nq["ind"] / (u["ind"] / nq["ind"])).numpy(),
            "dup_ratio": (s["dup"] / nq["dup"] / (u["dup"] / nq["dup"])).numpy(),
            "ind_attn": (s["ind"] / nq["ind"]).numpy(), "ind_uniform": u["ind"] / nq["ind"],
            "dla_induction": (dla["induction"] / nd["induction"]).numpy(),
            "dla_novel": (dla["novel"] / nd["novel"]).numpy()}


@torch.no_grad()
def ov_copying(model):
    """Per head: Re(sum λ) / sum |λ| over eigenvalues of W_E W_OV W_U (1 = copies its input token)."""
    out = np.zeros((N_L, N_H))
    for l, h in HEADS:
        e = (model.W_E @ model.OV[l, h] @ model.W_U).eigenvalues
        out[l, h] = float((e.sum() / e.abs().sum()).real)
    return out


def stage_heads(model, sel_windows, f_sel, freq_edges, means, syn_x):
    W = len(sel_windows)
    R = {"synthetic": synthetic_scores(model, syn_x), "synthetic_loss": synthetic_loss(model, syn_x)}
    print("  natural-text attention + DLA")
    R["natural"] = natural_scores(model, sel_windows, f_sel["cat"])
    R["ov_copying"] = ov_copying(model)

    print("  single-head ablations on the selection windows")
    M, st = masks(f_sel), strata(f_sel, freq_edges)
    base = run(model, sel_windows)
    R["sel_ablate"] = {}
    for l, h in HEADS:
        d = run(model, sel_windows, hooks=ablate_heads(means, [(l, h)]))["ce"] - base["ce"]
        R["sel_ablate"][hn(l, h)] = {"did": adj_diff(d, M["induction"], M["novel"], st, W),
                                     "ce_induction": float(d[M["induction"]].mean()),
                                     "ce_novel": float(d[M["novel"]].mean())}

    # Set A: induction heads. Must be in layer 1 (an induction head needs a previous-token head in an
    # earlier layer to compose with), natural induction attention >= IND_RATIO_MIN x uniform.
    ratio = np.asarray(R["natural"]["ind_ratio"])
    l1 = sorted(range(N_H), key=lambda h: -ratio[1, h])
    A = [(1, h) for h in l1 if ratio[1, h] >= IND_RATIO_MIN][:MAX_SET]
    R["set_A_rule_met"] = bool(A)
    R["set_A"] = [hn(*x) for x in (A or [(1, l1[0])])]

    # Set B: copy heads. Ablating them hurts induction positions more than novel ones (adjusted DiD of ΔCE,
    # lower 95% CI > 0), top MAX_SET by that DiD. Any layer.
    sa = R["sel_ablate"]
    B = sorted([k for k in sa if sa[k]["did"][1] > 0], key=lambda k: -sa[k]["did"][0])[:MAX_SET]
    R["set_B"] = B
    return R


# ----------------------------------------------------------------------------- 4.3 causal


def effects(base, res, f, freq_edges):
    """Per-category means of the ablation's changes, with the adjusted difference-in-differences."""
    W = N_WINDOWS
    M, st = masks(f), strata(f, freq_edges)
    diffs = {"ce": res["ce"] - base["ce"], "kl_4": res["kl"][4] - base["kl"][4],
             "kl_2": res["kl"][2] - base["kl"][2], "mass": res["mass"] - base["mass"]}
    out = {}
    for k, v in diffs.items():
        out[k] = {c: bootstrap_ci(v, W, M[c]) for c in CATS + ("all",)}
        out[k]["did"] = adj_diff(v, M["induction"], M["novel"], st, W)
        out[k]["did_seen"] = adj_diff(v, M["seen"], M["novel"], st, W)
    return out


def control_groups(heads, exclude, rng):
    """Random groups of len(heads) heads from the same layers, excluding every head in `exclude`.
    Falls back to any layer if the same-layer pool is too small. All combinations if <= N_CONTROL."""
    k = len(heads)
    layers = {l for l, _ in heads}
    pool = [x for x in HEADS if x[0] in layers and hn(*x) not in exclude]
    if len(pool) < k + 1:
        pool = [x for x in HEADS if hn(*x) not in exclude]
    combos = list(itertools.combinations(pool, k))
    if len(combos) <= N_CONTROL:
        return combos
    return [combos[i] for i in rng.choice(len(combos), N_CONTROL, replace=False)]


def stage_ablate(model, windows, ng, f, freq_edges, means, heads_R, ngs, syn_x):
    R = {}
    base = run(model, windows, ng)
    gap = ngs["ce"][4] - base["ce"]
    M = masks(f)
    R["gap"] = {c: float(gap[M[c]].mean()) for c in CATS + ("seen", "all")}

    print("  single heads")
    R["single"] = {hn(l, h): effects(base, run(model, windows, ng, ablate_heads(means, [(l, h)])), f, freq_edges)
                   for l, h in HEADS}

    sets = {"A (induction heads)": heads_R["set_A"]}
    if heads_R["set_B"]:
        sets["B (copy heads)"] = heads_R["set_B"]
    sets["all L1 heads"] = [hn(1, h) for h in range(N_H)]
    exclude = set(heads_R["set_A"]) | set(heads_R["set_B"])
    rng = np.random.default_rng(0)
    R["sets"] = {}
    for name, hs in sets.items():
        print(f"  set {name}: {hs}")
        g = [parse_hn(h) for h in hs]
        res = run(model, windows, ng, ablate_heads(means, g))
        e = {"heads": hs, "effects": effects(base, res, f, freq_edges),
             "gap_closed": {c: float((res["ce"] - base["ce"])[M[c]].mean() / R["gap"][c]) for c in CATS + ("seen", "all")},
             "synthetic_loss": synthetic_loss(model, syn_x, ablate_heads(means, g))}
        if name.startswith(("A", "B")):
            e["resample"] = effects(base, run(model, windows, ng, resample_heads(g)), f, freq_edges)
            print(f"    {N_CONTROL} control groups")
            e["controls"] = []
            for cg in control_groups(g, exclude, rng):
                ce = effects(base, run(model, windows, ng, ablate_heads(means, list(cg))), f, freq_edges)
                e["controls"].append({"heads": [hn(*x) for x in cg],
                                      **{k: {"did": ce[k]["did"][0], **{c: ce[k][c][0] for c in CATS}}
                                         for k in ("ce", "kl_4", "mass")}})
        R["sets"][name] = e
    return R


# ----------------------------------------------------------------------------- 4.4 checkpoints


def stage_ckpt(windows, sel_windows, f, f_sel, ngs, freq_edges, syn_x, n_win=32):
    w = windows[:n_win]
    sl = slice(0, n_win * PER)
    fs = {k: v[sl] for k, v in f.items()}
    M, st = masks(fs), strata(fs, freq_edges)
    rows = []
    for step, path in list_checkpoints(RUN_DIR):
        m = load_model(path)
        nat = natural_scores(m, sel_windows[:16], f_sel["cat"][: 16 * PER])
        syn = synthetic_scores(m, syn_x)
        base = run(m, w)
        delta = ngs["ce"][4][sl] - base["ce"]
        dmass = base["mass"] - ngs["mass"][sl]
        rows.append({"step": step, "ind_ratio": nat["ind_ratio"], "syn_induction": syn["induction"],
                     "synthetic_loss": synthetic_loss(m, syn_x), "ce": float(base["ce"].mean()),
                     "delta": {c: float(delta[M[c]].mean()) for c in CATS},
                     "delta_did": adj_diff(delta, M["induction"], M["novel"], st, n_win),
                     "dmass": float(dmass.mean())})
        print(f"  step {step:5d}: max L1 ind ratio {nat['ind_ratio'][1].max():.2f} | "
              f"Δ induction {rows[-1]['delta']['induction']:+.2f} vs novel {rows[-1]['delta']['novel']:+.2f}")
    return rows


# ----------------------------------------------------------------------------- plots


def _finish(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_corr(C, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    x = np.arange(3)
    for j, (k, lab) in enumerate((("delta", "Δ = CE 4-gram − CE transformer"), ("kl_4", "KL(transformer ‖ 4-gram)"))):
        v = np.array([C["by_cat"][c][k] for c in CATS])
        ax.bar(x + (j - 0.5) * 0.38, v[:, 0], 0.38, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
               color=[ORDER_COLORS[4], ORDER_COLORS[1]][j], label=lab, ecolor=TEXT2, capsize=2)
    ax.set_xticks(x, [f"{c}\n({C['share'][c]:.0%})" for c in CATS])
    setup_axes(ax, "By whether the target is already in the window", "", "nats")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for c in CATS:
        v = np.array(C["by_freq"][c], dtype=float)
        ax.errorbar(np.arange(5) + {"novel": -0.1, "repeat": 0, "induction": 0.1}[c], v[:, 0],
                    yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o-", color=CAT_COLORS[c], label=c, capsize=2, lw=1.5)
    ax.set_xticks(range(5), ["rarest", "2", "3", "4", "most\nfrequent"])
    setup_axes(ax, "Δ within target-frequency quintiles", "target token frequency", "Δ (nats)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    d = C["by_dist"]
    xs = [np.sqrt(r["lo"] * r["hi"]) for r in d]
    for k, col in (("delta", ORDER_COLORS[4]), ("kl_4", ORDER_COLORS[1])):
        v = np.array([r[k] for r in d])
        ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o-", color=col, capsize=2,
                    label=k.replace("delta", "Δ").replace("kl_4", "KL to 4-gram"))
        ax.axhline(C["by_dist_novel"][k][0], color=col, ls=":", lw=1)
    ax.set_xscale("log", base=2)
    setup_axes(ax, "By distance to the target's last occurrence", "tokens back (dotted = novel)", "nats")
    ax.legend(frameon=False, fontsize=8)
    _finish(fig, out)


def plot_heads(H, A, out):
    cols = [("synthetic induction attn", np.asarray(H["synthetic"]["induction"])),
            ("natural induction ×uniform", np.asarray(H["natural"]["ind_ratio"])),
            ("natural duplicate ×uniform", np.asarray(H["natural"]["dup_ratio"])),
            ("OV copying", np.asarray(H["ov_copying"])),
            ("DLA induction − novel", np.asarray(H["natural"]["dla_induction"]) - np.asarray(H["natural"]["dla_novel"])),
            ("ablation DiD ΔCE (sel.)", np.array([[H["sel_ablate"][hn(l, h)]["did"][0] for h in range(N_H)] for l in range(N_L)]))]
    if A:
        cols.append(("ablation DiD ΔCE (eval)", np.array([[A["single"][hn(l, h)]["ce"]["did"][0] for h in range(N_H)]
                                                          for l in range(N_L)])))
    M = np.stack([c[1].reshape(-1) for c in cols], 1)
    Z = (M - M.mean(0)) / (M.std(0) + 1e-9)
    fig, ax = plt.subplots(figsize=(1.25 * len(cols) + 1.5, 7))
    ax.imshow(Z, cmap="Blues", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if Z[i, j] > 1.2 else TEXT)
    ax.set_xticks(range(len(cols)), [c[0] for c in cols], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(HEADS)), [hn(*x) + (" A" if hn(*x) in H["set_A"] else "") +
                                      (" B" if hn(*x) in H["set_B"] else "") for x in HEADS])
    ax.axhline(N_H - 0.5, color="white", lw=3)
    ax.set_title("Head scores (shading = z-score within column)", loc="left", fontsize=11, color=TEXT, pad=10)
    ax.tick_params(colors=TEXT2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _finish(fig, out)


def plot_ablation(A, out):
    sets = {k: v for k, v in A["sets"].items() if "controls" in v}
    fig, axes = plt.subplots(len(sets), 3, figsize=(13, 3.6 * len(sets)), squeeze=False)
    for row, (name, e) in zip(axes, sets.items()):
        for ax, (k, lab) in zip(row, (("ce", "Δ CE (+ = worse)"), ("kl_4", "Δ KL to 4-gram (− = more 4-gram-like)"),
                                      ("mass", "Δ mass on in-context tokens"))):
            x = np.arange(3)
            for j, c in enumerate(CATS):
                r = [ctrl[k][c] for ctrl in e["controls"]]
                ax.scatter(np.full(len(r), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(r)), r, s=9,
                           color=GREY, zorder=2)
                v = e["effects"][k][c]
                ax.errorbar([j], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=CAT_COLORS[c],
                            ms=7, capsize=3, zorder=3)
            ax.axhline(0, color=TEXT2, lw=0.8)
            ax.set_xticks(x, CATS)
            setup_axes(ax, f"{name}: {', '.join(e['heads'])}" if k == "ce" else "", "", lab)
        row[0].text(0.02, 0.97, "colour = this set (95% CI)\ngrey = layer-matched random groups",
                    transform=row[0].transAxes, va="top", fontsize=7.5, color=TEXT2)
    _finish(fig, out)


def plot_ckpt(rows, set_A, out):
    steps = [r["step"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    for i, h in enumerate(range(N_H)):
        v = [r["ind_ratio"][1][h] for r in rows]
        bold = hn(1, h) in set_A
        a1.plot(steps, v, color=list(ORDER_COLORS.values())[i % 5] if bold else GREY, lw=2 if bold else 1,
                label=hn(1, h) if bold else None)
    a1.axhline(IND_RATIO_MIN, color=TEXT2, ls=":", lw=1)
    a1.set_xscale("symlog", linthresh=50)
    setup_axes(a1, "Natural-text induction attention (×uniform), layer 1", "training step", "ratio")
    a1.legend(frameon=False, fontsize=8)
    for c in CATS:
        a2.plot(steps, [r["delta"][c] for r in rows], color=CAT_COLORS[c], lw=2, label=c)
    a2.axhline(0, color=TEXT2, lw=0.8)
    a2.set_xscale("symlog", linthresh=50)
    setup_axes(a2, "Δ = CE 4-gram − CE transformer, by position type", "training step", "nats")
    a2.legend(frameon=False, fontsize=8)
    _finish(fig, out)


# ----------------------------------------------------------------------------- report


def ci(v, fmt="{:+.3f}"):
    return f"{fmt.format(v[0])} [{fmt.format(v[1])}, {fmt.format(v[2])}]"


def rank(val, ctrl):
    ctrl = np.asarray(ctrl)
    return f"{(ctrl < val).mean():.0%}"


def write_report(R, out):
    L = ["# Experiment 4: where the transformer departs from n-grams (in-context copying)", "",
         "**The full design (hypotheses, predictions, definitions, selection rules, controls) is in "
         "[DESIGN.md](DESIGN.md).** This file holds the numbers; it is regenerated by "
         "`uv run python -m ngramtf.exp4_in_context_copying`.", "",
         "Final checkpoint. Evaluation set = 64 val windows (`val_windows(64, seed=0)`, same as exp1/exp2), "
         f"{N_WINDOWS * PER:,} positions. Brackets = 95% bootstrap CI over windows. "
         "*adj.* = adjusted for target-token frequency quintile × position-in-window quartile.", "",
         "Position types (target y = next token, window = the model's 256-token context):", "",
         "- **novel**: y does not occur earlier in the window.",
         "- **repeat**: y occurs earlier, but never right after an earlier copy of the current token.",
         "- **induction**: the current token occurred earlier and was followed by y (`… A B … A → B`).", ""]
    if "corr" in R:
        C = R["corr"]
        L += ["## 4.1 Correlational: is the transformer's advantage concentrated where the target is in context?", "",
              "![correlational](correlational.png)", "",
              "| positions | share | CE transformer | CE 4-gram | Δ = CE4 − CEtf | KL(tf ‖ 4-gram) | mass on in-context tokens: tf | 4-gram |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for c in CATS + ("seen", "all"):
            b = C["by_cat"][c]
            L.append(f"| {c} | {C['share'].get(c, 1.0):.1%} | {b['ce_tf'][0]:.3f} | {b['ce_4'][0]:.3f} | "
                     f"{ci(b['delta'])} | {ci(b['kl_4'], '{:.3f}')} | {b['mass_tf'][0]:.3f} | {b['mass_4'][0]:.3f} |")
        L += ["", "**Differences vs. novel positions** (raw, and adjusted for frequency × position):", "",
              "| comparison | Δ raw | Δ adj. | KL4 raw | KL4 adj. | Δ mass raw | Δ mass adj. |", "|---|---:|---:|---:|---:|---:|---:|"]
        for a, d in C["diff"].items():
            L.append(f"| {a} − novel | {d['delta']['raw']:+.3f} | {ci(d['delta']['adj'])} | {d['kl_4']['raw']:+.3f} | "
                     f"{ci(d['kl_4']['adj'])} | {d['dmass']['raw']:+.3f} | {ci(d['dmass']['adj'])} |")
        L += ["", f"Point-biserial r(seen, Δ) = {C['pointbiserial']['delta']:.3f}; r(seen, KL4) = "
              f"{C['pointbiserial']['kl_4']:.3f}.", "",
              f"**Where the gap lives.** Mean gap Δ over all positions: {ci(C['gap_total'])} nats.", "",
              "| positions | share of positions | share of total Δ |", "|---|---:|---:|"]
        for c, v in C["gap_share"].items():
            L.append(f"| {c} | {v['positions']:.1%} | {v['gap']:.1%} |")
        L += ["", "**The README's least-n-gram-like contexts**, by position type (mean Δ / KL4):", "",
              "| last token | n | share seen | novel | repeat | induction |", "|---|---:|---:|---|---|---|"]
        for s, v in C["by_last_token"].items():
            cells = [f"{v[c]['delta']:+.2f} / {v[c]['kl_4']:.2f} (n={v[c]['n']})" if c in v else "" for c in CATS]
            L.append(f"| `{s}` | {v['n']} | {v['share_seen']:.0%} | " + " | ".join(cells) + " |")
        L += ["", "**Induction positions where the transformer beats the 4-gram most:**", "",
              "| context (last 16 tokens) | target | distance | p(transformer) | p(4-gram) |", "|---|---|---:|---:|---:|"]
        for e in C["examples"]:
            L.append(f"| {e['context']} | {e['target']} | {e['dist']} | {e['p_tf']:.3f} | {e['p_4']:.4f} |")
        L.append("")
    if "heads" in R:
        H = R["heads"]
        n = H["natural"]
        sl = H["synthetic_loss"]
        L += ["## 4.2 Head scores and head selection (selection windows, `seed=2`)", "", "![heads](head_scores.png)", "",
              f"Synthetic test: {SYN_BATCH} sequences of BOS + R + R, R = {SYN_LEN} random tokens from the "
              f"{SYN_POOL} most frequent. Model loss on the first copy {sl['rep1']:.2f}, on the second copy "
              f"{sl['rep2']:.2f} (a model with working induction heads gets the second copy nearly free). "
              f"Natural induction: uniform attention would put {n['ind_uniform']:.3f} on the induction keys.", "",
              "| head | synth. induction | synth. prev-token | nat. induction ×unif | nat. duplicate ×unif | OV copying "
              "| DLA induction | DLA novel | sel. ablation DiD ΔCE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for l, h in HEADS:
            k = hn(l, h)
            L.append(f"| {k} | {H['synthetic']['induction'][l][h]:.3f} | {H['synthetic']['prev'][l][h]:.2f} | "
                     f"{n['ind_ratio'][l][h]:.2f} | {n['dup_ratio'][l][h]:.2f} | {H['ov_copying'][l][h]:+.2f} | "
                     f"{n['dla_induction'][l][h]:+.3f} | {n['dla_novel'][l][h]:+.3f} | {ci(H['sel_ablate'][k]['did'])} |")
        L += ["", f"**Set A (induction heads)**: {', '.join(H['set_A'])}"
              + ("" if H["set_A_rule_met"] else " (no L1 head met the ≥3× rule; fell back to the top L1 head)") + ".",
              f"**Set B (copy heads)**: {', '.join(H['set_B']) or 'none (no head passed the rule)'}.", ""]
    if "ablate" in R:
        A = R["ablate"]
        g = A["gap"]
        L += ["## 4.3 Causal: mean-ablating the heads (evaluation windows)", "", "![ablation](ablation.png)", "",
              f"Clean gap Δ (CE4 − CEtf): novel {g['novel']:.3f}, repeat {g['repeat']:.3f}, "
              f"induction {g['induction']:.3f}, all {g['all']:.3f}. "
              "DiD = (change at induction positions) − (change at novel positions), adjusted.", ""]
        for name, e in A["sets"].items():
            ef = e["effects"]
            L += [f"### {name}: {', '.join(e['heads'])}", "",
                  "| metric | novel | repeat | induction | DiD (adj.) | DiD seen − novel (adj.) |",
                  "|---|---:|---:|---:|---:|---:|"]
            for k, lab in (("ce", "Δ CE"), ("kl_4", "Δ KL to 4-gram"), ("kl_2", "Δ KL to 2-gram"),
                           ("mass", "Δ in-context mass")):
                L.append(f"| {lab} | " + " | ".join(ci(ef[k][c]) for c in CATS) +
                         f" | {ci(ef[k]['did'])} | {ci(ef[k]['did_seen'])} |")
            gc = e["gap_closed"]
            sl = e["synthetic_loss"]
            L += ["", f"Share of the transformer-vs-4-gram gap removed: novel {gc['novel']:.1%}, repeat "
                  f"{gc['repeat']:.1%}, induction {gc['induction']:.1%}, all {gc['all']:.1%}. "
                  f"Synthetic repeat loss with these heads ablated: first copy {sl['rep1']:.2f}, second copy {sl['rep2']:.2f}.", ""]
            if "corr" in R:
                ex = R["corr"]["diff"]["induction"]["delta"]["adj"][0]
                L += [f"**Induction-specific share (H4):** the transformer's adjusted extra advantage at induction vs. "
                      f"novel positions is {ex:+.3f} nats; this ablation's adjusted ΔCE DiD is {ef['ce']['did'][0]:+.3f}, "
                      f"i.e. it removes **{ef['ce']['did'][0] / ex:.0%}** of that excess (the per-type shares above "
                      "also include damage the heads do everywhere).", ""]
            if "controls" in e:
                L += [f"Against {len(e['controls'])} control groups of the same size (layer-matched, excluding "
                      "sets A and B). 'rank' = share of controls with a smaller value.", "",
                      "| metric | this set: DiD | controls: mean DiD | min | max | rank |", "|---|---:|---:|---:|---:|---:|"]
                for k in ("ce", "kl_4", "mass"):
                    cv = [c[k]["did"] for c in e["controls"]]
                    L.append(f"| {k} | {ef[k]['did'][0]:+.3f} | {np.mean(cv):+.3f} | {np.min(cv):+.3f} | "
                             f"{np.max(cv):+.3f} | {rank(ef[k]['did'][0], cv)} |")
                rs = e["resample"]
                L += ["", "Resample ablation (each window gets the heads' output from another window): "
                      f"ΔCE induction {ci(rs['ce']['induction'])}, novel {ci(rs['ce']['novel'])}, DiD {ci(rs['ce']['did'])}; "
                      f"ΔKL4 DiD {ci(rs['kl_4']['did'])}.", ""]
        L += ["### Every single head (evaluation windows)", "",
              "| head | ΔCE novel | ΔCE induction | DiD ΔCE (adj.) | DiD ΔKL4 (adj.) | DiD Δmass (adj.) |",
              "|---|---:|---:|---:|---:|---:|"]
        for k, e in A["single"].items():
            L.append(f"| {k} | {e['ce']['novel'][0]:+.3f} | {e['ce']['induction'][0]:+.3f} | {ci(e['ce']['did'])} | "
                     f"{ci(e['kl_4']['did'])} | {ci(e['mass']['did'])} |")
        if "heads" in R:
            H = R["heads"]
            x = np.asarray(H["natural"]["ind_ratio"]).reshape(-1)
            ys = np.array([A["single"][hn(*h)]["ce"]["did"][0] for h in HEADS])
            sel = np.array([H["sel_ablate"][hn(*h)]["did"][0] for h in HEADS])
            L += ["", f"Across the 16 heads, Spearman ρ(natural induction ratio, eval DiD ΔCE) = "
                  f"{spearman(x, ys):+.2f}; ρ(selection DiD, eval DiD) = {spearman(sel, ys):+.2f} "
                  "(how well the selection-set ranking replicates).", ""]
    if "ckpt" in R:
        rows = R["ckpt"]
        L += ["## 4.4 Over training", "", "![checkpoints](checkpoints.png)", "",
              "First 32 evaluation windows; induction ratios on 16 selection windows.", "",
              "| step | CE | max L1 nat. induction ×unif | max synth. induction | synth. loss copy 1 / copy 2 | "
              "Δ novel | Δ repeat | Δ induction | DiD Δ (adj.) |", "|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
        for r in rows:
            L.append(f"| {r['step']} | {r['ce']:.2f} | {np.max(r['ind_ratio'][1]):.2f} | {np.max(r['syn_induction']):.3f} | "
                     f"{r['synthetic_loss']['rep1']:.2f} / {r['synthetic_loss']['rep2']:.2f} | "
                     f"{r['delta']['novel']:+.2f} | {r['delta']['repeat']:+.2f} | {r['delta']['induction']:+.2f} | "
                     f"{ci(r['delta_did'], '{:+.2f}')} |")
        L.append("")
    out.write_text("\n".join(L), encoding="utf-8")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- main


def load_tables(windows):
    """Reuse exp2's n-gram cache when it exists (same windows), else build our own (orders 2-4)."""
    if (CACHE_DIR / f"exp2_val{N_WINDOWS}" / "done.json").exists():
        ng, _ = cached_ngram_logprobs(windows, f"exp2_val{N_WINDOWS}")
    else:
        ng, _ = cached_ngram_logprobs(windows, f"exp4_val{N_WINDOWS}", orders=ORDERS)
    return {n: ng[n] for n in ORDERS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=ALL_STAGES)
    stages = ap.parse_args().stages.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / "results.json"
    R = json.loads(res_path.read_text()) if res_path.exists() else {}

    def save(key, val):
        R[key] = to_json(val)
        res_path.write_text(json.dumps(R, indent=1))

    tok = load_tokenizer()
    eos_id = tok.convert_tokens_to_ids(EOS)
    unigram = np.bincount(np.asarray(load_tokens("val")), minlength=N_VOCAB)
    windows = val_windows(N_WINDOWS, seed=EVAL_SEED)
    sel_windows = val_windows(N_WINDOWS, seed=SEL_SEED)
    f, f_sel = position_features(windows, unigram), position_features(sel_windows, unigram)
    freq_edges = np.quantile(f["tgt_freq"], [0.2, 0.4, 0.6, 0.8])
    syn_x = synthetic_tokens(eos_id, unigram)
    print("Loading n-gram tables (built and cached on first run)...")
    ng = load_tables(windows)
    ngs = ngram_position_stats(windows, ng)
    model = load_model()
    means = mean_acts(model, val_windows(N_WINDOWS, seed=MEAN_SEED), [z_name(0), z_name(1)])

    if "corr" in stages:
        print("4.1 correlational")
        base = run(model, windows, ng)
        save("corr", stage_corr(f, base, ngs, freq_edges, tok, windows))
        np.savez_compressed(OUT / "positions.npz", cat=f["cat"], dist=f["dist"], t=f["t"], tgt_freq=f["tgt_freq"],
                            ce_tf=base["ce"], ce_4=ngs["ce"][4], ce_3=ngs["ce"][3], ce_2=ngs["ce"][2],
                            kl_4=base["kl"][4], mass_tf=base["mass"], mass_4=ngs["mass"])
    if "heads" in stages:
        print("4.2 head scores")
        save("heads", stage_heads(model, sel_windows, f_sel, freq_edges, means, syn_x))
        print(f"  set A: {R['heads']['set_A']}  set B: {R['heads']['set_B']}")
    if "ablate" in stages:
        print("4.3 ablations")
        save("ablate", stage_ablate(model, windows, ng, f, freq_edges, means, R["heads"], ngs, syn_x))
    if "ckpt" in stages:
        print("4.4 checkpoints")
        save("ckpt", stage_ckpt(windows, sel_windows, f, f_sel, ngs, freq_edges, syn_x))

    if "corr" in R:
        plot_corr(R["corr"], OUT / "correlational.png")
    if "heads" in R:
        plot_heads(R["heads"], R.get("ablate"), OUT / "head_scores.png")
    if "ablate" in R:
        plot_ablation(R["ablate"], OUT / "ablation.png")
    if "ckpt" in R:
        plot_ckpt(R["ckpt"], R["heads"]["set_A"], OUT / "checkpoints.png")
    write_report(R, OUT / "REPORT.md")
    print(f"\nDone -> {OUT}")


if __name__ == "__main__":
    main()
