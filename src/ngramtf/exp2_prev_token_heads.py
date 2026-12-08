"""Experiment 2: do previous-token heads build the n-gram context?

    uv run python -m ngramtf.exp2_prev_token_heads                    # everything
    uv run python -m ngramtf.exp2_prev_token_heads --stages patch,path # just some stages

To act like a 3-gram at position t the model needs token t-1 at t; for a 4-gram also t-2.
Stages (each saves into results.json, so stages can be rerun alone):
  attn    2.1  every head's attention by offset (0, -1, -2, -3, sinks), final checkpoint
  comp    2.2  L0 -> L1 composition scores (weights only) vs. random matrices
  ablate  2.3  mean-ablate each head, the layers, top-k heads vs. random groups, resample check
  split   2.4  ablation effects split by n-gram disagreement and context frequency
  patch   2.5  activation patching on minimal pairs mined from val (swap t-2, or swap t-1)
  path    2.6  path patching for the top patched heads: which route does their output take?
  ckpt    2.7  attention scores + head ablations at every checkpoint

Writes results/l2_d256/exp2/ (REPORT.md, results.json, *.png).
The n-gram tables are cached in data/interp_cache/exp2_val64/ (~1.1 GB on disk).
"""
import argparse
import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import ORDER_COLORS, TEXT, TEXT2, list_checkpoints, setup_axes
from .common import EOS, RESULTS_DIR, load_tokenizer, load_tokens
from .interp import (FIRST, N_CTX, RUN_DIR, ablate_heads, bootstrap_ci, cached_ngram_logprobs, kl_to_ngram,
                     load_model, mean_acts, ngram_disagreement, resample_heads, val_windows, z_name)

OUT = RESULTS_DIR / "l2_d256" / "exp2"
N_WINDOWS = 64          # same windows as exp1 (val_windows(64, seed=0))
N_ATTN_WINDOWS = 32     # attention statistics
N_RANDOM = 25           # random head groups per group size
N_CAND, N_PAIRS = 1500, 256  # minimal-pair candidates mined / kept (largest n-gram difference)
N_L, N_H = 2, 8
HEADS = [(l, h) for l in range(N_L) for h in range(N_H)]
PER = N_CTX - FIRST
Q0 = 3                  # first query position where offsets 0..3 all exist
RELS = (-3, -2, -1, 0)  # patch positions relative to the predicting position t
ALL_STAGES = "attn,comp,ablate,split,patch,path,ckpt"
GREY = "#b5b5b5"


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
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ----------------------------------------------------------------------------- 2.1 attention


@torch.no_grad()
def attention_stats(model, windows, eos_id, batch=8):
    """Per head ([layer, head, ...] arrays): mean attention at offsets 0..3; attention on sinks
    (EOS tokens and the window's first token, when further back than offset 3); offset attention
    as a share of non-sink attention; the most common argmax offset and how often it is the argmax."""
    T = N_CTX
    off = torch.arange(T)[:, None] - torch.arange(T)[None, :]
    s_off = torch.zeros(N_L, N_H, 4, dtype=torch.float64)
    s_renorm = torch.zeros_like(s_off)
    s_sink = torch.zeros(N_L, N_H, dtype=torch.float64)
    hist = torch.zeros(N_L, N_H, T, dtype=torch.float64)
    nq = 0
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(windows[i : i + batch, :-1])
        _, cache = model.run_with_cache(x, names_filter=lambda n: n.endswith("hook_pattern"))
        sinkmask = (((x[:, None, :] == eos_id) | (torch.arange(T) == 0)) & (off > 3))[:, Q0:]  # [b, q, k]
        for l in range(N_L):
            pat = cache[f"blocks.{l}.attn.hook_pattern"].double()  # [b, h, q, k]
            diag = torch.stack([pat.diagonal(offset=-d, dim1=2, dim2=3)[..., Q0 - d:] for d in range(4)], -1)
            sink = (pat[:, :, Q0:] * sinkmask[:, None]).sum(-1)  # [b, h, q]
            s_off[l] += diag.sum((0, 2))
            s_renorm[l] += (diag / (1 - sink).clamp_min(1e-6)[..., None]).sum((0, 2))
            s_sink[l] += sink.sum((0, 2))
            am_off = torch.arange(Q0, T) - pat[:, :, Q0:].argmax(-1)  # [b, h, q]
            hist[l] += torch.nn.functional.one_hot(am_off, T).double().sum((0, 2))
        nq += x.shape[0] * (T - Q0)
    mode = hist.argmax(-1)
    return {"offset": (s_off / nq).numpy(), "renorm": (s_renorm / nq).numpy(), "sink": (s_sink / nq).numpy(),
            "argmax_offset": mode.numpy(), "argmax_consistency": (hist.max(-1).values / nq).numpy()}


def ctx_score(attn):
    """How much a head looks like a fixed-offset (context-building) head: best share at offset 1-3."""
    return np.asarray(attn["renorm"])[:, :, 1:].max(-1)


# ----------------------------------------------------------------------------- 2.2 composition


@torch.no_grad()
def composition(model, n_random=200, seed=0):
    comp = {m: model.all_composition_scores(m)[0, :, 1, :].numpy() for m in "QKV"}  # [L0 head, L1 head]
    g = torch.Generator().manual_seed(seed)
    d, dh = model.cfg.d_model, model.cfg.d_head

    def rand_lowrank():
        return torch.randn(d, dh, generator=g) @ torch.randn(dh, d, generator=g)

    rs = []
    for _ in range(n_random):
        a, b = rand_lowrank(), rand_lowrank()
        rs.append(float((a @ b).norm() / (a.norm() * b.norm())))
    return {"scores": comp, "random_mean": float(np.mean(rs)), "random_p95": float(np.percentile(rs, 95))}


# ----------------------------------------------------------------------------- 2.3 / 2.4 ablation


def effect(base, res, n_windows, mask=None):
    out = {f"kl_{n}": bootstrap_ci(res["kl"][n] - base["kl"][n], n_windows, mask) for n in base["kl"]}
    out["ce"] = bootstrap_ci(res["ce"] - base["ce"], n_windows, mask)
    return out


def mean_effect(base, res):
    out = {f"kl_{n}": float((res["kl"][n] - base["kl"][n]).mean()) for n in base["kl"]}
    out["ce"] = float((res["ce"] - base["ce"]).mean())
    return out


def stage_ablate(model, windows, ng, means, attn):
    W = len(windows)
    run = lambda hooks=(): kl_to_ngram(model, windows, ng, hooks)
    base = run()
    R = {"base": {**{f"kl_{n}": float(v.mean()) for n, v in base["kl"].items()}, "ce": float(base["ce"].mean())}}

    print("  single heads")
    R["single"] = {hn(l, h): effect(base, run(ablate_heads(means, [(l, h)])), W) for l, h in HEADS}
    R["layers"] = {f"all L{l} heads": effect(base, run(ablate_heads(means, [(l, h) for h in range(N_H)])), W)
                   for l in range(N_L)}

    score = ctx_score(attn)
    ranked = sorted(HEADS, key=lambda lh: -score[lh])
    R["attn_ranked"] = [hn(*x) for x in ranked]
    rng = np.random.default_rng(0)
    R["groups"] = []
    for k in range(1, 5):
        print(f"  top-{k} vs {N_RANDOM} random groups")
        top = ranked[:k]
        rand = []
        for _ in range(N_RANDOM):
            g = [HEADS[i] for i in rng.choice(len(HEADS), k, replace=False)]
            rand.append({"heads": [hn(*x) for x in g], **mean_effect(base, run(ablate_heads(means, g)))})
        R["groups"].append({"k": k, "heads": [hn(*x) for x in top],
                            "top": effect(base, run(ablate_heads(means, top)), W), "random": rand})

    # context heads: ablating them makes the 4-gram fit reliably worse and hurts it more than the bigram fit
    s = R["single"]
    ctx = [h for h in s if s[h]["kl_4"][1] > 0 and s[h]["kl_4"][0] > s[h]["kl_2"][0]]
    ctx = sorted(ctx, key=lambda h: -s[h]["kl_4"][0])[:4] or R["attn_ranked"][:2]
    R["context_heads"] = ctx

    print("  resample check")
    R["resample"] = {}
    for g in [[parse_hn(h)] for h in ctx] + ([[parse_hn(h) for h in ctx]] if len(ctx) > 1 else []):
        key = "+".join(hn(*x) for x in g)
        R["resample"][key] = {"mean": effect(base, run(ablate_heads(means, g)), W),
                              "resample": effect(base, run(resample_heads(g)), W)}
    return R


def stage_split(model, windows, ng, info, means, ctx_heads):
    W = len(windows)
    d32, d43 = ngram_disagreement(ng, 3, 2), ngram_disagreement(ng, 4, 3)
    c4 = info["ctx_count"][4]
    masks = {
        "3-gram ≠ 2-gram (top 20%)": d32 >= np.quantile(d32, 0.8),
        "3-gram ≈ 2-gram (bottom 50%)": d32 <= np.quantile(d32, 0.5),
        "4-gram ≠ 3-gram (top 20%)": d43 >= np.quantile(d43, 0.8),
        "4-gram ≈ 3-gram (bottom 50%)": d43 <= np.quantile(d43, 0.5),
        "3-token context unseen in training": c4 == 0,
        "3-token context seen 1-99 times": (c4 >= 1) & (c4 < 100),
        "3-token context seen 100+ times": c4 >= 100,
    }
    base = kl_to_ngram(model, windows, ng)
    configs = {h: [parse_hn(h)] for h in ctx_heads}
    configs.update({f"all L{l} heads": [(l, h) for h in range(N_H)] for l in range(N_L)})
    R = {"mask_frac": {k: float(m.mean()) for k, m in masks.items()}, "base": {}, "effects": {}}
    for k, m in masks.items():
        R["base"][k] = {f"kl_{n}": float(base["kl"][n][m].mean()) for n in base["kl"]}
    for name, heads in configs.items():
        print(f"  {name}")
        res = kl_to_ngram(model, windows, ng, ablate_heads(means, heads))
        R["effects"][name] = {k: effect(base, res, W, m) for k, m in masks.items()}
    return R


# ----------------------------------------------------------------------------- 2.5 / 2.6 patching


def mine_pairs(windows, eos_id, V, n_cand=N_CAND, seed=0):
    """Candidate minimal pairs at positions t of the eval windows.

    swap2: replace x[t-2] by another token c' such that (c', x[t-1], x[t]) also occurs in val.
           3-gram context is unchanged, 4-gram context changes.
    swap1: replace x[t-1] by a' such that (a', x[t]) occurs in val. 2-gram context unchanged.
    One token is swapped, so every position stays aligned. Returns the n-gram contexts to score.
    """
    val = np.asarray(load_tokens("val"), dtype=np.int64)
    tri_k, tri_c = np.unique((val[1:-1] * V + val[2:]) * V + val[:-2], return_counts=True)  # (a, b | c before)
    bi_k, bi_c = np.unique(val[1:] * V + val[:-1], return_counts=True)                     # (b | a before)

    def best_alt(keys, cnts, suffix, exclude):
        lo, hi = np.searchsorted(keys, suffix * V), np.searchsorted(keys, (suffix + 1) * V)
        prev, c = keys[lo:hi] % V, cnts[lo:hi].copy()
        c[(prev == exclude) | (prev == eos_id)] = 0
        j = c.argmax() if len(c) else -1
        return (int(prev[j]), int(c[j])) if len(c) and c[j] >= 2 else (None, 0)

    X = windows[:, :-1]
    cand = [(w, t) for w in range(len(X)) for t in range(5, N_CTX)]
    order = np.random.default_rng(seed).permutation(len(cand))
    tasks = {"swap2": [], "swap1": []}
    for i in order:
        w, t = cand[i]
        c, a, b = X[w, t - 2], X[w, t - 1], X[w, t]
        if eos_id in (c, a, b):
            continue
        if len(tasks["swap2"]) < n_cand:
            alt, _ = best_alt(tri_k, tri_c, a * V + b, c)
            if alt is not None:
                tasks["swap2"].append((w, t, alt))
        if len(tasks["swap1"]) < n_cand:
            alt, _ = best_alt(bi_k, bi_c, b, a)
            if alt is not None:
                tasks["swap1"].append((w, t, alt))
        if all(len(v) >= n_cand for v in tasks.values()):
            break
    out = {k: np.array(v, dtype=np.int64) for k, v in tasks.items()}
    s2, s1 = out["swap2"], out["swap1"]
    ctx = {
        "s2_clean": {4: np.stack([X[s2[:, 0], s2[:, 1] - 2], X[s2[:, 0], s2[:, 1] - 1], X[s2[:, 0], s2[:, 1]]], 1)},
        "s2_corr": {4: np.stack([s2[:, 2], X[s2[:, 0], s2[:, 1] - 1], X[s2[:, 0], s2[:, 1]]], 1)},
        "s1_clean": {3: np.stack([X[s1[:, 0], s1[:, 1] - 1], X[s1[:, 0], s1[:, 1]]], 1)},
        "s1_corr": {3: np.stack([s1[:, 2], X[s1[:, 0], s1[:, 1]]], 1)},
    }
    return out, ctx


def task_data(task, pairs, info, windows, tok=None):
    """Keep the N_PAIRS candidates whose clean vs. corrupted n-gram distributions differ most."""
    order, pre, swap = (4, "s2", 2) if task == "swap2" else (3, "s1", 1)
    lc, lr = info["extra"][f"{pre}_clean"][order], info["extra"][f"{pre}_corr"][order]
    kl = (np.exp(lc) * (lc - lr)).sum(-1)
    keep = np.sort(np.argsort(-kl)[:N_PAIRS])
    p = pairs[task][keep]
    Xc = windows[p[:, 0], :-1].copy()
    Xr = Xc.copy()
    Xr[np.arange(len(p)), p[:, 1] - swap] = p[:, 2]
    ex = []
    if tok is not None:
        for i in range(6):
            w, t, alt = p[i]
            ctx = windows[w, t - 3 : t + 1]
            ex.append({"clean": tok.decode(ctx.tolist()),
                       "corrupt": tok.decode(np.r_[ctx[: 3 - swap], alt, ctx[4 - swap :]].tolist())})
    return {"Xc": Xc, "Xr": Xr, "t": p[:, 1], "d_lp": (lr[keep] - lc[keep]).astype(np.float32),
            "ngram_kl": float(kl[keep].mean()), "order": order, "examples": ex}


@torch.no_grad()
def pair_metric(model, X, t, d_lp, hooks_fn=None, batch=32):
    """m = KL(p || n-gram_clean) - KL(p || n-gram_corrupt) at position t (= E_p[log ng_corr - log ng_clean]).
    Low (negative) when the model's prediction matches the clean context's n-gram."""
    out = []
    for i in range(0, len(X), batch):
        tt = t[i : i + batch]
        x = torch.from_numpy(X[i : i + batch, : tt.max() + 1])
        hk = hooks_fn(i, i + len(x)) if hooks_fn else []
        logits = model.run_with_hooks(x, fwd_hooks=hk) if hk else model(x)
        p = torch.softmax(logits[torch.arange(len(x)), torch.from_numpy(tt)].float(), -1)
        out.append((p * torch.from_numpy(d_lp[i : i + batch])).sum(-1))
    return torch.cat(out).numpy()


GATHER = ["blocks.0.hook_resid_pre", "blocks.1.hook_resid_pre", "blocks.0.hook_attn_out", "blocks.0.hook_mlp_out",
          "blocks.1.hook_mlp_out", z_name(0), z_name(1)]


@torch.no_grad()
def gather_acts(model, X, t, batch=32):
    """Activations at positions t + RELS for every pair: {hook: [N, len(RELS), ...]}."""
    out = {n: [] for n in GATHER}
    for i in range(0, len(X), batch):
        tt = torch.from_numpy(t[i : i + batch])
        x = torch.from_numpy(X[i : i + batch, : int(tt.max()) + 1])
        _, cache = model.run_with_cache(x, names_filter=lambda n: n in GATHER)
        pos, bi = tt[:, None] + torch.tensor(RELS), torch.arange(len(x))[:, None]
        for n in GATHER:
            out[n].append(cache[n][bi, pos].clone())
    return {n: torch.cat(v) for n, v in out.items()}


def patch_fn(name, head, rel, src, t):
    """Hooks (per batch of pairs) that write the source activation at position t + rel."""
    r = RELS.index(rel)

    def hooks_fn(i0, i1):
        pos = torch.from_numpy(t[i0:i1]) + rel

        def hook(act, hook):
            b = torch.arange(act.shape[0])
            if head is None:
                act[b, pos] = src[i0:i1, r]
            else:
                act[b, pos, head] = src[i0:i1, r, head]
            return act
        return [(name, hook)]
    return hooks_fn


def add_fn(names, delta, rel, t):
    """Hooks that add delta[i] ([N, d_model]) at position t + rel to the given hook points only."""
    def hooks_fn(i0, i1):
        pos = torch.from_numpy(t[i0:i1]) + rel
        d = delta[i0:i1]

        def hook(act, hook):
            b = torch.arange(act.shape[0])
            act[b, pos] += d[:, None, :] if act.ndim == 4 else d  # hook_attn_in is [b, pos, head, d_model]
            return act
        return [(n, hook) for n in names]
    return hooks_fn


def norm_effect(m, m_clean, m_corr, n_boot=1000, seed=0):
    """(effect, lo, hi): how far the patch moves the metric from clean (0) to corrupted (1)."""
    idx = np.random.default_rng(seed).integers(0, len(m), size=(n_boot, len(m)))
    stat = lambda ix: (m[ix].mean(-1) - m_clean[ix].mean(-1)) / (m_corr[ix].mean(-1) - m_clean[ix].mean(-1))
    return float(stat(np.arange(len(m)))), *map(float, np.percentile(stat(idx), [2.5, 97.5]))


def patch_sites():
    sites = [("embed", "blocks.0.hook_resid_pre", None, r) for r in RELS]
    sites += [("resid after L0", "blocks.1.hook_resid_pre", None, r) for r in RELS]
    sites += [("attn 0 (all heads)", "blocks.0.hook_attn_out", None, r) for r in RELS[1:]]
    sites += [(hn(0, h), z_name(0), h, r) for h in range(N_H) for r in RELS[1:]]
    sites += [("MLP 0", "blocks.0.hook_mlp_out", None, r) for r in RELS[1:]]
    sites += [(hn(1, h), z_name(1), h, 0) for h in range(N_H)]
    sites += [("MLP 1", "blocks.1.hook_mlp_out", None, 0)]
    return sites


def stage_patch(model, tasks):
    R = {}
    for task, d in tasks.items():
        print(f"  {task}: {len(d['t'])} pairs")
        m_clean = pair_metric(model, d["Xc"], d["t"], d["d_lp"])
        m_corr = pair_metric(model, d["Xr"], d["t"], d["d_lp"])
        src = gather_acts(model, d["Xr"], d["t"])
        rows = []
        for label, name, head, rel in patch_sites():
            m = pair_metric(model, d["Xc"], d["t"], d["d_lp"], patch_fn(name, head, rel, src[name], d["t"]))
            rows.append({"site": label, "rel": rel, "effect": norm_effect(m, m_clean, m_corr)})
        R[task] = {"n_pairs": len(d["t"]), "ngram_kl": d["ngram_kl"], "order": d["order"],
                   "model_gap": float((m_corr - m_clean).mean()), "examples": d["examples"], "sites": rows}
    return R


def stage_path(model, tasks, patch_res, top=3):
    """For the top head sites of each task, split the patch effect by where the head's output goes."""
    model.set_use_attn_in(True)
    model.set_use_hook_mlp_in(True)
    R = {}
    try:
        for task, d in tasks.items():
            m_clean = pair_metric(model, d["Xc"], d["t"], d["d_lp"])
            m_corr = pair_metric(model, d["Xr"], d["t"], d["d_lp"])
            src, cln = gather_acts(model, d["Xr"], d["t"]), gather_acts(model, d["Xc"], d["t"])
            heads = [r for r in patch_res[task]["sites"] if r["site"].startswith("L")]
            heads = sorted(heads, key=lambda r: -r["effect"][0])[:top]
            R[task] = []
            for r in heads:
                l, h = parse_hn(r["site"])
                ri = RELS.index(r["rel"])
                with torch.no_grad():  # the head's change in the residual stream, [N, d_model]
                    delta = (src[z_name(l)][:, ri, h] - cln[z_name(l)][:, ri, h]) @ model.W_O[l, h]
                paths = {"total (patch z)": patch_fn(z_name(l), h, r["rel"], src[z_name(l)], d["t"]),
                         "direct to logits": add_fn(["blocks.1.hook_resid_post"], delta, r["rel"], d["t"])}
                if l == 0:
                    paths["into MLP 0"] = add_fn(["blocks.0.hook_mlp_in"], delta, r["rel"], d["t"])
                    paths["into L1 attention (q/k/v)"] = add_fn(["blocks.1.hook_attn_in"], delta, r["rel"], d["t"])
                paths["into MLP 1"] = add_fn(["blocks.1.hook_mlp_in"], delta, r["rel"], d["t"])
                out = {}
                for pname, fn in paths.items():
                    if r["rel"] != 0 and pname in ("direct to logits", "into MLP 1"):
                        continue  # output at an earlier position only reaches t through L1 attention
                    out[pname] = norm_effect(pair_metric(model, d["Xc"], d["t"], d["d_lp"], fn), m_clean, m_corr)
                R[task].append({"site": r["site"], "rel": r["rel"], "paths": out})
                print(f"  {task} {r['site']}@{r['rel']}: " + ", ".join(f"{k} {v[0]:.2f}" for k, v in out.items()))
    finally:
        model.set_use_attn_in(False)
        model.set_use_hook_mlp_in(False)
    return R


# ----------------------------------------------------------------------------- 2.7 checkpoints


def stage_ckpt(windows, ng, eos_id, ctx_heads, n_win=32):
    ng_sub = {n: v[: n_win * PER] for n, v in ng.items()}
    w = windows[:n_win]
    mean_w = val_windows(16, seed=1)
    configs = {h: [parse_hn(h)] for h in ctx_heads}
    configs["all L0 heads"] = [(0, h) for h in range(N_H)]
    rows = []
    for step, path in list_checkpoints(RUN_DIR):
        m = load_model(path)
        a = attention_stats(m, windows[:16], eos_id)
        mu = mean_acts(m, mean_w, [z_name(0), z_name(1)])
        base = kl_to_ngram(m, w, ng_sub)
        abl = {k: mean_effect(base, kl_to_ngram(m, w, ng_sub, ablate_heads(mu, g))) for k, g in configs.items()}
        rows.append({"step": step, "renorm": a["renorm"], "sink": a["sink"],
                     "base": {f"kl_{n}": float(v.mean()) for n, v in base["kl"].items()}, "ablate": abl})
        print(f"  step {step:5d}: " + " | ".join(f"{k} dKL4 {v['kl_4']:+.3f}" for k, v in abl.items()))
    return rows


# ----------------------------------------------------------------------------- plots


def plot_attention(attn, out):
    cols = ["self (0)", "−1", "−2", "−3"]
    M = np.asarray(attn["renorm"]).reshape(N_L * N_H, 4)
    sink = np.asarray(attn["sink"]).reshape(-1)
    fig, ax = plt.subplots(figsize=(6.2, 7))
    ax.imshow(np.c_[M, sink], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j, v in enumerate(np.r_[M[i], sink[i]]):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else TEXT)
    ax.set_xticks(range(5), cols + ["sink (raw)"])
    ax.set_yticks(range(N_L * N_H), [hn(l, h) for l, h in HEADS])
    ax.axhline(N_H - 0.5, color="white", lw=3)
    ax.set_title("Attention by offset (share of non-sink attention)", loc="left", fontsize=11, color=TEXT, pad=10)
    ax.tick_params(colors=TEXT2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_single(abl, out):
    names = [hn(l, h) for l, h in HEADS]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4))
    for j, n in enumerate((2, 3, 4)):
        v = np.array([abl["single"][h][f"kl_{n}"] for h in names])
        ax.bar(x + (j - 1) * 0.27, v[:, 0], 0.27, color=ORDER_COLORS[n], label=f"KL to {n}-gram",
               yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], ecolor=TEXT2, capsize=1.5, error_kw={"lw": 0.8})
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x, names)
    setup_axes(ax, "Mean-ablating one head: change in KL (95% CI over windows)", "", "Δ KL (nats), + = worse fit")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_groups(abl, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, n in zip(axes, (2, 3, 4)):
        for g in abl["groups"]:
            r = [x[f"kl_{n}"] for x in g["random"]]
            ax.scatter(np.full(len(r), g["k"]) + np.random.default_rng(g["k"]).uniform(-0.12, 0.12, len(r)), r,
                       s=10, color=GREY, zorder=2)
            ax.scatter([g["k"]], [g["top"][f"kl_{n}"][0]], s=45, color=ORDER_COLORS[n], zorder=3)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks([1, 2, 3, 4])
        setup_axes(ax, f"KL to {n}-gram", "heads ablated (k)", "Δ KL (nats)" if n == 2 else "")
    axes[0].text(0.02, 0.97, "colour = top-k by attention score\ngrey = random k heads", transform=axes[0].transAxes,
                 va="top", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_patching(patch, out):
    fig, axes = plt.subplots(1, len(patch), figsize=(5.2 * len(patch), 8))
    for ax, (task, R) in zip(np.atleast_1d(axes), patch.items()):
        labels = list(dict.fromkeys(r["site"] for r in R["sites"]))
        M = np.full((len(labels), len(RELS)), np.nan)
        for r in R["sites"]:
            M[labels.index(r["site"]), RELS.index(r["rel"])] = r["effect"][0]
        ax.imshow(np.nan_to_num(M, nan=0), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if M[i, j] > 0.6 else TEXT)
        ax.set_xticks(range(len(RELS)), [f"t{r}" if r else "t" for r in RELS])
        ax.set_yticks(range(len(labels)), labels)
        swapped = "t−2" if task == "swap2" else "t−1"
        ax.set_title(f"Swap token {swapped}: share of effect moved by patching", loc="left", fontsize=10,
                     color=TEXT, pad=10)
        ax.tick_params(colors=TEXT2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_ckpt(rows, ctx_heads, out):
    steps = [r["step"] for r in rows]
    R = np.array([r["renorm"] for r in rows])  # [C, L, H, 4]
    colors = list(ORDER_COLORS.values()) + [TEXT2, "#7a5af8", "#0f766e"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, k in enumerate(ctx_heads):
        l, h = parse_hn(k)
        for d, ls in ((1, "-"), (2, "--")):
            ax1.plot(steps, R[:, l, h, d], ls, color=colors[i % len(colors)], lw=2 if d == 1 else 1.2,
                     label=f"{k} → −{d}")
    setup_axes(ax1, "Context heads' attention to offsets −1 / −2", "training step", "share of non-sink attention")
    ax1.set_xscale("symlog", linthresh=50)
    ax1.set_xlim(0, steps[-1] * 1.05)
    ax1.set_ylim(0, max(0.5, R[..., 1:3].max() * 1.1))
    ax1.legend(frameon=False, fontsize=8)
    for i, k in enumerate(list(ctx_heads) + ["all L0 heads"]):
        c = TEXT if k == "all L0 heads" else colors[i % len(colors)]
        ax2.plot(steps, [r["ablate"][k]["kl_4"] for r in rows], color=c, lw=2, label=f"{k}: KL to 4-gram")
        ax2.plot(steps, [r["ablate"][k]["kl_2"] for r in rows], "--", color=c, lw=1.2, label=f"{k}: KL to 2-gram")
    ax2.axhline(0, color=TEXT2, lw=0.8)
    setup_axes(ax2, "Effect of mean-ablating the heads, per checkpoint", "training step", "Δ KL (nats)")
    ax2.set_xscale("symlog", linthresh=50)
    ax2.set_xlim(0, steps[-1] * 1.05)
    ax2.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- report


def ci(v, fmt="{:+.3f}"):
    return f"{fmt.format(v[0])} [{fmt.format(v[1])}, {fmt.format(v[2])}]"


def write_report(R, out):
    L = ["# Experiment 2: previous-token heads and the n-gram context", "",
         f"Final checkpoint, {N_WINDOWS} val windows (same as exp1). Δ = ablated − clean; for KL, + means the "
         "model moved *away* from that n-gram. Brackets are 95% bootstrap CIs over windows (or pairs, for patching). "
         "Ablations replace a head's `hook_z` with its mean over separate val windows (`val_windows(seed=1)`).", ""]
    if "attn" in R:
        a = R["attn"]
        L += ["## 2.1 Attention by offset", "", "![attention](attention_offsets.png)", "",
              "Offsets are shares of non-sink attention (sink = EOS tokens and the window's first token, beyond "
              "offset 3); raw = unnormalised. Argmax = most common offset of the head's largest weight, and how often.",
              "", "| head | self | −1 | −2 | −3 | sink | −1 raw | −2 raw | argmax offset (consistency) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for l, h in HEADS:
            rn, o = a["renorm"][l][h], a["offset"][l][h]
            L.append(f"| {hn(l, h)} | {rn[0]:.2f} | {rn[1]:.2f} | {rn[2]:.2f} | {rn[3]:.2f} | {a['sink'][l][h]:.2f} "
                     f"| {o[1]:.2f} | {o[2]:.2f} | {a['argmax_offset'][l][h]} ({a['argmax_consistency'][l][h]:.0%}) |")
        L.append("")
    if "comp" in R:
        c = R["comp"]
        L += ["## 2.2 Composition scores (L0 head → L1 head)", "",
              f"Weight-based scores, LN ignored. Random low-rank matrices of the same shape: mean "
              f"{c['random_mean']:.3f}, 95th percentile {c['random_p95']:.3f}. Top pairs per type:", "",
              "| type | pair | score |", "|---|---|---:|"]
        for m in "QKV":
            S = np.array(c["scores"][m])
            for i in np.argsort(-S, axis=None)[:4]:
                a0, b1 = divmod(int(i), N_H)
                L.append(f"| {m} | {hn(0, a0)} → {hn(1, b1)} | {S[a0, b1]:.3f} |")
        L.append("")
    if "ablate" in R:
        A = R["ablate"]
        b = A["base"]
        L += ["## 2.3 Ablations", "",
              f"Clean model: CE {b['ce']:.3f}, KL to 1/2/3/4-gram {b['kl_1']:.3f} / {b['kl_2']:.3f} / "
              f"{b['kl_3']:.3f} / {b['kl_4']:.3f}.", "", "![single heads](head_ablation.png)", "",
              "| ablated | Δ KL 2-gram | Δ KL 3-gram | Δ KL 4-gram | Δ CE |", "|---|---:|---:|---:|---:|"]
        for k, e in list(A["single"].items()) + list(A["layers"].items()):
            L.append(f"| {k} | {ci(e['kl_2'])} | {ci(e['kl_3'])} | {ci(e['kl_4'])} | {ci(e['ce'])} |")
        L += ["", f"**Context heads** (ablating them reliably worsens the 4-gram fit, more than the bigram fit): "
              f"{', '.join(A['context_heads'])}.", "",
              "### Top-k heads by attention score vs. random groups of k", "", "![groups](groups.png)", "",
              f"Heads ranked by their best share of attention at offset −1/−2/−3: {', '.join(A['attn_ranked'])}. "
              f"{N_RANDOM} random groups per k. 'rank' = share of random groups with a smaller Δ.", "",
              "| k | top-k heads | Δ KL 3 (top-k) | random mean | rank | Δ KL 4 (top-k) | random mean | rank |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for g in A["groups"]:
            cells = []
            for n in (3, 4):
                r = np.array([x[f"kl_{n}"] for x in g["random"]])
                t = g["top"][f"kl_{n}"][0]
                cells += [f"{t:+.3f}", f"{r.mean():+.3f}", f"{(r < t).mean():.0%}"]
            L.append(f"| {g['k']} | {', '.join(g['heads'])} | " + " | ".join(cells) + " |")
        L += ["", "### Mean vs. resample ablation", "", "| heads | method | Δ KL 2 | Δ KL 3 | Δ KL 4 | Δ CE |",
              "|---|---|---:|---:|---:|---:|"]
        for k, v in A["resample"].items():
            for meth, e in v.items():
                L.append(f"| {k} | {meth} | {ci(e['kl_2'])} | {ci(e['kl_3'])} | {ci(e['kl_4'])} | {ci(e['ce'])} |")
        L.append("")
    if "split" in R:
        S = R["split"]
        L += ["## 2.4 Where the ablation effect lands", "",
              "Same ablations, averaged over subsets of positions. 'n-gram A ≠ n-gram B' = KL(A ‖ B) between the "
              "two KN models is in its top 20%: the extra context token changes the prediction.", ""]
        for name, eff in S["effects"].items():
            L += [f"**{name}**", "", "| positions | share | clean KL 3 | clean KL 4 | Δ KL 2 | Δ KL 3 | Δ KL 4 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
            for k, e in eff.items():
                bk = S["base"][k]
                L.append(f"| {k} | {S['mask_frac'][k]:.0%} | {bk['kl_3']:.2f} | {bk['kl_4']:.2f} | {ci(e['kl_2'])} "
                         f"| {ci(e['kl_3'])} | {ci(e['kl_4'])} |")
            L.append("")
    if "patch" in R:
        L += ["## 2.5 Activation patching on minimal pairs", "", "![patching](patching.png)", "",
              "Pairs mined from the eval windows: swap one token so the lower-order context is unchanged and the "
              "higher-order one changes (to a context that also occurs in val), keeping the pairs where the two KN "
              "distributions differ most. Metric at t: m = KL(model ‖ n-gram_clean) − KL(model ‖ n-gram_corrupt). "
              "Each cell patches one activation from the corrupted run into the clean run and reports "
              "(m_patched − m_clean) / (m_corrupt − m_clean): 1 = the patch carries the whole difference.", ""]
        for task, P in R["patch"].items():
            sw = "t−2 (4-gram context)" if task == "swap2" else "t−1 (3-gram context)"
            L += [f"### Swap {sw}", "",
                  f"{P['n_pairs']} pairs; mean KL between the clean and corrupted {P['order']}-gram distributions "
                  f"{P['ngram_kl']:.2f} nats; the model's m moves by {P['model_gap']:.2f} nats (clean → corrupt).",
                  "", "Examples (last 4 tokens, clean → corrupt): " +
                  "; ".join(f"`{e['clean']!r}` → `{e['corrupt']!r}`" for e in P["examples"]), "",
                  "| site | " + " | ".join(f"t{r}" if r else "t" for r in RELS) + " |", "|---|" + "---:|" * len(RELS)]
            by = {}
            for r in P["sites"]:
                by.setdefault(r["site"], {})[r["rel"]] = r["effect"]
            for s, d in by.items():
                L.append(f"| {s} | " + " | ".join(ci(d[r], "{:.2f}") if r in d else "" for r in RELS) + " |")
            L.append("")
    if "path" in R:
        L += ["## 2.6 Path patching: where the top heads' outputs go", "",
              "The head's change (corrupt − clean output, through W_O) is added only to the input of one "
              "downstream component; 'total' patches the head normally. Same normalisation as 2.5. "
              "Paths don't have to add up exactly (LayerNorm and MLPs are nonlinear).", "",
              "| task | head @ pos | path | effect |", "|---|---|---|---:|"]
        for task, rows in R["path"].items():
            for r in rows:
                for p, v in r["paths"].items():
                    L.append(f"| {task} | {r['site']} @ t{r['rel'] if r['rel'] else ''} | {p} | {ci(v, '{:.2f}')} |")
        L.append("")
    if "ckpt" in R:
        rows = R["ckpt"]
        ks = list(rows[0]["ablate"])
        L += ["## 2.7 Over training", "", "![checkpoints](checkpoints.png)", "",
              "Attention on the first 16 windows, ablations on the first 32, means from 16 separate windows.", "",
              "| step | KL 2 | KL 3 | KL 4 | " + " | ".join(f"{k}: Δ KL 2 / 3 / 4" for k in ks) + " |",
              "|---:|---:|---:|---:|" + "---|" * len(ks)]
        for r in rows:
            b = r["base"]
            L.append(f"| {r['step']} | {b['kl_2']:.2f} | {b['kl_3']:.2f} | {b['kl_4']:.2f} | " + " | ".join(
                f"{r['ablate'][k]['kl_2']:+.2f} / {r['ablate'][k]['kl_3']:+.2f} / {r['ablate'][k]['kl_4']:+.2f}"
                for k in ks) + " |")
        L.append("")
    out.write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------- main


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
    windows = val_windows(N_WINDOWS)
    print("Mining minimal pairs...")
    pairs, pair_ctx = mine_pairs(windows, eos_id, len(tok))
    print("Loading n-gram tables (built and cached on first run)...")
    ng, info = cached_ngram_logprobs(windows, f"exp2_val{N_WINDOWS}", extra_contexts=pair_ctx)
    model = load_model()
    means = mean_acts(model, val_windows(N_WINDOWS, seed=1), [z_name(0), z_name(1)])

    if "attn" in stages:
        print("2.1 attention by offset")
        save("attn", attention_stats(model, windows[:N_ATTN_WINDOWS], eos_id))
    if "comp" in stages:
        print("2.2 composition")
        save("comp", composition(model))
    if "ablate" in stages:
        print("2.3 ablations")
        save("ablate", stage_ablate(model, windows, ng, means, R["attn"]))
    if "split" in stages:
        print("2.4 splits")
        save("split", stage_split(model, windows, ng, info, means, R["ablate"]["context_heads"]))
    if "patch" in stages or "path" in stages:
        tasks = {t: task_data(t, pairs, info, windows, tok) for t in ("swap2", "swap1")}
        if "patch" in stages:
            print("2.5 patching")
            save("patch", stage_patch(model, tasks))
        if "path" in stages:
            print("2.6 path patching")
            save("path", stage_path(model, tasks, R["patch"]))
    if "ckpt" in stages:
        print("2.7 checkpoints")
        save("ckpt", stage_ckpt(windows, ng, eos_id, R["ablate"]["context_heads"]))

    if "attn" in R:
        plot_attention(R["attn"], OUT / "attention_offsets.png")
    if "ablate" in R:
        plot_single(R["ablate"], OUT / "head_ablation.png")
        plot_groups(R["ablate"], OUT / "groups.png")
    if "patch" in R:
        plot_patching(R["patch"], OUT / "patching.png")
    if "ckpt" in R:
        plot_ckpt(R["ckpt"], R["ablate"]["context_heads"], OUT / "checkpoints.png")
    write_report(R, OUT / "REPORT.md")
    print(f"\nDone -> {OUT}")


if __name__ == "__main__":
    main()
