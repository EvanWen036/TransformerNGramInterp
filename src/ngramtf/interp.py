"""Shared helpers for the interpretability experiments (exp1 to exp4).

Everything is measured with KL(transformer || k-gram) on the same val positions.
Typical use:

    model = load_model()
    lms = load_ngrams()
    windows = val_windows()
    ng_logp = ngram_logprobs(lms, windows)        # slow, do it once
    means = mean_acts(model, val_windows(seed=1), ["blocks.0.hook_attn_out"])
    res = kl_to_ngram(model, windows, ng_logp, hooks=ablate(means, ["blocks.0.hook_attn_out"]))
    res["kl"][2].mean()

Low-RAM variant (builds one KN model at a time and keeps the [P, V] tables on disk,
memory-mapped, under data/interp_cache/<tag>/):

    ng_logp, info = cached_ngram_logprobs(windows, "val64")
    res = kl_to_ngram(model, windows, ng_logp, hooks=ablate_heads(means, [(0, 3)]))
    bootstrap_ci(res["kl"][3] - base["kl"][3], len(windows))   # mean + 95% CI over windows
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .analyze import contexts_for
from .common import CKPT_DIR, DATA_DIR, load_tokens
from .model import load_checkpoint
from .ngram import KneserNeyLM, NGramCounts, encode

RUN_DIR = CKPT_DIR / "l2_d256"
N_CTX = 256
FIRST = 2  # first position where the 4-gram has a full context (same as analyze.py)
CACHE_DIR = DATA_DIR / "interp_cache"


def load_model(path=RUN_DIR / "final.pt"):
    model, _, _ = load_checkpoint(path, device="cpu", with_tokenizer=False)
    return model


def load_counts():
    return NGramCounts.load(DATA_DIR / "ngram_counts.npz")


def load_ngrams(counts=None, orders=(1, 2, 3, 4)):
    counts = counts or load_counts()
    return {n: KneserNeyLM(counts, n) for n in orders}


def val_windows(n_windows=64, seed=0):
    """Random val windows of N_CTX + 1 tokens (input = [:, :-1], targets = [:, 1:])."""
    val = load_tokens("val")
    starts = np.random.default_rng(seed).integers(0, len(val) - N_CTX - 1, size=n_windows)
    return np.stack([np.asarray(val[s : s + N_CTX + 1], dtype=np.int64) for s in starts])


def ngram_logprobs(lms, windows, chunk=2048):
    """{order: [P, V] float32 log-probs} for every scored position (P = n_windows * (N_CTX - FIRST))."""
    X = windows[:, :-1]
    out = {}
    for n, lm in lms.items():
        ctx = np.concatenate([contexts_for(x, n, FIRST) for x in X])
        parts = [lm.next_token_dist(ctx[i : i + chunk]) for i in range(0, len(ctx), chunk)]
        out[n] = torch.from_numpy(np.log(np.concatenate(parts))).float()
    return out


def cached_ngram_logprobs(windows, tag, orders=(1, 2, 3, 4), extra_contexts=None, chunk=2048):
    """Same tables as ngram_logprobs, but built one KN model at a time and stored on disk.

    Returns (ng_logp, info):
      ng_logp  {order: [P, V] float32 memmap}  (kl_to_ngram accepts these directly)
      info     {"ctx_count": {order: [P] training count of the (order-1)-token context},
                "extra": {name: {order: [N, V] float32 log-probs}}}
    extra_contexts = {name: {order: [N, order-1] int contexts}} scores additional contexts
    (e.g. counterfactual ones for patching) in the same pass. Change `tag` if they change.
    """
    d = CACHE_DIR / tag
    done = d / "done.json"
    if not done.exists():
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "windows.npy", windows)
        X = windows[:, :-1]
        ctx_all = {n: np.concatenate([contexts_for(x, n, FIRST) for x in X]) for n in orders}
        counts = load_counts()
        for n in orders:
            ctx_count = counts.count_keys(encode(ctx_all[n], counts.vocab_size), n - 1) if n > 1 \
                else np.full(len(ctx_all[n]), counts.counts[0].sum())
            np.save(d / f"ctx_count_{n}.npy", ctx_count)
        for n in orders:  # one model at a time: the high-order KN tables take GBs
            print(f"  building {n}-gram tables -> {d}")
            lm = KneserNeyLM(counts, n)
            ctx = ctx_all[n]
            out = np.lib.format.open_memmap(d / f"ng_logp_{n}.npy", mode="w+", dtype=np.float32,
                                            shape=(len(ctx), counts.vocab_size))
            for i in range(0, len(ctx), chunk):
                out[i : i + chunk] = np.log(np.maximum(lm.next_token_dist(ctx[i : i + chunk]), 1e-30))
            out.flush()
            del out
            for name, by_order in (extra_contexts or {}).items():
                if n in by_order:
                    c = by_order[n]
                    lp = np.concatenate([np.log(np.maximum(lm.next_token_dist(c[i : i + chunk]), 1e-30))
                                         for i in range(0, len(c), chunk)]).astype(np.float32)
                    np.save(d / f"extra_{name}_{n}.npy", lp)
            del lm
        del counts
        done.write_text(json.dumps({"orders": list(orders), "extra": {k: list(v) for k, v in
                                                                       (extra_contexts or {}).items()}}))
    assert np.array_equal(np.load(d / "windows.npy"), windows), f"{d} was built for other windows"
    meta = json.loads(done.read_text())
    ng = {n: np.load(d / f"ng_logp_{n}.npy", mmap_mode="r") for n in orders}
    info = {"ctx_count": {n: np.load(d / f"ctx_count_{n}.npy") for n in orders},
            "extra": {name: {int(n): np.load(d / f"extra_{name}_{n}.npy") for n in ns}
                      for name, ns in meta["extra"].items()}}
    return ng, info


def ngram_disagreement(ng_logp, hi, lo, chunk=4096):
    """Per position KL(hi-gram || lo-gram): large where the extra context token changes the prediction."""
    a_all, b_all = ng_logp[hi], ng_logp[lo]
    out = np.empty(len(a_all), np.float32)
    for i in range(0, len(out), chunk):
        a, b = np.asarray(a_all[i : i + chunk]), np.asarray(b_all[i : i + chunk])
        out[i : i + chunk] = (np.exp(a) * (a - b)).sum(-1)
    return out


@torch.no_grad()
def mean_acts(model, windows, names, batch=16):
    """Mean activation of each hook over every batch item and position."""
    sums, n = {}, 0
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(windows[i : i + batch, :-1])
        _, cache = model.run_with_cache(x, names_filter=lambda name: name in names)
        for name in names:
            s = cache[name].double().sum(dim=(0, 1))
            sums[name] = sums[name] + s if name in sums else s
        n += x.shape[0] * x.shape[1]
    return {name: (s / n).float() for name, s in sums.items()}


def ablate(means, names):
    """Hooks that replace each named activation with its mean."""
    def make_hook(mean):
        def hook(act, hook):
            act[:] = mean
            return act
        return hook
    return [(name, make_hook(means[name])) for name in names]


def z_name(layer):
    return f"blocks.{layer}.attn.hook_z"


def _by_layer(heads):
    out = {}
    for l, h in heads:
        out.setdefault(int(l), []).append(int(h))
    return out


def ablate_heads(means, heads):
    """Mean-ablate individual heads: [(layer, head), ...]. Needs means for z_name(layer) ([n_heads, d_head])."""
    def make_hook(hs, mean):
        def hook(z, hook):
            z[:, :, hs] = mean[hs]
            return z
        return hook
    return [(z_name(l), make_hook(hs, means[z_name(l)])) for l, hs in _by_layer(heads).items()]


def resample_heads(heads):
    """Resample-ablate heads: each window gets the head's output from another window in the batch
    (a real activation from unrelated text, same position). Needs batch > 1 in kl_to_ngram."""
    def make_hook(hs):
        def hook(z, hook):
            z[:, :, hs] = z.roll(1, dims=0)[:, :, hs]
            return z
        return hook
    return [(z_name(l), make_hook(hs)) for l, hs in _by_layer(heads).items()]


def _rows(table, sl):
    t = table[sl]
    return t if isinstance(t, torch.Tensor) else torch.from_numpy(np.asarray(t))


@torch.no_grad()
def kl_to_ngram(model, windows, ng_logp, hooks=(), batch=8):
    """Run the model (with hooks) -> {"ce": [P], "kl": {order: [P]}} per position.

    Runs `batch` windows at a time. `hooks` is a list of (name, fn), or a function
    (w0, w1) -> list for hooks that depend on which windows are in the batch.
    `ng_logp` values can be torch tensors or (memory-mapped) numpy arrays.
    """
    W, per = len(windows), windows.shape[1] - 1 - FIRST
    out = {"ce": np.empty(W * per, np.float32), "kl": {n: np.empty(W * per, np.float32) for n in ng_logp}}
    for w0 in range(0, W, batch):
        w1 = min(W, w0 + batch)
        sl = slice(w0 * per, w1 * per)
        X = torch.from_numpy(windows[w0:w1, :-1])
        tgt = torch.from_numpy(windows[w0:w1, 1:][:, FIRST:].reshape(-1))
        hk = hooks(w0, w1) if callable(hooks) else list(hooks)
        logits = model.run_with_hooks(X, fwd_hooks=hk) if hk else model(X)
        logp = torch.log_softmax(logits[:, FIRST:].float(), -1).reshape(-1, logits.shape[-1])
        p = logp.exp()
        neg_ent = (p * logp).sum(-1)
        out["ce"][sl] = -logp[torch.arange(len(tgt)), tgt].numpy()
        for n, ng in ng_logp.items():
            out["kl"][n][sl] = (neg_ent - (p * _rows(ng, sl)).sum(-1)).numpy()
    return out


def bootstrap_ci(values, n_windows, mask=None, n_boot=1000, seed=0):
    """(mean, lo, hi): mean of `values` over (masked) positions, 95% CI from resampling whole
    windows (positions in the same window aren't independent). Positions must be window-major."""
    values = np.asarray(values, np.float64)
    m = np.ones(len(values), bool) if mask is None else np.asarray(mask, bool)
    w = np.repeat(np.arange(n_windows), len(values) // n_windows)
    sums = np.bincount(w, weights=np.where(m, values, 0.0), minlength=n_windows)
    cnts = np.bincount(w, weights=m.astype(float), minlength=n_windows)
    idx = np.random.default_rng(seed).integers(0, n_windows, size=(n_boot, n_windows))
    stats = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return float(sums.sum() / max(cnts.sum(), 1)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
