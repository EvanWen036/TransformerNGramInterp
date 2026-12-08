"""Shared stuff for the phase 2 (mech interp) experiments.

The yardstick everywhere is KL(transformer || k-gram) on the same val positions.
Typical use:

    model = load_model()
    lms = load_ngrams()
    windows = val_windows()
    ng_logp = ngram_logprobs(lms, windows)        # slow-ish, do it once
    means = mean_acts(model, val_windows(seed=1), ["blocks.0.hook_attn_out"])
    res = kl_to_ngram(model, windows, ng_logp, hooks=ablate(means, ["blocks.0.hook_attn_out"]))
    res["kl"][2].mean()
"""
from __future__ import annotations

import numpy as np
import torch

from .analyze import contexts_for
from .common import CKPT_DIR, DATA_DIR, load_tokens
from .model import load_checkpoint
from .ngram import KneserNeyLM, NGramCounts

RUN_DIR = CKPT_DIR / "l2_d256"
N_CTX = 256
FIRST = 2  # first position where the 4-gram has a full context (same as analyze.py)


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


def mean_acts(model, windows, names):
    """Mean activation of each hook over every batch item and position."""
    _, cache = model.run_with_cache(torch.from_numpy(windows[:, :-1]), names_filter=lambda n: n in names)
    return {name: cache[name].mean(dim=(0, 1)) for name in names}


def ablate(means, names):
    """Hooks that replace each named activation with its mean."""
    def make_hook(mean):
        def hook(act, hook):
            act[:] = mean
            return act
        return hook
    return [(name, make_hook(means[name])) for name in names]


@torch.no_grad()
def kl_to_ngram(model, windows, ng_logp, hooks=()):
    """Run the model (with hooks) -> {"ce": [P], "kl": {order: [P]}} per position."""
    X = torch.from_numpy(windows[:, :-1])
    Y = torch.from_numpy(windows[:, 1:])
    logits = model.run_with_hooks(X, fwd_hooks=list(hooks))
    logp = torch.log_softmax(logits[:, FIRST:].float(), -1).reshape(-1, logits.shape[-1])
    tgt = Y[:, FIRST:].reshape(-1)
    p = logp.exp()
    return {
        "ce": -logp[torch.arange(len(tgt)), tgt].numpy(),
        "kl": {n: (p * (logp - ng)).sum(-1).numpy() for n, ng in ng_logp.items()},
    }
