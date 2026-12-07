"""Count-based n-gram language models with interpolated Kneser-Ney smoothing.

Everything is vectorised with numpy so it scales to the full TinyStories corpus.

Encoding: an n-gram (t_1, ..., t_k) over a vocabulary of size V is stored as the
int64 key  t_1*V^(k-1) + ... + t_k.  Keys are kept sorted, which gives us:
  * key // V        -> key of the context (t_1..t_{k-1}); also sorted, so every
                       continuation of a context lives in one contiguous slice;
  * key %  V^(k-1)  -> key of the suffix (t_2..t_k), used for continuation counts.

Workflow:
    counts = NGramCounts.from_tokens(train_tokens, vocab_size=V, max_order=5)
    counts.save("data/ngram_counts.npz")
    lm = KneserNeyLM(counts, order=3)
    lm.next_token_dist(contexts)   # [B, V] full distributions (for comparing to a transformer)
    lm.log_prob(contexts, targets) # [B] log p(target | context)
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm


def encode(windows: np.ndarray, V: int) -> np.ndarray:
    """[B, k] token array -> [B] int64 keys. k may be 0 (all keys are 0)."""
    windows = np.asarray(windows)
    key = np.zeros(windows.shape[0], dtype=np.int64)
    for i in range(windows.shape[1]):
        key = key * V + windows[:, i].astype(np.int64)
    return key


def decode(key: int, k: int, V: int) -> tuple[int, ...]:
    out = []
    for _ in range(k):
        key, t = divmod(int(key), V)
        out.append(t)
    return tuple(reversed(out))


def _merge(ka: np.ndarray, ca: np.ndarray, kb: np.ndarray, cb: np.ndarray):
    keys, inv = np.unique(np.concatenate([ka, kb]), return_inverse=True)
    counts = np.bincount(inv, weights=np.concatenate([ca, cb]), minlength=len(keys))
    return keys, counts.astype(np.int64)


# --------------------------------------------------------------------------- counts


class NGramCounts:
    """Raw counts of every k-gram, k = 1..max_order, as sorted (keys, counts) arrays."""

    def __init__(self, vocab_size: int, keys: list[np.ndarray], counts: list[np.ndarray]):
        self.vocab_size = int(vocab_size)
        self.keys = keys      # keys[k-1]   -> sorted int64 keys of all observed k-grams
        self.counts = counts  # counts[k-1] -> matching int64 counts

    @property
    def max_order(self) -> int:
        return len(self.keys)

    @classmethod
    def from_tokens(cls, tokens: np.ndarray, vocab_size: int, max_order: int,
                    chunk_size: int = 50_000_000, verbose: bool = True) -> "NGramCounts":
        assert vocab_size ** max_order < 2**63, "n-gram keys would overflow int64; lower max_order"
        N = len(tokens)
        all_keys, all_counts = [], []
        for k in range(1, max_order + 1):
            keys = np.zeros(0, np.int64)
            counts = np.zeros(0, np.int64)
            starts = range(0, max(N - k + 1, 0), chunk_size)
            for s in tqdm(starts, desc=f"count {k}-grams", disable=not verbose):
                # overlap by k-1 so windows that straddle chunk boundaries are counted exactly once
                chunk = np.asarray(tokens[s : s + chunk_size + k - 1])
                ck, cc = np.unique(encode(sliding_window_view(chunk, k), vocab_size), return_counts=True)
                keys, counts = (ck, cc.astype(np.int64)) if len(keys) == 0 else _merge(keys, counts, ck, cc)
            all_keys.append(keys)
            all_counts.append(counts)
            if verbose:
                print(f"  {k}-grams: {len(keys):,} unique")
        return cls(vocab_size, all_keys, all_counts)

    def save(self, path: str | Path) -> None:
        arrays = {"vocab_size": np.array(self.vocab_size)}
        for k in range(1, self.max_order + 1):
            arrays[f"keys_{k}"] = self.keys[k - 1]
            arrays[f"counts_{k}"] = self.counts[k - 1]
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "NGramCounts":
        z = np.load(path)
        n = sum(1 for name in z.files if name.startswith("keys_"))
        return cls(int(z["vocab_size"]), [z[f"keys_{k}"] for k in range(1, n + 1)],
                   [z[f"counts_{k}"] for k in range(1, n + 1)])

    def count(self, ngram: Sequence[int]) -> int:
        """Raw count of a specific n-gram."""
        k = len(ngram)
        key = encode(np.array([ngram]), self.vocab_size)[0]
        keys = self.keys[k - 1]
        i = np.searchsorted(keys, key)
        return int(self.counts[k - 1][i]) if i < len(keys) and keys[i] == key else 0

    def count_keys(self, keys: np.ndarray, k: int) -> np.ndarray:
        """Vectorised raw counts for an array of k-gram keys (0 where unseen)."""
        table = self.keys[k - 1]
        if len(table) == 0:
            return np.zeros(len(keys), np.int64)
        idx = np.minimum(np.searchsorted(table, keys), len(table) - 1)
        return np.where(table[idx] == keys, self.counts[k - 1][idx], 0)

    def continuations(self, context: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """(next_tokens, counts) observed after `context` in training data (unsmoothed)."""
        k = len(context) + 1
        V = self.vocab_size
        base = encode(np.array([context]), V)[0] * V
        keys = self.keys[k - 1]
        lo, hi = np.searchsorted(keys, [base, base + V])
        return keys[lo:hi] % V, self.counts[k - 1][lo:hi]


# --------------------------------------------------------------------------- Kneser-Ney


class _Level:
    """One order k of an interpolated KN model.

    Holds a value per observed k-gram (raw counts for the top order, continuation
    counts for lower orders) plus per-context aggregates: total mass and number of
    distinct continuation types.
    """

    def __init__(self, keys: np.ndarray, vals: np.ndarray, V: int, discount: float | None):
        self.V = V
        self.keys = keys
        self.vals = vals.astype(np.float64)
        ctx = keys // V
        self.ctx_keys, self.ctx_start, self.ctx_types = np.unique(ctx, return_index=True, return_counts=True)
        self.ctx_total = np.add.reduceat(self.vals, self.ctx_start) if len(keys) else np.zeros(0)
        if discount is None:  # standard estimate D = n1 / (n1 + 2 n2)
            n1, n2 = np.sum(vals == 1), np.sum(vals == 2)
            discount = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.75
        self.D = float(discount)

    @staticmethod
    def _find(sorted_arr: np.ndarray, query: np.ndarray):
        if len(sorted_arr) == 0:
            return np.zeros(len(query), np.int64), np.zeros(len(query), bool)
        idx = np.minimum(np.searchsorted(sorted_arr, query), len(sorted_arr) - 1)
        return idx, sorted_arr[idx] == query

    def context_stats(self, ckeys: np.ndarray):
        """-> (index into ctx arrays, found mask, total mass, #types)."""
        idx, found = self._find(self.ctx_keys, ckeys)
        total = np.where(found, self.ctx_total[idx] if len(self.ctx_total) else 0.0, 0.0)
        types = np.where(found, self.ctx_types[idx] if len(self.ctx_types) else 0, 0)
        return idx, found, total, types

    def value(self, keys: np.ndarray) -> np.ndarray:
        idx, found = self._find(self.keys, keys)
        return np.where(found, self.vals[idx] if len(self.vals) else 0.0, 0.0)


class KneserNeyLM:
    """Interpolated Kneser-Ney n-gram LM of a given order (Chen & Goodman, 1998).

        p_k(w | h) = max(c_k(h w) - D_k, 0) / c_k(h ·)  +  D_k * N1+(h ·) / c_k(h ·) * p_{k-1}(w | h')

    where c_k is the raw count at the top order and the continuation count N1+(· h w)
    at lower orders; p_0 is uniform. Contexts never seen at an order fall through to
    the next lower order unchanged.

    `discount=None` estimates D_k per order from count-of-counts.
    """

    def __init__(self, counts: NGramCounts, order: int, discount: float | None = None):
        assert 1 <= order <= counts.max_order, f"order must be in [1, {counts.max_order}]"
        self.order = order
        self.V = V = counts.vocab_size
        self.levels: list[_Level] = []
        for k in range(1, order + 1):
            if k == order:
                keys, vals = counts.keys[k - 1], counts.counts[k - 1]
            else:  # continuation count of a k-gram = # distinct tokens seen immediately before it
                keys, vals = np.unique(counts.keys[k] % V**k, return_counts=True)
            self.levels.append(_Level(keys, vals, V, discount))

    @property
    def discounts(self) -> list[float]:
        return [lvl.D for lvl in self.levels]

    def _context_keys(self, contexts: np.ndarray, k: int) -> np.ndarray:
        """Key of the last k-1 tokens of each context row."""
        return encode(contexts[:, contexts.shape[1] - (k - 1):] if k > 1 else contexts[:, :0], self.V)

    def _check(self, contexts) -> np.ndarray:
        contexts = np.asarray(contexts, dtype=np.int64)
        if contexts.ndim == 1:
            contexts = contexts[None]
        assert contexts.shape[1] >= self.order - 1, f"need >= {self.order - 1} context tokens"
        return contexts

    def prob(self, contexts: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """p(target | context) for a batch. contexts: [B, >=order-1] (only the last order-1 used)."""
        contexts = self._check(contexts)
        targets = np.asarray(targets, dtype=np.int64)
        p = np.full(len(contexts), 1.0 / self.V)
        for k, lvl in enumerate(self.levels, start=1):
            hkey = self._context_keys(contexts, k)
            _, found, total, types = lvl.context_stats(hkey)
            c = lvl.value(hkey * self.V + targets)
            safe = np.maximum(total, 1e-12)
            p = np.where(found, (np.maximum(c - lvl.D, 0) + lvl.D * types * p) / safe, p)
        return p

    def log_prob(self, contexts: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return np.log(self.prob(contexts, targets))

    def next_token_dist(self, contexts: np.ndarray) -> np.ndarray:
        """Full next-token distribution for each context: [B, V], rows sum to 1."""
        contexts = self._check(contexts)
        B, V = len(contexts), self.V
        P = np.full((B, V), 1.0 / V)
        for k, lvl in enumerate(self.levels, start=1):
            hkey = self._context_keys(contexts, k)
            idx, found, total, types = lvl.context_stats(hkey)
            safe = np.maximum(total, 1e-12)
            backoff_w = np.where(found, lvl.D * types / safe, 1.0)
            P = P * backoff_w[:, None]
            rows = np.nonzero(found)[0]
            if len(rows) == 0:
                continue
            # scatter the discounted counts of each found context's continuation slice
            lens = types[rows].astype(np.int64)
            starts = lvl.ctx_start[idx[rows]]
            rep_rows = np.repeat(rows, lens)
            offsets = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
            pos = np.repeat(starts, lens) + offsets
            P[rep_rows, lvl.keys[pos] % V] += np.maximum(lvl.vals[pos] - lvl.D, 0) / safe[rep_rows]
        return P

    def sample(self, prefix: Sequence[int], max_new_tokens: int = 150, top_k: int | None = 50,
               temperature: float = 1.0, stop_token: int | None = None,
               rng: np.random.Generator | None = None) -> list[int]:
        """Autoregressively sample from the n-gram model. `prefix` should start with BOS."""
        rng = rng or np.random.default_rng()
        out = list(prefix)
        assert len(out) >= self.order - 1, "prefix shorter than the n-gram context"
        for _ in range(max_new_tokens):
            ctx = np.array(out[len(out) - (self.order - 1):] if self.order > 1 else [], dtype=np.int64)
            p = self.next_token_dist(ctx[None])[0]
            if temperature != 1.0:
                p = p ** (1.0 / temperature)
            if top_k:
                p[p < np.partition(p, -top_k)[-top_k]] = 0.0
            nxt = int(rng.choice(self.V, p=p / p.sum()))
            if nxt == stop_token:
                break
            out.append(nxt)
        return out

    def sequence_log_probs(self, tokens: np.ndarray, batch_size: int = 1_000_000) -> np.ndarray:
        """log p(t_i | t_{i-n+1..i-1}) for every i >= order-1 in a token stream."""
        win = sliding_window_view(np.asarray(tokens, dtype=np.int64), self.order)
        out = np.empty(len(win))
        for s in range(0, len(win), batch_size):
            w = win[s : s + batch_size]
            out[s : s + batch_size] = self.log_prob(w[:, :-1], w[:, -1])
        return out
