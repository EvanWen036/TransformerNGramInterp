"""Check the vectorised n-gram code against a slow, obviously-correct reference."""
from collections import Counter, defaultdict

import numpy as np
import pytest

from ngramtf.ngram import KneserNeyLM, NGramCounts

V, MAX_ORDER, D = 7, 3, 0.75


@pytest.fixture(scope="module")
def corpus():
    rng = np.random.default_rng(0)
    return rng.integers(0, V, size=3000).astype(np.uint16)


@pytest.fixture(scope="module")
def counts(corpus):
    # tiny chunk size exercises the chunk-merging path
    return NGramCounts.from_tokens(corpus, V, MAX_ORDER, chunk_size=337, verbose=False)


def ngram_counter(tokens, k):
    t = tokens.tolist()
    return Counter(tuple(t[i : i + k]) for i in range(len(t) - k + 1))


def reference_kn(tokens, order, discount):
    """Plain-python interpolated Kneser-Ney, returning p(w | context)."""
    raw = {k: ngram_counter(tokens, k) for k in range(1, order + 1)}

    def level_vals(k):
        if k == order:
            return raw[k]
        cont = Counter()
        for g in raw[k + 1]:
            cont[g[1:]] += 1
        return cont

    vals = {k: level_vals(k) for k in range(1, order + 1)}
    tot, typ = {}, {}
    for k in vals:
        tot[k], typ[k] = defaultdict(float), defaultdict(int)
        for g, c in vals[k].items():
            tot[k][g[:-1]] += c
            typ[k][g[:-1]] += 1

    def p(w, ctx):
        prob = 1.0 / V
        for k in range(1, order + 1):
            h = tuple(ctx[len(ctx) - (k - 1):]) if k > 1 else ()
            if tot[k][h] > 0:
                prob = (max(vals[k][h + (w,)] - discount, 0) + discount * typ[k][h] * prob) / tot[k][h]
        return prob

    return p


def test_counts_match_counter(corpus, counts):
    for k in range(1, MAX_ORDER + 1):
        ref = ngram_counter(corpus, k)
        assert len(counts.keys[k - 1]) == len(ref)
        for g in list(ref)[:50]:
            assert counts.count(g) == ref[g]
        assert counts.counts[k - 1].sum() == sum(ref.values())


@pytest.mark.parametrize("order", [1, 2, 3])
def test_kn_matches_reference(corpus, counts, order):
    lm = KneserNeyLM(counts, order, discount=D)
    ref = reference_kn(corpus, order, D)
    rng = np.random.default_rng(order)
    ctxs = rng.integers(0, V, size=(20, MAX_ORDER - 1))
    P = lm.next_token_dist(ctxs)
    np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-10)
    for i, ctx in enumerate(ctxs):
        expected = [ref(w, ctx.tolist()) for w in range(V)]
        np.testing.assert_allclose(P[i], expected, rtol=1e-9)
        np.testing.assert_allclose(lm.prob(np.repeat(ctx[None], V, 0), np.arange(V)), expected, rtol=1e-9)


def test_unseen_context_backs_off():
    toks = np.array([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.uint16)
    counts = NGramCounts.from_tokens(toks, 5, 3, verbose=False)
    lm3, lm2 = KneserNeyLM(counts, 3), KneserNeyLM(counts, 2)
    # token 4 never occurs, so both contexts fall all the way back to the unigram level
    P = lm3.next_token_dist(np.array([[4, 4], [3, 4]]))
    np.testing.assert_allclose(P.sum(1), 1.0)
    np.testing.assert_allclose(P[0], P[1])
    assert P[0, 4] > 0  # unseen token still gets mass via the uniform base
    assert lm2.next_token_dist(np.array([[0]]))[0].argmax() == 1
