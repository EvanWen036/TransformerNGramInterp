"""Count n-grams on the training set and report validation perplexity per order.

    uv run python -m ngramtf.train_ngram --max_order 4
    uv run python -m ngramtf.train_ngram --max_order 4 --max_train_tokens 50_000_000

Saves raw counts for orders 1..max_order to data/ngram_counts.npz. A KN model of
any order <= max_order can be built from that file (see ngram.KneserNeyLM).

Memory note: 5-grams over the full corpus need several GB of RAM. If you run out,
lower --max_order or --chunk_size, or cap --max_train_tokens.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .common import DATA_DIR, RESULTS_DIR, load_meta, load_tokens
from .ngram import KneserNeyLM, NGramCounts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max_order", type=int, default=5)
    p.add_argument("--max_train_tokens", type=int, default=None)
    p.add_argument("--eval_tokens", type=int, default=2_000_000, help="val tokens used for perplexity")
    p.add_argument("--chunk_size", type=int, default=50_000_000)
    p.add_argument("--discount", type=float, default=None, help="fixed KN discount (default: estimated)")
    p.add_argument("--out", default=str(DATA_DIR / "ngram_counts.npz"))
    args = p.parse_args()

    V = load_meta()["vocab_size"]
    train = load_tokens("train")
    if args.max_train_tokens:
        train = train[: args.max_train_tokens]
    print(f"Counting n-grams up to order {args.max_order} on {len(train):,} tokens (V={V})")
    t0 = time.time()
    counts = NGramCounts.from_tokens(train, V, args.max_order, chunk_size=args.chunk_size)
    counts.save(args.out)
    print(f"Saved counts to {args.out} ({time.time() - t0:.0f}s)")

    val = np.asarray(load_tokens("val")[: args.eval_tokens])
    # score the same target positions for every order so perplexities are comparable
    skip = args.max_order - 1
    results = {}
    for n in range(1, args.max_order + 1):
        lm = KneserNeyLM(counts, n, discount=args.discount)
        lp = lm.sequence_log_probs(val)[skip - (n - 1):]
        ce = float(-lp.mean())
        results[n] = {"val_ce": ce, "val_ppl": float(np.exp(ce)), "discounts": lm.discounts}
        print(f"  {n}-gram KN: val CE {ce:.4f} nats | ppl {np.exp(ce):8.2f} | D={np.round(lm.discounts, 3).tolist()}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "ngram_eval.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
