"""First-pass comparison of transformer vs. n-gram next-token distributions on val.

    uv run python -m ngramtf.compare --ckpt checkpoints/l2_d256/best.pt

For each n-gram order n, on the *same* target positions:
  * cross-entropy of each model
  * KL(transformer || n-gram)   (how much of the transformer's distribution n-grams miss)
  * top-1 agreement             (fraction of positions where argmaxes match)

Per-position arrays are saved to results/compare_<run>.npz for later analysis
(e.g. finding the tokens where the transformer behaves most / least like an n-gram).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .common import DATA_DIR, RESULTS_DIR, get_device, load_tokens
from .model import load_checkpoint
from .ngram import KneserNeyLM, NGramCounts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--counts", default=str(DATA_DIR / "ngram_counts.npz"))
    p.add_argument("--n_windows", type=int, default=64, help="val windows of length n_ctx to evaluate")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = get_device(args.device)
    model, cfg, _ = load_checkpoint(args.ckpt, device=device, with_tokenizer=False)
    counts = NGramCounts.load(args.counts)
    assert counts.vocab_size == cfg.d_vocab, "n-gram and transformer vocabularies differ"
    lms = {n: KneserNeyLM(counts, n) for n in range(1, counts.max_order + 1)}
    first = counts.max_order - 2  # first logit position with a full context for every order
    assert first < cfg.n_ctx - 1, "n_ctx too short for max_order"

    val = load_tokens("val")
    rng = np.random.default_rng(args.seed)
    starts = rng.integers(0, len(val) - cfg.n_ctx - 1, size=args.n_windows)

    rec = {k: [] for k in ["tf_lp"] + [f"{m}_{n}" for n in lms for m in ("ng_lp", "kl", "agree")]}
    for s in tqdm(starts, desc="windows"):
        win = np.asarray(val[s : s + cfg.n_ctx + 1], dtype=np.int64)
        x, targets = win[:-1], win[1:]
        with torch.no_grad():
            logits = model(torch.from_numpy(x)[None].to(device))[0]
        tf_logp = torch.log_softmax(logits.float(), -1).cpu().numpy()[first:]  # [T', V]
        tgt = targets[first:]
        rec["tf_lp"].append(tf_logp[np.arange(len(tgt)), tgt])
        tf_p = np.exp(tf_logp)
        for n, lm in lms.items():
            # context for predicting targets[t] = x[t-n+2 .. t]
            ctx = np.stack([x[t - n + 2 : t + 1] if n > 1 else x[:0] for t in range(first, len(x))])
            ng_p = lm.next_token_dist(ctx)
            ng_logp = np.log(np.maximum(ng_p, 1e-30))
            rec[f"ng_lp_{n}"].append(ng_logp[np.arange(len(tgt)), tgt])
            rec[f"kl_{n}"].append((tf_p * (tf_logp - ng_logp)).sum(-1))
            rec[f"agree_{n}"].append(tf_logp.argmax(-1) == ng_logp.argmax(-1))

    rec = {k: np.concatenate(v) for k, v in rec.items()}
    summary = {"transformer_ce": float(-rec["tf_lp"].mean()), "positions": len(rec["tf_lp"]), "ngram": {}}
    print(f"transformer CE: {summary['transformer_ce']:.4f} over {summary['positions']:,} positions")
    for n in lms:
        s = {"ce": float(-rec[f"ng_lp_{n}"].mean()), "kl_tf_ng": float(rec[f"kl_{n}"].mean()),
             "top1_agree": float(rec[f"agree_{n}"].mean())}
        summary["ngram"][n] = s
        print(f"  {n}-gram: CE {s['ce']:.4f} | KL(tf||ng) {s['kl_tf_ng']:.4f} | top-1 agree {s['top1_agree']:.3f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    run = Path(args.ckpt).parent.name
    np.savez(RESULTS_DIR / f"compare_{run}.npz", **rec)
    (RESULTS_DIR / f"compare_{run}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
