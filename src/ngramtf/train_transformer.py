"""Train a small transformer (TransformerLens HookedTransformer) on TinyStories.

    uv run python -m ngramtf.train_transformer --name l2_d256
    uv run python -m ngramtf.train_transformer --name l1_attn --n_layers 1 --attn_only
    uv run python -m ngramtf.train_transformer --name smoke --max_steps 50 --eval_every 25

Checkpoints and a JSONL log go to checkpoints/<name>/.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, fields

import numpy as np
import torch

from .common import CKPT_DIR, get_device, load_meta, load_tokenizer, load_tokens, set_seed
from .model import ModelConfig, build_model, sample, save_checkpoint


def get_batch(data: np.ndarray, batch_size: int, seq_len: int, device, rng: np.random.Generator):
    """Random contiguous windows from the token stream (may span story boundaries, like the n-grams)."""
    ix = rng.integers(0, len(data) - seq_len, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device)


@torch.no_grad()
def evaluate(model, data, batch_size, seq_len, n_batches, device, seed=1234) -> float:
    model.eval()
    rng = np.random.default_rng(seed)  # fixed windows -> comparable across evals
    losses = [model(get_batch(data, batch_size, seq_len, device, rng), return_type="loss").item()
              for _ in range(n_batches)]
    model.train()
    return float(np.mean(losses))


def lr_at(step: int, args) -> float:
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run name; output dir is checkpoints/<name>")
    # model (defaults from ModelConfig)
    for f in fields(ModelConfig):
        if f.name in ("d_vocab", "attn_only"):
            continue
        p.add_argument(f"--{f.name}", type=type(f.default) if f.default is not None else str, default=f.default)
    p.add_argument("--attn_only", action="store_true")
    # optimisation
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=10_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # logging / eval
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_steps", type=str, default="log",
                   help="'log' (dense early, every 2000 later) or comma-separated steps for step_<N>.pt checkpoints")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    tokenizer = load_tokenizer()
    cfg = ModelConfig(**{f.name: getattr(args, f.name) for f in fields(ModelConfig) if f.name != "d_vocab"},
                      d_vocab=load_meta()["vocab_size"])
    model = build_model(cfg, tokenizer=tokenizer, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} | params={n_params / 1e6:.2f}M | cfg={asdict(cfg)}")

    train, val = load_tokens("train"), load_tokens("val")
    out_dir = CKPT_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    log_f = open(out_dir / "log.jsonl", "a")

    # no weight decay on biases / LayerNorm params
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))

    if args.save_steps == "log":
        save_steps = {0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, *range(3000, args.max_steps, 2000)}
    else:
        save_steps = {int(s) for s in args.save_steps.split(",") if s}
    save_steps = {s for s in save_steps if s < args.max_steps}  # the last step is saved as final.pt

    rng = np.random.default_rng(args.seed)
    best_val = float("inf")
    t0 = time.time()
    model.train()
    for step in range(args.max_steps + 1):
        if step in save_steps:
            save_checkpoint(out_dir / f"step_{step}.pt", model, cfg, step=step)
        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss = evaluate(model, val, args.batch_size, cfg.n_ctx, args.eval_batches, device)
            print(f"[eval] step {step} | val loss {val_loss:.4f} | ppl {math.exp(val_loss):.2f}")
            print("   sample:", repr(sample(model, tokenizer, "Once upon a time", max_new_tokens=40))[:300])
            log_f.write(json.dumps({"step": step, "val_loss": val_loss}) + "\n")
            log_f.flush()
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(out_dir / "best.pt", model, cfg, step=step, val_loss=val_loss)
        if step == args.max_steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        x = get_batch(train, args.batch_size, cfg.n_ctx, device, rng)
        loss = model(x, return_type="loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if step % args.log_every == 0:
            tok_s = (step + 1) * args.batch_size * cfg.n_ctx / (time.time() - t0)
            print(f"step {step:6d} | loss {loss.item():.4f} | lr {lr_at(step, args):.2e} | {tok_s:,.0f} tok/s")
            log_f.write(json.dumps({"step": step, "train_loss": loss.item()}) + "\n")

    save_checkpoint(out_dir / "final.pt", model, cfg, step=args.max_steps, val_loss=val_loss)
    print(f"done in {(time.time() - t0) / 60:.1f} min | best val loss {best_val:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
