"""Transformer definition, built directly as a TransformerLens HookedTransformer.

Training the model *as* a HookedTransformer means the interpretability experiments need no
weight conversion: load a checkpoint and every activation is already hookable
(`model.run_with_cache(...)`).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

# TL warns that MPS can be numerically wrong; for this model MPS logits were checked
# against CPU (max abs diff ~1e-5). Re-check if you change torch versions.
os.environ.setdefault("TRANSFORMERLENS_ALLOW_MPS", "1")
from transformer_lens import HookedTransformer, HookedTransformerConfig


@dataclass
class ModelConfig:
    n_layers: int = 2
    d_model: int = 256
    n_heads: int = 8
    d_mlp: int = 1024
    n_ctx: int = 256
    d_vocab: int = 4096
    act_fn: str = "gelu"
    normalization_type: str | None = "LN"
    attn_only: bool = False  # attention-only models are much easier to interpret
    seed: int = 0

    def to_hooked_config(self) -> HookedTransformerConfig:
        assert self.d_model % self.n_heads == 0
        return HookedTransformerConfig(
            n_layers=self.n_layers,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_head=self.d_model // self.n_heads,
            d_mlp=None if self.attn_only else self.d_mlp,
            n_ctx=self.n_ctx,
            d_vocab=self.d_vocab,
            act_fn=None if self.attn_only else self.act_fn,
            normalization_type=self.normalization_type,
            attn_only=self.attn_only,
            positional_embedding_type="standard",
            seed=self.seed,
            init_weights=True,
        )


def build_model(cfg: ModelConfig, tokenizer=None, device: str | torch.device = "cpu") -> HookedTransformer:
    model = HookedTransformer(cfg.to_hooked_config(), tokenizer=tokenizer)
    return model.to(device)


def save_checkpoint(path: Path, model: HookedTransformer, cfg: ModelConfig, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_cfg": asdict(cfg), "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu", with_tokenizer: bool = True):
    """-> (HookedTransformer in eval mode, ModelConfig, raw checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    tokenizer = None
    if with_tokenizer:
        from .common import load_tokenizer

        tokenizer = load_tokenizer()
    model = build_model(cfg, tokenizer=tokenizer)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg, ckpt


@torch.no_grad()
def sample(model: HookedTransformer, tokenizer, prompt: str = "", max_new_tokens: int = 100,
           temperature: float = 1.0, top_k: int | None = 50) -> str:
    """Simple autoregressive sampling. The prompt is prefixed with BOS (<|endoftext|>)."""
    device = next(model.parameters()).device
    ids = [tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], device=device)
    for _ in range(max_new_tokens):
        logits = model(x[:, -model.cfg.n_ctx:])[:, -1] / temperature
        if top_k:
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        if nxt.item() == tokenizer.eos_token_id:
            break
        x = torch.cat([x, nxt], dim=1)
    return tokenizer.decode(x[0, 1:].tolist())
