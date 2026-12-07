"""Shared paths, tokenizer/data loading, and small utilities."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

EOS = "<|endoftext|>"  # also used as BOS: every story in the token stream is preceded by it
TOKENIZER_DIR = DATA_DIR / "tokenizer"


def load_tokenizer(path: Path = TOKENIZER_DIR):
    """The HF tokenizer shared by the transformer and the n-gram models."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(path))


def load_tokens(split: str, data_dir: Path = DATA_DIR) -> np.memmap:
    """Flat uint16 token stream for 'train' or 'val' (memory-mapped, not loaded into RAM)."""
    return np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")


def load_meta(data_dir: Path = DATA_DIR) -> dict:
    return json.loads((data_dir / "meta.json").read_text())


def get_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
