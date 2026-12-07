"""Download TinyStories, train a BPE tokenizer, and tokenize into flat token files.

    uv run python -m ngramtf.data                      # full dataset (~2.1M stories)
    uv run python -m ngramtf.data --max_stories 20000  # quick dev subset

Outputs (in data/):
    tokenizer/   HF tokenizer (shared by the transformer AND the n-gram models)
    train.bin    uint16 token stream, each story preceded by <|endoftext|>
    val.bin      same for the validation split
    meta.json    vocab size, token counts, etc.

Using one small, shared tokenizer matters: the n-gram and transformer distributions
must be over the same vocabulary to be compared, and a small vocab (default 4096)
keeps n-gram tables dense and full-distribution comparisons cheap.
"""
from __future__ import annotations

import argparse
import itertools
import json
from typing import Iterable, Iterator

import numpy as np
from tqdm import tqdm

from .common import DATA_DIR, EOS, TOKENIZER_DIR, load_tokenizer

DATASET = "roneneldan/TinyStories"


def iter_stories(split: str, max_stories: int | None) -> Iterator[str]:
    from datasets import load_dataset

    # Streaming avoids downloading the full train split when we only want a subset.
    ds = load_dataset(DATASET, split=split, streaming=max_stories is not None)
    it = iter(ds)
    if max_stories is not None:
        it = itertools.islice(it, max_stories)
    for ex in it:
        text = ex["text"].strip()
        if text:
            yield text


def batched(it: Iterable, n: int) -> Iterator[list]:
    it = iter(it)
    while batch := list(itertools.islice(it, n)):
        yield batch


def train_tokenizer(texts: Iterable[str], vocab_size: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token=EOS, eos_token=EOS, pad_token=EOS, unk_token=EOS
    )
    hf_tok.save_pretrained(str(TOKENIZER_DIR))
    return hf_tok


def tokenize_split(tok, split: str, out_name: str, max_stories: int | None, batch_size: int = 10_000) -> dict:
    eos_id = tok.convert_tokens_to_ids(EOS)
    backend = tok.backend_tokenizer
    n_tokens = n_stories = 0
    with open(DATA_DIR / f"{out_name}.bin", "wb") as f:
        for batch in tqdm(batched(iter_stories(split, max_stories), batch_size), desc=f"tokenize {split}"):
            encs = backend.encode_batch(batch, add_special_tokens=False)
            arr = np.fromiter(
                itertools.chain.from_iterable([eos_id, *e.ids] for e in encs), dtype=np.uint16
            )
            f.write(arr.tobytes())
            n_tokens += len(arr)
            n_stories += len(batch)
    return {"tokens": n_tokens, "stories": n_stories}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vocab_size", type=int, default=4096)
    p.add_argument("--max_stories", type=int, default=None, help="limit train stories (dev runs)")
    p.add_argument("--max_val_stories", type=int, default=None)
    p.add_argument("--tokenizer_stories", type=int, default=200_000, help="train stories used to fit BPE")
    p.add_argument("--retrain_tokenizer", action="store_true",
                   help="fit a new BPE even if data/tokenizer/ exists (changes all token ids!)")
    args = p.parse_args()
    assert args.vocab_size <= 2**16, "tokens are stored as uint16"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (TOKENIZER_DIR / "tokenizer.json").exists() and not args.retrain_tokenizer:
        # reuse the committed tokenizer so everyone's token ids (and checkpoints) agree
        print(f"Reusing existing tokenizer at {TOKENIZER_DIR}")
        tok = load_tokenizer()
    else:
        n_tok_stories = min(args.tokenizer_stories, args.max_stories or args.tokenizer_stories)
        print(f"Training BPE tokenizer (vocab={args.vocab_size}) on {n_tok_stories} stories...")
        tok = train_tokenizer(iter_stories("train", n_tok_stories), args.vocab_size)

    stats = {
        "dataset": DATASET,
        "vocab_size": len(tok),
        "eos_id": tok.convert_tokens_to_ids(EOS),
        "train": tokenize_split(tok, "train", "train", args.max_stories),
        "val": tokenize_split(tok, "validation", "val", args.max_val_stories),
    }
    (DATA_DIR / "meta.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
