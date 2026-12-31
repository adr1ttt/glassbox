"""Corpus loading. Text in, a flat uint16 array of token ids out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .tokenizer import Tokenizer


def prepare(text_path: str | Path, out_dir: str | Path, vocab_size: int, val_frac: float = 0.05,
            tokenizer_sample: int = 2_000_000) -> Tokenizer:
    """Train a tokenizer on (a prefix of) the corpus and write train/val token files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = Path(text_path).read_text(encoding="utf-8", errors="replace")
    tok = Tokenizer.train(text[:tokenizer_sample], vocab_size)
    tok.save(out / "tokenizer.json")
    ids = np.array(tok.encode(text), dtype=np.uint16)
    split = int(len(ids) * (1 - val_frac))
    ids[:split].tofile(out / "train.bin")
    ids[split:].tofile(out / "val.bin")
    print(f"{len(text):,} chars -> {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
    return tok


class Batches:
    def __init__(self, path: str | Path, n_ctx: int, batch_size: int, seed: int = 0):
        self.ids = np.memmap(path, dtype=np.uint16, mode="r")
        self.n_ctx, self.batch_size = n_ctx, batch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def sample(self, device="cpu"):
        starts = self.rng.integers(0, len(self.ids) - self.n_ctx - 1, self.batch_size)
        chunk = np.stack([self.ids[s : s + self.n_ctx + 1].astype(np.int64) for s in starts])
        t = torch.from_numpy(chunk).to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]
