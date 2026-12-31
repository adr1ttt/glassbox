"""Corpus loading. Text in, a flat uint16 array of token ids out."""

from __future__ import annotations

import os
import re
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .tokenizer import Tokenizer

# Files above this size are encoded in chunks by a pool of worker processes.
STREAM_THRESHOLD = 64 << 20


def prepare(text_path: str | Path, out_dir: str | Path, vocab_size: int, val_frac: float = 0.05,
            tokenizer_sample: int = 2_000_000, workers: int | None = None,
            chunk_bytes: int | None = None) -> Tokenizer:
    """Train a tokenizer on (a prefix of) the corpus and write train/val token files.

    Large files (or any file, if chunk_bytes is given) are encoded in parallel
    without ever holding the whole text in memory. The output is identical.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if chunk_bytes or os.path.getsize(text_path) > STREAM_THRESHOLD:
        return _prepare_streaming(Path(text_path), out, vocab_size, val_frac, tokenizer_sample,
                                  workers or min(8, max(1, (os.cpu_count() or 2) - 1)), chunk_bytes or (4 << 20))
    text = Path(text_path).read_text(encoding="utf-8", errors="replace")
    tok = Tokenizer.train(text[:tokenizer_sample], vocab_size)
    tok.save(out / "tokenizer.json")
    ids = np.array(tok.encode(text), dtype=np.uint16)
    split = int(len(ids) * (1 - val_frac))
    ids[:split].tofile(out / "train.bin")
    ids[split:].tofile(out / "val.bin")
    print(f"{len(text):,} chars -> {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
    return tok


# A chunk may only end right after a newline that sits between two visible
# ASCII characters. Cutting anywhere else can change how SPLIT groups the
# surrounding whitespace, and with it the token ids.
_BOUNDARY = re.compile(rb"[!-~]\r?\n[!-~]")


def chunk_offsets(path: Path, chunk_bytes: int) -> list[int]:
    """Byte offsets that cut the file into pieces of roughly chunk_bytes."""
    size = path.stat().st_size
    offsets = [0]
    with open(path, "rb") as f:
        target = chunk_bytes
        while target < size:
            f.seek(target)
            window, m = b"", None
            while m is None:
                more = f.read(1 << 16)
                if not more:
                    break
                window += more
                m = _BOUNDARY.search(window)
            if m is None:
                break
            cut = target + m.end() - 1
            offsets.append(cut)
            target = cut + chunk_bytes
    offsets.append(size)
    return offsets


_worker_tok: Tokenizer | None = None


def _init_worker(merges):
    global _worker_tok
    _worker_tok = Tokenizer(merges)


def _encode_range(job) -> tuple[int, np.ndarray]:
    path, start, end = job
    with open(path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    # match read_text(): universal newlines, bad bytes replaced
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return len(text), np.array(_worker_tok.encode(text), dtype=np.uint16)


def _prepare_streaming(path: Path, out: Path, vocab_size: int, val_frac: float, tokenizer_sample: int,
                       workers: int, chunk_bytes: int) -> Tokenizer:
    with open(path, encoding="utf-8", errors="replace") as f:
        sample = f.read(tokenizer_sample)
    tok = Tokenizer.train(sample, vocab_size)
    tok.save(out / "tokenizer.json")
    del sample

    offsets = chunk_offsets(path, chunk_bytes)
    jobs = [(str(path), a, b) for a, b in zip(offsets, offsets[1:])]
    tmp = out / "all.bin.tmp"
    n_chars = n_tokens = 0
    with get_context("spawn").Pool(workers, _init_worker, (tok.merges,)) as pool, open(tmp, "wb") as f:
        for i, (chars, ids) in enumerate(pool.imap(_encode_range, jobs)):
            ids.tofile(f)
            n_chars += chars
            n_tokens += len(ids)
            print(f"\rencoding: {i + 1}/{len(jobs)} chunks, {n_tokens:,} tokens", end="", flush=True)
    print()

    split = int(n_tokens * (1 - val_frac))
    np.fromfile(tmp, dtype=np.uint16, offset=2 * split).tofile(out / "val.bin")
    os.truncate(tmp, 2 * split)
    os.replace(tmp, out / "train.bin")
    print(f"{n_chars:,} chars -> {n_tokens:,} tokens ({n_chars / max(1, n_tokens):.2f} chars/token)")
    return tok


class Batches:
    def __init__(self, path: str | Path, n_ctx: int, batch_size: int, seed: int = 0, repeat_frac: float = 0.0):
        self.ids = np.memmap(path, dtype=np.uint16, mode="r")
        self.n_ctx, self.batch_size = n_ctx, batch_size
        self.rng = np.random.default_rng(seed)
        # Fraction of rows that get a span of random tokens written in twice.
        # Tiny Shakespeare is small enough to memorise and rarely repeats
        # itself inside one window, so a model trained on it alone never
        # learns in-context copying. Random spans can only be predicted the
        # second time by looking back at the first.
        self.repeat_frac = repeat_frac

    def __len__(self):
        return len(self.ids)

    def sample(self, device="cpu"):
        starts = self.rng.integers(0, len(self.ids) - self.n_ctx - 1, self.batch_size)
        chunk = np.stack([self.ids[s : s + self.n_ctx + 1].astype(np.int64) for s in starts])
        if self.repeat_frac:
            self._paste_repeats(chunk)
        t = torch.from_numpy(chunk)
        if str(device).startswith("cuda"):
            t = t.pin_memory()
        t = t.to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def _paste_repeats(self, chunk: np.ndarray) -> None:
        width = chunk.shape[1]
        vocab = int(self.ids.max()) + 1
        for row in np.nonzero(self.rng.random(len(chunk)) < self.repeat_frac)[0]:
            span = int(self.rng.integers(16, width // 2))
            src = int(self.rng.integers(0, width - 2 * span))
            dst = int(self.rng.integers(src + span, width - span + 1))
            noise = self.rng.integers(0, vocab, span)
            chunk[row, src : src + span] = noise
            chunk[row, dst : dst + span] = noise
