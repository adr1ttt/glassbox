"""Byte-level BPE, small enough to read in one sitting.

The same merge rules are re-implemented in web/src/engine/tokenizer.ts, so any
change to the pre-tokenizer pattern has to be made in both places.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# GPT-2 style split: contractions, words with their leading space, numbers,
# punctuation runs, and whitespace. Kept ASCII-only so the JS port is exact.
SPLIT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


def _pairs(ids: list[int]) -> Counter:
    return Counter(zip(ids, ids[1:]))


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = merges
        self.ranks = {p: i for i, p in enumerate(merges)}
        self.vocab: list[bytes] = [bytes([b]) for b in range(256)]
        for a, b in merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "Tokenizer":
        assert vocab_size >= 256
        words = Counter(SPLIT.findall(text))
        seqs = {w: list(w.encode("utf-8")) for w in words}
        merges: list[tuple[int, int]] = []
        for new in range(256, vocab_size):
            counts: Counter = Counter()
            for w, ids in seqs.items():
                if len(ids) < 2:
                    continue
                f = words[w]
                for p in zip(ids, ids[1:]):
                    counts[p] += f
            if not counts:
                break
            # ties broken by the pair itself so training is deterministic
            best = max(counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
            merges.append(best)
            for w, ids in seqs.items():
                if len(ids) >= 2:
                    seqs[w] = _merge(ids, best, new)
        return cls(merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        hit = self._cache.get(chunk)
        if hit is not None:
            return hit
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pair = min(_pairs(ids), key=lambda p: self.ranks.get(p, 1 << 30))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, 256 + self.ranks[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in SPLIT.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        return self.vocab[i].decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"type": "byte-bpe", "merges": self.merges}))

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        data = json.loads(Path(path).read_text())
        return cls([tuple(m) for m in data["merges"]])
