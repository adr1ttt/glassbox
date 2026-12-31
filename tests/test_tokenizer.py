import numpy as np
import pytest

from glassbox import data
from glassbox.tokenizer import SPLIT, Tokenizer

TEXT = (
    "Once upon a time, there was a little dog named Max. Max liked to run.\n"
    "One day, Max saw a big red ball! \"Can I play?\" he asked. It's 3 o'clock.\n\n"
    "  The end.\n"
) * 20


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(TEXT, 300)


def test_round_trip(tok):
    for s in [TEXT, "", "a", "  spaces   and\ttabs\n\n", "naïve café, 日本語 🙂", "x" * 500]:
        assert tok.decode(tok.encode(s)) == s


def test_merges_shrink_the_text(tok):
    assert tok.vocab_size == 300
    assert len(tok.encode(TEXT)) < 0.6 * len(TEXT.encode())


def test_training_is_deterministic():
    a = Tokenizer.train(TEXT, 300)
    b = Tokenizer.train(TEXT, 300)
    assert a.merges == b.merges
    assert a.encode(TEXT) == b.encode(TEXT)


def test_merge_i_creates_token_256_plus_i(tok):
    for i, (a, b) in enumerate(tok.merges):
        assert tok.vocab[256 + i] == tok.vocab[a] + tok.vocab[b]


def test_save_load(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    again = Tokenizer.load(tmp_path / "t.json")
    assert again.merges == [tuple(m) for m in tok.merges]
    assert again.encode(TEXT) == tok.encode(TEXT)


def test_split_covers_the_text():
    s = "Hi there,  you!\n\n  It's 42.\t\n"
    assert "".join(SPLIT.findall(s)) == s


def _write(path, text):
    path.write_bytes(text.encode("utf-8"))


TRICKY = "".join(
    f"Line {i}{'  ' * (i % 3)}\n{'' if i % 4 else chr(10) * 2}word{i % 7}.\r\n{'  x' if i % 5 == 0 else 'y'}\n"
    for i in range(400)
) + "café 🙂\n"


def test_streaming_prepare_matches_in_memory(tmp_path):
    src = tmp_path / "corpus.txt"
    _write(src, TRICKY)
    data.prepare(src, tmp_path / "a", 300)
    data.prepare(src, tmp_path / "b", 300, workers=2, chunk_bytes=512)
    assert data.chunk_offsets(src, 512)[1:-1], "expected the file to be cut into several chunks"
    for name in ["tokenizer.json", "train.bin", "val.bin"]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    assert not list((tmp_path / "b").glob("*.tmp"))


def test_chunk_offsets_only_cut_between_visible_chars(tmp_path):
    src = tmp_path / "corpus.txt"
    _write(src, TRICKY)
    raw = src.read_bytes()
    offsets = data.chunk_offsets(src, 300)
    assert offsets[0] == 0 and offsets[-1] == len(raw)
    assert offsets == sorted(set(offsets))
    for cut in offsets[1:-1]:
        before = raw[:cut].removesuffix(b"\n").removesuffix(b"\r")
        assert len(before) in (cut - 1, cut - 2)
        assert before[-1:].isascii() and not before[-1:].isspace()
        assert raw[cut : cut + 1].isascii() and not raw[cut : cut + 1].isspace()


def test_chunk_offsets_without_any_boundary(tmp_path):
    src = tmp_path / "corpus.txt"
    _write(src, "a b c d " * 200)
    assert data.chunk_offsets(src, 100) == [0, src.stat().st_size]


def test_token_ids_fit_uint16(tmp_path):
    src = tmp_path / "corpus.txt"
    _write(src, TEXT)
    data.prepare(src, tmp_path / "out", 300, val_frac=0.1)
    train = np.fromfile(tmp_path / "out" / "train.bin", dtype=np.uint16)
    val = np.fromfile(tmp_path / "out" / "val.bin", dtype=np.uint16)
    assert train.max() < 300 and len(val) > 0
    tok = Tokenizer.load(tmp_path / "out" / "tokenizer.json")
    assert tok.decode(list(train) + list(val)) == TEXT
