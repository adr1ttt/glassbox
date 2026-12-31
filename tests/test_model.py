import json
import struct

import numpy as np
import pytest
import torch

from glassbox.export import MAGIC, export
from glassbox.model import GPT, Ablation, Config
from glassbox.tokenizer import Tokenizer

CFG = Config(vocab_size=97, n_ctx=16, d_model=24, n_layers=2, n_heads=3, d_mlp=40, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = GPT(CFG).eval()
    # non-zero means so mean ablation and zero ablation differ
    with torch.no_grad():
        for block in m.blocks:
            block.attn.head_mean.normal_()
            block.mlp.neuron_mean.normal_()
    return m


@pytest.fixture
def idx():
    return torch.randint(0, CFG.vocab_size, (2, 10), generator=torch.Generator().manual_seed(1))


def run(model, idx, **kw):
    cache = {}
    with torch.no_grad():
        logits = model(idx, cache=cache, **kw)
    return logits, cache


def test_shapes_and_cache_keys(model, idx):
    logits, cache = run(model, idx)
    B, T = idx.shape
    H, Dh = CFG.n_heads, CFG.d_head
    assert logits.shape == (B, T, CFG.vocab_size)
    expected = {"embed"}
    for l in range(CFG.n_layers):
        expected |= {f"attn.{l}.pattern", f"attn.{l}.z", f"mlp.{l}.post", f"resid.{l}"}
    assert set(cache) == expected
    assert cache["embed"].shape == (B, T, CFG.d_model)
    for l in range(CFG.n_layers):
        assert cache[f"attn.{l}.pattern"].shape == (B, H, T, T)
        assert cache[f"attn.{l}.z"].shape == (B, H, T, Dh)
        assert cache[f"mlp.{l}.post"].shape == (B, T, CFG.d_mlp)
        assert cache[f"resid.{l}"].shape == (B, T, CFG.d_model)


def test_cache_does_not_change_output(model, idx):
    with torch.no_grad():
        plain = model(idx)
    cached, _ = run(model, idx)
    torch.testing.assert_close(plain, cached)


def test_patterns_are_causal_distributions(model, idx):
    _, cache = run(model, idx)
    p = cache["attn.0.pattern"]
    torch.testing.assert_close(p.sum(-1), torch.ones(p.shape[:-1]))
    assert torch.all(p.triu(diagonal=1) == 0)


def test_future_tokens_do_not_change_past_logits(model, idx):
    changed = idx.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % CFG.vocab_size
    with torch.no_grad():
        a, b = model(idx), model(changed)
    torch.testing.assert_close(a[:, :6], b[:, :6])
    assert not torch.allclose(a[:, 6:], b[:, 6:])


def test_fused_attention_matches_plain(model, idx):
    with torch.no_grad():
        plain = model(idx)
        for block in model.blocks:
            block.attn.fused = True
        fused = model(idx)
        ablated = model(idx, Ablation(heads={(1, 2)}))
        for block in model.blocks:
            block.attn.fused = False
        ablated_plain = model(idx, Ablation(heads={(1, 2)}))
    torch.testing.assert_close(plain, fused, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ablated, ablated_plain, atol=1e-5, rtol=1e-4)


def test_empty_ablation_equals_none(model, idx):
    with torch.no_grad():
        base = model(idx)
        torch.testing.assert_close(model(idx, Ablation()), base)
        torch.testing.assert_close(model(idx, Ablation(mode="zero")), base)


@pytest.mark.parametrize("mode", ["mean", "zero"])
def test_head_ablation_replaces_z(model, idx, mode):
    _, clean = run(model, idx)
    _, cache = run(model, idx, ablation=Ablation(heads={(1, 2)}, mode=mode))
    # the cache records z before ablation, so check through the next layer's input instead:
    # recompute what layer 1's attention output should be with head 2 replaced
    attn = model.blocks[1].attn
    z = clean["attn.1.z"].clone()
    z[:, 2] = attn.head_mean[2] if mode == "mean" else 0.0
    B, H, T, Dh = z.shape
    with torch.no_grad():
        attn_out = attn.out(z.transpose(1, 2).reshape(B, T, -1))
        resid0 = clean["resid.0"]
        mid = resid0 + attn_out
        expected = mid + model.blocks[1].mlp(model.blocks[1].ln2(mid), None, None)
    torch.testing.assert_close(cache["resid.1"], expected)
    # layer 0 is untouched
    torch.testing.assert_close(cache["resid.0"], clean["resid.0"])


def test_mean_and_zero_head_ablation_differ(model, idx):
    with torch.no_grad():
        mean = model(idx, Ablation(heads={(0, 1)}, mode="mean"))
        zero = model(idx, Ablation(heads={(0, 1)}, mode="zero"))
        base = model(idx)
    assert not torch.allclose(mean, zero)
    assert not torch.allclose(mean, base)


def test_mean_ablation_with_true_mean_is_close_to_constant_head(model, idx):
    """Mean ablation makes the head's output the same at every position."""
    seen = {}
    attn = model.blocks[0].attn
    orig = attn.out.forward

    def spy(x):
        seen["x"] = x
        return orig(x)

    attn.out.forward = spy
    with torch.no_grad():
        model(idx, Ablation(heads={(0, 0)}, mode="mean"))
    attn.out.forward = orig
    x = seen["x"].view(*idx.shape, CFG.n_heads, CFG.d_head)[:, :, 0]
    torch.testing.assert_close(x, attn.head_mean[0].expand_as(x))


@pytest.mark.parametrize("mode", ["mean", "zero"])
def test_neuron_ablation(model, idx, mode):
    _, cache = run(model, idx, ablation=Ablation(neurons={(0, 3), (0, 7), (1, 5)}, mode=mode))
    _, clean = run(model, idx)
    # the cache stores activations before ablation; check the effect on the block output
    mlp = model.blocks[0].mlp
    a = clean["mlp.0.post"].clone()
    a[..., [3, 7]] = mlp.neuron_mean[[3, 7]] if mode == "mean" else 0.0
    with torch.no_grad():
        mid = clean["resid.0"] - mlp.down(clean["mlp.0.post"])
        expected = mid + mlp.down(a)
    torch.testing.assert_close(cache["resid.0"], expected, atol=1e-5, rtol=1e-4)


def test_ablating_other_layer_leaves_earlier_layers(model, idx):
    _, clean = run(model, idx)
    _, cache = run(model, idx, ablation=Ablation(heads={(1, 0)}, neurons={(1, 2)}))
    torch.testing.assert_close(cache["resid.0"], clean["resid.0"])
    assert not torch.allclose(cache["resid.1"], clean["resid.1"])


def test_tied_embeddings(model):
    vocab_shaped = [n for n, p in model.named_parameters() if p.shape[0] == CFG.vocab_size]
    assert vocab_shaped == ["tok.weight"]
    with torch.no_grad():
        x = torch.zeros(1, 1, dtype=torch.long)
        cache = {}
        logits = model(x, cache=cache)
        h = model.ln_f(cache[f"resid.{CFG.n_layers - 1}"])
    torch.testing.assert_close(logits, h @ model.tok.weight.T)


def read_gbx(path):
    raw = open(path, "rb").read()
    assert raw[:4] == MAGIC
    (n,) = struct.unpack("<I", raw[4:8])
    header = json.loads(raw[8 : 8 + n])
    start = 8 + n + (-(8 + n)) % 8
    assert start % 8 == 0
    tensors = {}
    for t in header["tensors"]:
        a = np.frombuffer(raw, dtype="<f2", count=t["size"], offset=start + t["offset"])
        tensors[t["name"]] = a.reshape(t["shape"])
    end = max(start + t["offset"] + 2 * t["size"] for t in header["tensors"])
    assert end == len(raw)
    return header, tensors


def test_export_round_trip(model, tmp_path):
    tok = Tokenizer.train("the cat sat on the mat. the cat ate. " * 10, 270)
    path = tmp_path / "m.gbx"
    size = export(model, tok, path, {"name": "test", "step": 7})
    assert size == path.stat().st_size
    header, tensors = read_gbx(path)
    assert header["format"] == 1 and header["dtype"] == "f16"
    assert header["config"] == CFG.to_dict()
    assert header["meta"] == {"name": "test", "step": 7}
    assert header["tokenizer"]["type"] == "byte-bpe"
    assert [tuple(m) for m in header["tokenizer"]["merges"]] == tok.merges

    state = {k: v for k, v in model.state_dict().items() if not k.endswith(".mask")}
    assert list(tensors) == list(state)
    for name, t in state.items():
        np.testing.assert_array_equal(tensors[name], t.numpy().astype(np.float16), err_msg=name)
    assert tensors["blocks.0.attn.qkv.weight"].shape == (3 * CFG.d_model, CFG.d_model)
    assert tensors["blocks.1.attn.head_mean"].shape == (CFG.n_heads, CFG.d_head)
    assert tensors["blocks.1.mlp.neuron_mean"].shape == (CFG.d_mlp,)


def test_generate_is_seeded(model):
    start = torch.zeros(1, 1, dtype=torch.long)
    torch.manual_seed(3)
    a = model.generate(start, 20)
    torch.manual_seed(3)
    b = model.generate(start, 20)
    assert a.shape == (1, 21) and torch.equal(a, b)
