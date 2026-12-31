import json

import numpy as np
import pytest
import torch

from glassbox.analysis import heads as hs
from glassbox.analysis import induction, playtext as speakers
from glassbox.analysis.circuit import find_circuit
from glassbox.analysis.common import ablation, judge, masked_loss_metric, neuron_attribution, random_baseline
from glassbox.model import GPT, Config
from glassbox.tokenizer import Tokenizer
from glassbox.train import calibrate
from glassbox.data import Batches

CFG = Config(vocab_size=300, n_ctx=48, d_model=32, n_layers=2, n_heads=4, d_mlp=64, dropout=0.0)


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train("To be, or not to be, that is the question. " * 20, 300)


@pytest.fixture(scope="module")
def train_bin(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "train.bin"
    np.random.default_rng(0).integers(0, CFG.vocab_size, 5000).astype(np.uint16).tofile(path)
    return path


@pytest.fixture(scope="module")
def model(train_bin):
    torch.manual_seed(0)
    m = GPT(CFG).eval()
    calibrate(m, Batches(train_bin, CFG.n_ctx, 8), 2, "cpu")
    return m


def test_scores_on_hand_built_patterns():
    half, T = 5, 10
    prev = torch.zeros(T, T)
    prev[0, 0] = 1
    prev[torch.arange(1, T), torch.arange(T - 1)] = 1
    ind = torch.eye(T)
    dup = torch.eye(T)
    for i in range(half, T):
        ind[i] = 0
        ind[i, i - half + 1] = 1
        dup[i] = 0
        dup[i, i - half] = 1
    p = torch.stack([prev, ind, dup])[None, None].expand(1, 3, 3, T, T)  # [L, B, H, T, T]

    assert hs.previous_token_score(p)[0].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert hs.induction_score(p, half)[0].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert hs.duplicate_token_score(p, half)[0].tolist() == pytest.approx([0.0, 0.0, 1.0])


def test_repeated_tokens_and_masks():
    pool = torch.arange(10, 20)
    x = hs.repeated_random_tokens(pool, 3, 7, seed=1)
    assert x.shape == (3, 14)
    assert torch.equal(x[:, :7], x[:, 7:])
    assert ((x >= 10) & (x < 20)).all()
    assert torch.equal(x, hs.repeated_random_tokens(pool, 3, 7, seed=1))

    first, second = induction.repeat_masks(3, 7)
    assert first.shape == second.shape == (3, 13)
    # slot t predicts token t+1: first half predicts tokens 1..6, second half tokens 8..13
    assert first[0].nonzero().flatten().tolist() == list(range(6))
    assert second[0].nonzero().flatten().tolist() == list(range(7, 13))


def test_scores_on_real_model_shapes(model):
    x = hs.repeated_random_tokens(torch.arange(CFG.vocab_size), 4, 10, seed=0)
    s = hs.head_scores(model, x, x, 10)
    for v in s.values():
        assert v.shape == (CFG.n_layers, CFG.n_heads)
        assert ((v >= 0) & (v <= 1)).all()


def test_ablating_a_head_changes_the_metric(model):
    x = torch.randint(CFG.vocab_size, (4, 20), generator=torch.Generator().manual_seed(0))
    metric = masked_loss_metric(model, x, torch.ones(4, 19))
    assert metric(None) != metric(ablation([(1, 0)]))
    assert metric(None) == metric(ablation())


def test_random_baseline_is_seeded_and_skips_circuit(model):
    calls = []

    def metric(ab):
        calls.append(ab)
        return float(len(ab.heads) + len(ab.neurons))

    a = random_baseline(metric, CFG, 2, 3, n=5, seed=4, exclude_heads=[(0, 0)])
    assert a["n"] == 5 and a["metric_mean"] == 5.0 and a["metric_std"] == 0.0
    assert all((0, 0) not in ab.heads for ab in calls)
    first = [sorted(ab.heads) for ab in calls]
    calls.clear()
    random_baseline(metric, CFG, 2, 3, n=5, seed=4, exclude_heads=[(0, 0)])
    assert first == [sorted(ab.heads) for ab in calls]


def test_neuron_attribution_tracks_real_ablation(model):
    x = torch.randint(CFG.vocab_size, (4, 24), generator=torch.Generator().manual_seed(1))
    mask = torch.ones(4, 23)
    est = neuron_attribution(model, x, mask)
    assert est.shape == (CFG.n_layers, CFG.d_mlp)
    metric = masked_loss_metric(model, x, mask)
    clean = metric(None)
    refs = [divmod(int(i), CFG.d_mlp) for i in est.abs().flatten().topk(8).indices]
    real = torch.tensor([metric(ablation(neurons=[r])) - clean for r in refs])
    guess = torch.tensor([est[r].item() for r in refs])
    assert (torch.sign(real) == torch.sign(guess)).float().mean() >= 0.75


def test_induction_analysis_runs(model, tok):
    pool = torch.arange(CFG.vocab_size)
    text = torch.randint(CFG.vocab_size, (4, 20), generator=torch.Generator().manual_seed(3))
    # a threshold of 0 makes every head an induction head, exercising the full path
    out = induction.analyze(model, tok, pool, half=10, n_seqs=4, n_random=3, induction_threshold=0.0, text=text)
    assert out["id"] == "induction"
    assert len([r for r in out["ablations"] if r["kind"] == "head"]) == CFG.n_layers * CFG.n_heads
    assert out["circuit"]["random_baseline"]["n"] == 3
    assert out["circuit"]["induction_heads"]
    assert out["natural_text_repeat"]["half"] == 10
    json.dumps(out)


def test_untrained_model_has_no_induction(model, tok):
    out = induction.analyze(model, tok, torch.arange(CFG.vocab_size), half=10, n_seqs=4, n_random=3)
    assert out["circuit"]["heads"] == []
    verdict = judge(out)
    assert not verdict["keep"] and verdict["reasons"]


def test_judge_keeps_a_clear_circuit():
    b = {"id": "x", "title": "x", "examples": ["a"],
         "metric": {"clean": 1.0, "random": 3.0},
         "circuit": {"heads": [[0, 0]], "neurons": [], "metric": 2.5,
                     "random_baseline": {"metric_mean": 1.1, "metric_std": 0.1, "n": 20}}}
    assert judge(b)["keep"]
    b["circuit"]["metric"] = 1.15
    assert not judge(b)["keep"]


def test_copy_slots():
    assert induction.copy_slots([5, 6, 7, 5, 6, 9]) == [3]


def test_k_composition_bounds(model):
    v = induction.k_composition(model, (0, 0), (1, 1))
    assert 0.0 <= v <= 1.0


def test_find_circuit(model):
    x = torch.randint(CFG.vocab_size, (4, 24), generator=torch.Generator().manual_seed(2))
    mask = torch.zeros(4, 23)
    mask[:, 10:] = 1
    out = find_circuit(model, x, mask, head_min_effect=0.0, neuron_min_effect=0.0, neuron_shortlist=8,
                       max_heads=2, max_neurons=3, n_random=3)
    assert len(out["heads"]) <= 2 and len(out["neurons"]) <= 3
    assert len(out["head_rows"]) == CFG.n_layers * CFG.n_heads
    assert len(out["mlp_layers"]) == CFG.n_layers
    assert out["random_baseline"]["n"] == 3


SCENE = "Alas.\n\nKATHARINA:\nForward, I pray.\n\nHORTENSIO:\nSay as he says.\n\nKATHARINA:\nI will.\nNot: this.\n"


@pytest.fixture(scope="module")
def scene_tok():
    return Tokenizer.train(SCENE * 3, 262)


def test_headings_found(scene_tok):
    ids = scene_tok.encode(SCENE)
    found = speakers.headings(ids, scene_tok)
    assert [scene_tok.decode(list(h.name)) for h in found] == ["KATHARINA", "HORTENSIO", "KATHARINA"]
    assert all(scene_tok.token_str(ids[h.colon]) == ":" for h in found)
    # a colon inside a speech is not a heading, and the start only counts when asked
    assert len(speakers.headings(scene_tok.encode("ROMEO:\nAy.\n"), scene_tok)) == 0
    assert len(speakers.headings(scene_tok.encode("ROMEO:\nAy.\n"), scene_tok, starts_on_line=True)) == 1


def test_speaker_slots_split_seen_and_unseen(scene_tok):
    ids = scene_tok.encode(SCENE)
    x = torch.tensor([ids])
    s = speakers.speaker_slots(x, scene_tok)
    found = speakers.headings(ids, scene_tok)
    assert s.colon == [(0, h.colon - 1) for h in found]
    third = found[2]
    assert third.colon - third.start > 2
    assert s.name_seen == [(0, k - 1) for k in range(third.start + 1, third.colon)]
    assert all(t < found[2].start for _, t in s.name_unseen)
    mask = speakers.to_mask(s.colon, (1, len(ids) - 1))
    assert mask.sum() == len(found)
