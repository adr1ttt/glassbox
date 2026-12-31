import json

import pytest
import torch

from glassbox import export, train
from glassbox.model import load_checkpoint

STORY = (
    "Tom had a red ball. He liked to throw the ball to his dog. "
    "One day the ball went over the wall. Tom was sad, but his dog found it.\n"
)


def spec(steps=6, **train_overrides):
    t = {"steps": steps, "batch_size": 4, "lr": 0.003, "min_lr": 0.0003, "warmup": 2, "weight_decay": 0.1,
         "log_every": 3, "eval_every": 3, "eval_iters": 2, "calib_iters": 2, "seed": 0}
    t.update(train_overrides)
    return {
        "name": "smoke",
        "data": {"text": "corpus.txt", "dir": "data/smoke"},
        "model": {"vocab_size": 300, "n_ctx": 32, "d_model": 32, "n_layers": 2, "n_heads": 4, "d_mlp": 64,
                  "dropout": 0.0},
        "train": t,
    }


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus.txt").write_text(STORY * 60)
    return tmp_path


def write_spec(workdir, s):
    path = workdir / "cfg.json"
    path.write_text(json.dumps(s))
    return str(path)


def log_lines(workdir):
    return [json.loads(line) for line in (workdir / "runs/smoke/log.jsonl").read_text().splitlines()]


def test_train_export_smoke(workdir):
    train.main([write_spec(workdir, spec()), "--device", "cpu"])

    run = workdir / "runs/smoke"
    for name in ["ckpt.pt", "model.pt", "config.json", "log.jsonl"]:
        assert (run / name).exists(), name
    for name in ["tokenizer.json", "train.bin", "val.bin"]:
        assert (workdir / "data/smoke" / name).exists(), name

    logs = log_lines(workdir)
    assert [r["step"] for r in logs] == [3, 6]
    assert all("val_loss" in r for r in logs)

    model = load_checkpoint(run / "model.pt")
    assert any(b.attn.head_mean.abs().sum() > 0 for b in model.blocks), "calibrate() should fill head means"
    assert any(b.mlp.neuron_mean.abs().sum() > 0 for b in model.blocks)

    export.main([str(run / "model.pt"), "out/smoke.gbx"])
    assert (workdir / "out/smoke.gbx").stat().st_size > 0


def test_resume_continues_from_checkpoint(workdir, capsys):
    cfg = write_spec(workdir, spec(steps=3))
    train.main([cfg, "--device", "cpu"])
    train.main([cfg, "--device", "cpu", "--steps", "6"])
    assert "resuming from step 3" in capsys.readouterr().out
    assert [r["step"] for r in log_lines(workdir)] == [3, 6]
    assert torch.load(workdir / "runs/smoke/model.pt", weights_only=False)["step"] == 6


def test_grad_accum_runs(workdir):
    train.main([write_spec(workdir, spec(steps=3, grad_accum=2)), "--device", "cpu"])
    assert log_lines(workdir)[-1]["step"] == 3


def test_lr_schedule():
    t = {"lr": 1.0, "min_lr": 0.1, "warmup": 10, "steps": 110}
    assert train.lr_at(0, t) == pytest.approx(0.1)
    assert train.lr_at(9, t) == pytest.approx(1.0)
    assert train.lr_at(60, t) == pytest.approx(0.55)
    assert train.lr_at(110, t) == pytest.approx(0.1)
    assert train.lr_at(500, t) == pytest.approx(0.1)
