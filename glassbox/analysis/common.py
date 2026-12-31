"""Loading, batching and ablation helpers shared by the analyses."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from ..data import Batches
from ..model import GPT, Ablation, Config
from ..train import calibrate

HeadRef = tuple[int, int]
NeuronRef = tuple[int, int]
Metric = Callable[[Ablation | None], float]


@dataclass
class Loaded:
    model: GPT
    checkpoint: dict
    calibrated_here: bool


def load(path: str | Path, train_bin: str | Path | None = None, calib_iters: int = 20) -> Loaded:
    """Load a final model.pt or an in-progress ckpt.pt.

    The file is copied first so a checkpoint being rewritten by a running
    training job cannot be read half-written. If the ablation means were never
    filled in (ckpt.pt is saved before calibration), they are computed here
    from train_bin, by default the training data named in the checkpoint.
    """
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "model.pt"
        shutil.copyfile(path, local)
        ck = torch.load(local, map_location="cpu", weights_only=False)
    model = GPT(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    calibrated = any(b.attn.head_mean.abs().sum() > 0 for b in model.blocks)
    if not calibrated:
        if train_bin is None:
            train_bin = Path(ck["spec"]["data"]["dir"]) / "train.bin"
        calibrate(model, Batches(train_bin, model.cfg.n_ctx, 16, seed=1234), calib_iters, "cpu")
    return Loaded(model, ck, not calibrated)


def all_heads(cfg: Config) -> list[HeadRef]:
    return [(l, h) for l in range(cfg.n_layers) for h in range(cfg.n_heads)]


def head_label(ref: HeadRef) -> str:
    return f"L{ref[0]} H{ref[1]}"


def neuron_label(ref: NeuronRef) -> str:
    return f"L{ref[0]} N{ref[1]}"


def ablation(heads: Iterable[HeadRef] = (), neurons: Iterable[NeuronRef] = (), mode: str = "mean") -> Ablation:
    return Ablation(heads={tuple(h) for h in heads}, neurons={tuple(n) for n in neurons}, mode=mode)


def token_losses(model: GPT, x: torch.Tensor, ab: Ablation | None = None, batch: int = 32) -> torch.Tensor:
    """Per-position next-token loss, shape [B, T-1]."""
    out = []
    for i in range(0, len(x), batch):
        xb = x[i : i + batch]
        logits = model(xb, ab)[:, :-1]
        out.append(F.cross_entropy(logits.transpose(1, 2), xb[:, 1:], reduction="none"))
    return torch.cat(out)


def masked_loss_metric(model: GPT, x: torch.Tensor, mask: torch.Tensor, batch: int = 32) -> Metric:
    """Mean loss over the positions where mask [B, T-1] is set; mask[b, t] scores predicting x[b, t+1]."""
    mask = mask.bool()

    @torch.no_grad()
    def metric(ab: Ablation | None = None) -> float:
        return token_losses(model, x, ab, batch)[mask].mean().item()

    return metric


def row(label: str, kind: str, value: float, heads: Iterable = (), neurons: Iterable = ()) -> dict:
    """One entry of a behaviour's "ablations" list."""
    return {"label": label, "kind": kind, "heads": [list(h) for h in heads],
            "neurons": [list(n) for n in neurons], "metric": value}


def group_row(label: str, metric: Metric, heads: Iterable = (), neurons: Iterable = ()) -> dict:
    heads, neurons = [tuple(h) for h in heads], [tuple(n) for n in neurons]
    return row(label, "group", metric(ablation(heads, neurons)), heads, neurons)


def head_scan(metric: Metric, cfg: Config) -> list[dict]:
    return [row(head_label(ref), "head", metric(ablation([ref])), [ref]) for ref in all_heads(cfg)]


def random_baseline(metric: Metric, cfg: Config, n_heads: int, n_neurons: int = 0, n: int = 30,
                    seed: int = 0, exclude_heads: Iterable[HeadRef] = (),
                    exclude_neurons: Iterable[NeuronRef] = ()) -> dict:
    """Ablate n_heads random heads (and n_neurons random neurons) n times.

    The circuit itself is excluded from the draws so the baseline answers
    "what does switching off this many *other* components do".
    """
    rng = np.random.default_rng(seed)
    excluded = {tuple(h) for h in exclude_heads}
    pool = [h for h in all_heads(cfg) if h not in excluded]
    skip = {l * cfg.d_mlp + n for l, n in exclude_neurons}
    neuron_pool = np.array([f for f in range(cfg.n_layers * cfg.d_mlp) if f not in skip])
    vals = []
    for _ in range(n):
        heads = [pool[i] for i in rng.choice(len(pool), size=min(n_heads, len(pool)), replace=False)]
        neurons = []
        if n_neurons:
            flat = rng.choice(neuron_pool, size=n_neurons, replace=False)
            neurons = [(int(f) // cfg.d_mlp, int(f) % cfg.d_mlp) for f in flat]
        vals.append(metric(ablation(heads, neurons)))
    v = np.array(vals)
    return {"metric_mean": float(v.mean()), "metric_std": float(v.std(ddof=1) if n > 1 else 0.0), "n": n,
            "excludes_circuit": bool(excluded or skip)}


def fraction_explained(clean: float, ablated: float, floor: float) -> float:
    """Share of the gap between the clean metric and a no-behaviour reference
    that ablating a set of components closes."""
    gap = floor - clean
    return float((ablated - clean) / gap) if abs(gap) > 1e-9 else 0.0


def neuron_attribution(model: GPT, x: torch.Tensor, mask: torch.Tensor, batch: int = 16) -> torch.Tensor:
    """First-order estimate of each MLP neuron's mean-ablation effect on the masked loss.

    For neuron n with activation a and mean m, the change in loss from setting
    a to m is approximately (m - a) * dL/da, summed over positions. Used only
    to shortlist neurons; every reported number comes from a real ablation.
    """
    cfg = model.cfg
    total = torch.zeros(cfg.n_layers, cfg.d_mlp)
    mask = mask.bool()
    n = mask.sum().clamp(min=1)
    for i in range(0, len(x), batch):
        xb, mb = x[i : i + batch], mask[i : i + batch]
        cache: dict = {}
        with torch.enable_grad():
            logits = model(xb, cache=cache)
            acts = [cache[f"mlp.{l}.post"] for l in range(cfg.n_layers)]
            for a in acts:
                a.retain_grad()
            losses = F.cross_entropy(logits[:, :-1].transpose(1, 2), xb[:, 1:], reduction="none")
            (losses * mb).sum().backward()
        for l, a in enumerate(acts):
            delta = model.blocks[l].mlp.neuron_mean - a.detach()
            total[l] += (delta * a.grad).sum(dim=(0, 1))
    model.zero_grad(set_to_none=True)
    return total / n


def train_info(path: str | Path, ck: dict, model: GPT) -> dict:
    info = {"steps": int(ck.get("step", 0)), "params": sum(p.numel() for p in model.parameters())}
    log = Path(path).parent / "log.jsonl"
    if log.exists():
        vals = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        vals = [r for r in vals if "val_loss" in r and r["step"] <= info["steps"]]
        if vals:
            info["val_loss"] = vals[-1]["val_loss"]
    return info


def judge(behaviour: dict, min_gap: float = 0.5, min_z: float = 3.0) -> dict:
    """Decide whether a measured behaviour holds up well enough to show.

    It must exist (clean metric at least min_gap better than its reference),
    have a non-empty circuit that hurts more than random ablations of the same
    size by min_z standard deviations, and have at least one example prompt
    that visibly changes when the circuit is switched off.
    """
    m, c = behaviour["metric"], behaviour["circuit"]
    rb = c["random_baseline"]
    empty = not c["heads"] and not c["neurons"]
    if empty:
        z = 0.0
    elif rb["metric_std"] > 0:
        z = (c["metric"] - rb["metric_mean"]) / rb["metric_std"]
    else:
        z = float("inf") if c["metric"] > rb["metric_mean"] else 0.0
    reasons = []
    if m["random"] - m["clean"] < min_gap:
        reasons.append(f"the model barely does it: clean {m['clean']:.2f} vs reference {m['random']:.2f} nats")
    if empty:
        reasons.append("no component passes the selection threshold")
    elif z < min_z:
        reasons.append(f"circuit is only {z:.1f} std above random ablations of the same size")
    if not behaviour["examples"]:
        reasons.append("no example prompt changes visibly when the circuit is off")
    return {"id": behaviour["id"], "title": behaviour["title"], "clean": m["clean"], "reference": m["random"],
            "circuit_heads": c["heads"], "circuit_neurons": c["neurons"], "circuit_metric": c["metric"],
            "random_mean": rb["metric_mean"], "random_std": rb["metric_std"], "circuit_vs_random_z": z,
            "examples": len(behaviour["examples"]), "keep": not reasons, "reasons": reasons}
