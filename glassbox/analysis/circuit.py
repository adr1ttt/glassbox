"""Find the heads and MLP neurons behind a loss-on-chosen-positions metric."""

from __future__ import annotations

import torch

from ..model import GPT
from .common import (ablation, all_heads, fraction_explained, group_row, head_scan, masked_loss_metric,
                     neuron_attribution, neuron_label, random_baseline, row)


def find_circuit(model: GPT, x: torch.Tensor, mask: torch.Tensor, *, head_min_effect: float = 0.1,
                 max_heads: int = 6, neuron_shortlist: int = 48, neuron_min_effect: float = 0.03,
                 max_neurons: int = 12, n_random: int = 30, seed: int = 0) -> dict:
    """Scan single heads and the most promising neurons by mean ablation, then
    ablate everything that individually matters, together.

    A head (neuron) joins the circuit when ablating it alone raises the metric
    by at least head_min_effect (neuron_min_effect) nats. Neurons are first
    shortlisted by a gradient estimate, then every shortlisted one is ablated
    for real; only real ablation numbers are reported.
    """
    cfg = model.cfg
    metric = masked_loss_metric(model, x, mask)
    clean = metric(None)
    heads_rows = head_scan(metric, cfg)
    ranked = sorted(heads_rows, key=lambda r: -r["metric"])
    heads = [tuple(r["heads"][0]) for r in ranked[:max_heads] if r["metric"] - clean >= head_min_effect]

    est = neuron_attribution(model, x, mask)
    flat = est.flatten().topk(neuron_shortlist).indices
    neuron_rows = []
    for f in flat.tolist():
        ref = (f // cfg.d_mlp, f % cfg.d_mlp)
        r = row(neuron_label(ref), "neuron", metric(ablation(neurons=[ref])), neurons=[ref])
        r["estimate"] = clean + est[ref].item()
        neuron_rows.append(r)
    neuron_rows.sort(key=lambda r: -r["metric"])
    neurons = [tuple(r["neurons"][0]) for r in neuron_rows[:max_neurons] if r["metric"] - clean >= neuron_min_effect]

    per_layer = []
    for l in range(cfg.n_layers):
        top = [r for r in neuron_rows if r["neurons"][0][0] == l][:5]
        per_layer.append({"layer": l, "top": top,
                          "all_neurons_metric": metric(ablation(neurons=[(l, n) for n in range(cfg.d_mlp)]))})

    circuit_metric = metric(ablation(heads, neurons))
    groups = []
    if heads:
        groups.append(group_row("circuit heads", metric, heads))
    if neurons:
        groups.append(group_row("circuit neurons", metric, neurons=neurons))
    groups.append(group_row("all heads", metric, all_heads(cfg)))
    floor = groups[-1]["metric"]
    baseline = random_baseline(metric, cfg, len(heads), len(neurons), n=n_random, seed=seed + 1,
                               exclude_heads=heads, exclude_neurons=neurons)
    return {
        "metric": metric, "clean": clean, "all_heads": floor,
        "heads": heads, "neurons": neurons,
        "head_rows": heads_rows, "neuron_rows": neuron_rows, "group_rows": groups, "mlp_layers": per_layer,
        "circuit_metric": circuit_metric, "random_baseline": baseline,
        "fraction_explained": fraction_explained(clean, circuit_metric, floor),
    }
