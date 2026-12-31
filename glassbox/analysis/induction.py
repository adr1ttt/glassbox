"""In-context copying: induction heads and the previous-token heads behind them."""

from __future__ import annotations

import torch

from ..model import GPT
from ..tokenizer import Tokenizer
from . import heads as hs
from .common import (HeadRef, ablation, all_heads, fraction_explained, group_row, head_label, head_scan,
                     masked_loss_metric, random_baseline)
from .examples import check_examples


def repeat_masks(n_seqs: int, half: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Masks over the T-1 prediction slots of a twice-repeated sequence.

    Slot t predicts token t+1. The first-half mask covers predictions that
    stay inside the first copy; the second-half mask covers predictions of
    tokens 1..half-1 of the second copy, all of which have been seen before.
    """
    T = 2 * half
    t = torch.arange(T - 1)
    first = (t < half - 1).expand(n_seqs, -1)
    second = (t >= half).expand(n_seqs, -1)
    return first, second


def k_composition(model: GPT, writer: HeadRef, reader: HeadRef) -> float:
    """Weight-based K-composition score (Elhage et al. 2021) between an earlier
    head's OV circuit and a later head's QK circuit, with the reader's LayerNorm
    gain folded in: ||W_QK diag(g) W_OV||_F / (||W_QK diag(g)||_F ||W_OV||_F).
    LayerNorm's centring and scaling are ignored, so treat it as a rough guide
    next to the ablation-based composition numbers."""
    return _composition(model, writer, reader, side="k")


def q_composition(model: GPT, writer: HeadRef, reader: HeadRef) -> float:
    return _composition(model, writer, reader, side="q")


def v_composition(model: GPT, writer: HeadRef, reader: HeadRef) -> float:
    return _composition(model, writer, reader, side="v")


def _head_mats(model: GPT, ref: HeadRef):
    cfg = model.cfg
    l, h = ref
    attn = model.blocks[l].attn
    d, dh = cfg.d_model, cfg.d_head
    W = attn.qkv.weight.detach()
    rows = slice(h * dh, (h + 1) * dh)
    q, k, v = W[:d][rows], W[d : 2 * d][rows], W[2 * d :][rows]
    o = attn.out.weight.detach()[:, rows]
    return q, k, v, o


def _composition(model: GPT, writer: HeadRef, reader: HeadRef, side: str) -> float:
    _, _, v_w, o_w = _head_mats(model, writer)
    q_r, k_r, _, _ = _head_mats(model, reader)
    g = model.blocks[reader[0]].ln1.weight.detach()
    ov = o_w @ v_w
    if side == "k":
        r = q_r.T @ (k_r * g)
        m = r @ ov
    elif side == "q":
        r = (q_r * g).T @ k_r
        m = ov.T @ r
    else:
        _, _, v_r, o_r = _head_mats(model, reader)
        r = o_r @ (v_r * g)
        m = r @ ov
    return (m.norm() / (r.norm() * ov.norm())).item()


def analyze(model: GPT, tok: Tokenizer, pool: torch.Tensor, *, half: int = 40, n_seqs: int = 64,
            induction_threshold: float = 0.3, feeder_drop: float = 0.2, n_random: int = 30,
            seed: int = 0, text: torch.Tensor | None = None) -> dict:
    """text: optional windows of real text; their first halves are repeated as a
    second check that copying (or its absence) is not an artefact of random tokens."""
    cfg = model.cfg
    x = hs.repeated_random_tokens(pool, n_seqs, half, seed)
    first, second = repeat_masks(n_seqs, half)
    metric = masked_loss_metric(model, x, second)
    clean = metric(None)
    random_ref = masked_loss_metric(model, x, first)(None)

    p = hs.patterns(model, x)
    ind = hs.induction_score(p, half)
    induction_heads = [ref for ref in all_heads(cfg) if ind[ref].item() >= induction_threshold]

    def mean_induction(ab=None) -> float:
        s = hs.induction_score(hs.patterns(model, x, ab), half)
        return float(torch.stack([s[r] for r in induction_heads]).mean()) if induction_heads else 0.0

    base_ind = mean_induction()
    # with no induction heads there is nothing for earlier heads to feed
    first_layer = min((l for l, _ in induction_heads), default=0)
    composition = []
    for ref in all_heads(cfg):
        if ref[0] >= first_layer:
            continue
        after = mean_induction(ablation([ref]))
        composition.append({
            "label": head_label(ref), "head": list(ref),
            "induction_score_after": after,
            "relative_drop": (base_ind - after) / base_ind if base_ind > 0 else 0.0,
            "k_composition": max(k_composition(model, ref, r) for r in induction_heads),
            "q_composition": max(q_composition(model, ref, r) for r in induction_heads),
            "v_composition": max(v_composition(model, ref, r) for r in induction_heads),
        })
    feeders = [tuple(c["head"]) for c in composition if c["relative_drop"] >= feeder_drop]

    rows = head_scan(metric, cfg)
    circuit = induction_heads + [f for f in feeders if f not in induction_heads]
    circuit_metric = metric(ablation(circuit))
    if induction_heads:
        rows.append(group_row("induction heads", metric, induction_heads))
    if feeders:
        rows.append(group_row("previous-token heads", metric, feeders))
    rows.append(group_row("all heads", metric, all_heads(cfg)))
    baseline = random_baseline(metric, cfg, len(circuit), n=n_random, seed=seed + 1, exclude_heads=circuit)

    examples = check_examples(model, tok, INDUCTION_PROMPTS, ablation(circuit), copy_slots)
    natural = _natural_repeat(model, text, ablation(circuit)) if text is not None else None
    return {
        "id": "induction",
        "title": "Copying what came before",
        "summary": _summary(induction_heads, feeders, clean, random_ref, circuit_metric, baseline),
        "metric": {"name": "loss on repeated half", "unit": "nats", "clean": clean, "random": random_ref,
                   "lower_is_better": True},
        "examples": [e["text"] for e in examples if e["changes"]],
        "example_checks": examples,
        "ablations": rows,
        "circuit": {
            "heads": [list(h) for h in circuit], "neurons": [], "metric": circuit_metric,
            "random_baseline": baseline,
            "fraction_explained": fraction_explained(clean, circuit_metric, random_ref),
            "induction_heads": [list(h) for h in induction_heads],
            "previous_token_heads": [list(h) for h in feeders],
        },
        "composition": {
            "induction_score_clean": base_ind,
            "rows": composition,
            "random_matrix_composition": _random_composition(model.cfg.d_model, model.cfg.d_head),
        },
        "natural_text_repeat": natural,
        "setup": {"half": half, "n_seqs": n_seqs, "induction_threshold": induction_threshold,
                  "feeder_drop": feeder_drop, "seed": seed},
    }


def copy_slots(ids: list[int]) -> list[int]:
    """Slots whose answer can be copied: the current token occurred before and
    the token that followed it then is the one that follows now."""
    out = []
    for t in range(1, len(ids) - 1):
        if any(ids[j] == ids[t] and ids[j + 1] == ids[t + 1] for j in range(t - 1)):
            out.append(t)
    return out


@torch.no_grad()
def _natural_repeat(model: GPT, text: torch.Tensor, ab) -> dict:
    half = text.shape[1] // 2
    x = torch.cat([text[:, :half], text[:, :half]], dim=1)
    first, second = repeat_masks(len(x), half)
    m_first, m_second = masked_loss_metric(model, x, first), masked_loss_metric(model, x, second)
    return {"half": half, "n_seqs": len(x), "first_half_loss": m_first(None), "second_half_loss": m_second(None),
            "second_half_loss_circuit_ablated": m_second(ab)}


def _random_composition(d: int, dh: int, n: int = 20) -> float:
    """Composition score between random Gaussian head matrices of the same shapes, for scale."""
    g = torch.Generator().manual_seed(0)
    vals = []
    for _ in range(n):
        q, k, v, o = (torch.randn(s, generator=g) for s in [(dh, d), (dh, d), (dh, d), (d, dh)])
        ov, qk = o @ v, q.T @ k
        vals.append((qk @ ov).norm() / (qk.norm() * ov.norm()))
    return float(torch.stack(vals).mean())


def _summary(ind, feeders, clean, random_ref, circuit_metric, baseline) -> str:
    if not ind:
        return (
            f"Shown a run of random tokens twice, the model does no better on the second copy than on the first "
            f"({clean:.2f} vs {random_ref:.2f} nats), and no head attends to the token after an earlier "
            f"occurrence of the current one. At this size and training length the model has not learned "
            f"in-context copying."
        )
    ih = ", ".join(head_label(h) for h in ind)
    fh = ", ".join(head_label(h) for h in feeders) or "no single earlier head"
    return (
        f"Shown a run of random tokens twice, the model predicts the second copy far better than the first "
        f"({clean:.2f} vs {random_ref:.2f} nats): it looks back to where the current token appeared before and "
        f"copies whatever followed it. Induction heads {ih} do the looking up; {fh} "
        f"shift each token's identity one position forward so the induction heads have something to match on. "
        f"Switching off these {len(ind) + len(feeders)} heads raises the loss to {circuit_metric:.2f} nats; "
        f"switching off the same number of other heads at random gives "
        f"{baseline['metric_mean']:.2f} ± {baseline['metric_std']:.2f}."
    )


INDUCTION_PROMPTS = [
    "Tybalt, Ganymede, Petruchio, Bardolph, Mercutio; Tybalt, Ganymede, Petruchio, Bardolph, Mercutio",
    "the raven and the lark, the fox and the mole, the owl. the raven and the lark, the fox and the mole, the owl.",
    "Signior Gremio, Signior Baptista, Lord Lucentio. Signior Gremio, Signior Baptista, Lord Lucentio.",
    "Fennel, rue, columbine, daisies, violets. Fennel, rue, columbine, daisies, violets.",
    "My password is zebra quill marmalade. Again: my password is zebra quill marmalade.",
]
