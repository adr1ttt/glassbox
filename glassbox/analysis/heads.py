"""Attention-pattern scores for every head."""

from __future__ import annotations

import torch

from ..model import GPT, Ablation


def repeated_random_tokens(pool: torch.Tensor, n_seqs: int, half: int, seed: int) -> torch.Tensor:
    """n_seqs sequences of `half` random tokens drawn from pool, each repeated twice: [n_seqs, 2*half]."""
    g = torch.Generator().manual_seed(seed)
    first = pool[torch.randint(len(pool), (n_seqs, half), generator=g)]
    return torch.cat([first, first], dim=1)


@torch.no_grad()
def patterns(model: GPT, x: torch.Tensor, ab: Ablation | None = None, batch: int = 32) -> torch.Tensor:
    """Attention patterns stacked as [n_layers, B, n_heads, T, T]."""
    chunks = []
    for i in range(0, len(x), batch):
        cache: dict = {}
        model(x[i : i + batch], ab, cache)
        chunks.append(torch.stack([cache[f"attn.{l}.pattern"] for l in range(model.cfg.n_layers)]))
    return torch.cat(chunks, dim=1)


def previous_token_score(p: torch.Tensor) -> torch.Tensor:
    """Mean attention from each position to the one before it. p: [L, B, H, T, T] -> [L, H]."""
    return p.diagonal(offset=-1, dim1=-2, dim2=-1).mean(dim=(1, 3))


def induction_score(p: torch.Tensor, half: int) -> torch.Tensor:
    """On a sequence repeated twice, mean attention from position i of the second
    copy to the token right after the earlier occurrence of the same token (i - half + 1)."""
    return p.diagonal(offset=-(half - 1), dim1=-2, dim2=-1)[..., 1:].mean(dim=(1, 3))


def duplicate_token_score(p: torch.Tensor, half: int) -> torch.Tensor:
    """On a sequence repeated twice, mean attention from position i of the second
    copy to the earlier occurrence of the same token (i - half)."""
    return p.diagonal(offset=-half, dim1=-2, dim2=-1).mean(dim=(1, 3))


def head_scores(model: GPT, text: torch.Tensor, repeated: torch.Tensor, half: int) -> dict:
    """text: natural-text windows for the previous-token score; repeated: output of repeated_random_tokens."""
    p_text = patterns(model, text)
    p_rep = patterns(model, repeated)
    return {
        "previous_token": previous_token_score(p_text),
        "induction": induction_score(p_rep, half),
        "duplicate_token": duplicate_token_score(p_rep, half),
    }
