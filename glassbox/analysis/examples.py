"""Check that example prompts actually change when a circuit is switched off."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from ..model import GPT, Ablation
from ..tokenizer import Tokenizer

Slots = Callable[[list[int]], list[int]]


@torch.no_grad()
def check_examples(model: GPT, tok: Tokenizer, prompts: list[str], ab: Ablation,
                   slots: Slots | None = None, min_loss_increase: float = 0.5) -> list[dict]:
    """For each prompt, compare the clean and ablated model on the scored slots
    (slot t is the prediction of token t+1; by default every slot).

    An example counts as changed when the mean loss on its slots rises by at
    least min_loss_increase nats and the top prediction flips on at least one
    slot where the clean model had it right.
    """
    out = []
    for text in prompts:
        ids = tok.encode(text)[: model.cfg.n_ctx]
        x = torch.tensor([ids])
        s = torch.tensor(slots(ids) if slots else list(range(len(ids) - 1)))
        if len(s) == 0:
            continue
        target = x[0, 1:][s]
        clean = model(x)[0, :-1][s]
        abl = model(x, ab)[0, :-1][s]
        lc = F.cross_entropy(clean, target).item()
        la = F.cross_entropy(abl, target).item()
        right = clean.argmax(-1) == target
        flipped = right & (abl.argmax(-1) != target)
        out.append({
            "text": text,
            "slots": len(s),
            "clean_loss": lc,
            "ablated_loss": la,
            "clean_top1_acc": right.float().mean().item(),
            "ablated_top1_acc": (abl.argmax(-1) == target).float().mean().item(),
            "flipped": int(flipped.sum()),
            "changes": bool(la - lc >= min_loss_increase and flipped.any()),
        })
    return out
