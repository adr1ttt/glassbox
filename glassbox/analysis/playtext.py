"""Behaviours specific to the layout of the play text.

Every speech in tiny Shakespeare opens with a heading line: a blank line, the
speaker's name (usually in capitals), a colon, a newline; the speech follows
in short lines. This module finds those structures in token windows, marks the
prediction slots that belong to them, and measures the candidate behaviours.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from ..model import GPT
from ..tokenizer import Tokenizer
from .circuit import find_circuit
from .common import ablation, all_heads, fraction_explained, group_row, masked_loss_metric
from .examples import check_examples


@dataclass
class Heading:
    start: int                # index of the first name token
    colon: int                # index of the ':' token
    name: tuple[int, ...]     # the name's token ids


@dataclass
class SpeakerSlots:
    colon: list[tuple[int, int]] = field(default_factory=list)        # (window, slot) predicting ':'
    name_seen: list[tuple[int, int]] = field(default_factory=list)    # later name tokens, name already used
    name_unseen: list[tuple[int, int]] = field(default_factory=list)  # later name tokens, first use in window


def _is_name_piece(s: str) -> bool:
    body = s.lstrip(" ")
    return (body.isalpha() and body.isascii()) or s == " "


def headings(ids: list[int], tok: Tokenizer, starts_on_line: bool = False) -> list[Heading]:
    """Speaker headings in a token sequence. A heading opens after a blank line;
    with starts_on_line, a heading at the very start counts too."""
    strs = [tok.token_str(i) for i in ids]

    def after_blank(i: int) -> bool:
        if i == 0:
            return starts_on_line
        prev = strs[i - 1]
        if prev.endswith("\n\n"):
            return True
        if not prev.endswith("\n"):
            return False
        return starts_on_line if i == 1 else strs[i - 2].endswith("\n")

    out = []
    i = 0
    while i < len(ids):
        if strs[i][:1].isupper() and after_blank(i):
            j = i
            while j < len(ids) and _is_name_piece(strs[j]):
                j += 1
            if j + 1 < len(ids) and strs[j] == ":" and strs[j + 1].startswith("\n"):
                out.append(Heading(i, j, tuple(ids[i:j])))
                i = j
        i += 1
    return out


def speaker_slots(windows: torch.Tensor, tok: Tokenizer) -> SpeakerSlots:
    """Slot t of a window is the prediction of token t+1."""
    slots = SpeakerSlots()
    for w, row in enumerate(windows.tolist()):
        seen: set[tuple[int, ...]] = set()
        for h in headings(row, tok):
            slots.colon.append((w, h.colon - 1))
            bucket = slots.name_seen if h.name in seen else slots.name_unseen
            bucket.extend((w, k - 1) for k in range(h.start + 1, h.colon))
            seen.add(h.name)
    return slots


def to_mask(slots: list[tuple[int, int]], shape: tuple[int, int]) -> torch.Tensor:
    mask = torch.zeros(shape, dtype=torch.bool)
    if slots:
        idx = torch.tensor(slots)
        mask[idx[:, 0], idx[:, 1]] = True
    return mask


def colon_slots(tok: Tokenizer) -> Callable[[list[int]], list[int]]:
    return lambda ids: [h.colon - 1 for h in headings(ids, tok, starts_on_line=True)]


def seen_name_slots(tok: Tokenizer) -> Callable[[list[int]], list[int]]:
    def slots(ids):
        seen, out = set(), []
        for h in headings(ids, tok, starts_on_line=True):
            if h.name in seen:
                out.extend(range(h.start, h.colon - 1))
            seen.add(h.name)
        return out
    return slots


def line_end_mask(windows: torch.Tensor, tok: Tokenizer) -> torch.Tensor:
    """Slots predicting the newline that ends a line of a speech (not a heading, not a blank line)."""
    mask = torch.zeros(windows.shape[0], windows.shape[1] - 1, dtype=torch.bool)
    for w, row in enumerate(windows.tolist()):
        strs = [tok.token_str(i) for i in row]
        for t in range(1, len(row) - 1):
            if strs[t + 1] == "\n" and strs[t] != ":" and not strs[t].endswith("\n"):
                mask[w, t] = True
    return mask


def line_end_slots(tok: Tokenizer) -> Callable[[list[int]], list[int]]:
    def slots(ids):
        return line_end_mask(torch.tensor([ids]), tok)[0].nonzero().flatten().tolist()
    return slots


def val_excerpts(val: torch.Tensor, tok: Tokenizer, n: int = 16, length: int = 72) -> list[str]:
    """Short passages of the validation text, each starting at a speaker heading
    and cut at the end of a line."""
    out = []
    for row in val.tolist():
        hs = headings(row, tok)
        if not hs:
            continue
        text = tok.decode(row[hs[0].start : hs[0].start + length])
        text = text[: text.rfind("\n") + 1] if "\n" in text else text
        out.append(text)
        if len(out) == n:
            break
    return out


@torch.no_grad()
def heading_attention(model: GPT, val: torch.Tensor, tok: Tokenizer, heads: list) -> list[dict]:
    """Where the given heads look from the last token of a speaker's name (the
    position that has to predict the colon): the blank line before the name,
    the name's own earlier tokens, the token itself, or anywhere else."""
    sums = {tuple(h): torch.zeros(4) for h in heads}
    count = 0
    for w, row in enumerate(val.tolist()):
        cache: dict = {}
        model(val[w : w + 1], cache=cache)
        for h in headings(row, tok):
            q = h.colon - 1
            for l, hd in sums:
                p = cache[f"attn.{l}.pattern"][0, hd, q]
                newline = p[h.start - 1].item()
                name = p[h.start : q].sum().item()
                own = p[q].item()
                sums[(l, hd)] += torch.tensor([newline, name, own, 1 - newline - name - own])
            count += 1
    return [{"head": list(k), "newline_before_name": v[0].item() / count, "earlier_name_tokens": v[1].item() / count,
             "same_token": v[2].item() / count, "elsewhere": v[3].item() / count, "n": count}
            for k, v in sums.items()] if count else []


def _behaviour(model: GPT, tok: Tokenizer, x: torch.Tensor, mask: torch.Tensor, *, id: str, title: str,
               metric_name: str, reference: float, reference_label: str, prompts: list[str], slots,
               n_random: int, seed: int, extra_rows: list[dict], max_examples: int = 4) -> dict:
    found = find_circuit(model, x, mask, n_random=n_random, seed=seed)
    clean, cm = found["clean"], found["circuit_metric"]
    examples = check_examples(model, tok, prompts, ablation(found["heads"], found["neurons"]), slots)
    examples.sort(key=lambda e: (not e["changes"], e["clean_loss"] - e["ablated_loss"]))
    return {
        "id": id,
        "title": title,
        "summary": "",
        "metric": {"name": metric_name, "unit": "nats", "clean": clean, "random": reference,
                   "random_label": reference_label, "lower_is_better": True, "n_positions": int(mask.sum())},
        "examples": [e["text"] for e in examples if e["changes"]][:max_examples],
        "example_checks": examples,
        "ablations": found["head_rows"] + found["neuron_rows"] + found["group_rows"] + extra_rows,
        "mlp_layers": found["mlp_layers"],
        "circuit": {
            "heads": [list(h) for h in found["heads"]], "neurons": [list(n) for n in found["neurons"]],
            "metric": cm, "random_baseline": found["random_baseline"],
            "fraction_explained": fraction_explained(clean, cm, reference),
            "all_heads_metric": found["all_heads"],
        },
    }


def analyze(model: GPT, tok: Tokenizer, val: torch.Tensor, induction_heads: list, *, n_random: int = 30,
            seed: int = 0, log=print) -> list[dict]:
    """Measure the candidate play-text behaviours on the validation windows.
    Returns every candidate; analyze.py keeps the ones that pass common.judge."""
    slots = speaker_slots(val, tok)
    shape = (val.shape[0], val.shape[1] - 1)
    induction_heads = [tuple(h) for h in induction_heads]
    out = []
    excerpts = val_excerpts(val, tok)

    def no_heads(metric):
        return metric(ablation(all_heads(model.cfg)))

    def induction_row(label, metric):
        return [group_row(label, metric, induction_heads)] if induction_heads else []

    colon = to_mask(slots.colon, shape)
    m_colon = masked_loss_metric(model, val, colon)
    b = _behaviour(
        model, tok, val, colon, id="speaker_colon", title="Knowing where a name ends",
        metric_name="loss on the ':' that closes a speaker's name", reference=no_heads(m_colon),
        reference_label="all heads mean-ablated", prompts=COLON_PROMPTS + excerpts, slots=colon_slots(tok),
        n_random=n_random, seed=seed, extra_rows=induction_row("induction circuit", m_colon))
    b["summary"] = _colon_summary(b)
    b["circuit"]["attention"] = heading_attention(model, val, tok, b["circuit"]["heads"])
    out.append(b)
    log("speaker_colon measured")

    seen, unseen = to_mask(slots.name_seen, shape), to_mask(slots.name_unseen, shape)
    m_seen, m_unseen = masked_loss_metric(model, val, seen), masked_loss_metric(model, val, unseen)
    b = _behaviour(
        model, tok, val, seen, id="speaker_recall", title="Remembering who is on stage",
        metric_name="loss on the rest of a speaker's name, name used before in the window",
        reference=m_unseen(None), reference_label="same, name not used before in the window",
        prompts=RECALL_PROMPTS + excerpts, slots=seen_name_slots(tok), n_random=n_random, seed=seed,
        extra_rows=induction_row("induction circuit", m_seen)
        + induction_row("induction circuit, unseen names", m_unseen))
    b["summary"] = _recall_summary(b)
    out.append(b)
    log("speaker_recall measured")

    ends = line_end_mask(val, tok)
    m_ends = masked_loss_metric(model, val, ends)
    b = _behaviour(
        model, tok, val, ends, id="line_end", title="Ending a line of verse",
        metric_name="loss on the newline that ends a line of a speech", reference=no_heads(m_ends),
        reference_label="all heads mean-ablated", prompts=LINE_PROMPTS + excerpts, slots=line_end_slots(tok),
        n_random=n_random, seed=seed, extra_rows=[])
    b["summary"] = _line_summary(b)
    out.append(b)
    log("line_end measured")
    return out


def _components(c: dict) -> str:
    parts = []
    if c["heads"]:
        parts.append(("head " if len(c["heads"]) == 1 else "heads ") + ", ".join(f"L{l} H{h}" for l, h in c["heads"]))
    if c["neurons"]:
        parts.append(f"{len(c['neurons'])} MLP neuron" + ("s" if len(c["neurons"]) > 1 else ""))
    return " and ".join(parts) or "no single component"


def _versus(c: dict) -> str:
    rb = c["random_baseline"]
    return (f"switching off {_components(c)} raises it to {c['metric']:.2f}, while the same number of random "
            f"components gives {rb['metric_mean']:.2f} ± {rb['metric_std']:.2f}.")


def _colon_summary(b) -> str:
    m = b["metric"]
    return (
        f"Every speech opens with the speaker's name and a colon. Names are split into several tokens "
        f"(HORTENSIO is H-OR-T-EN-S-IO), so to put the colon in the right place the model has to know the "
        f"name is complete. The colon costs {m['clean']:.2f} nats on average, against {m['random']:.2f} with "
        f"every attention head switched off; " + _versus(b["circuit"])
    )


def _recall_summary(b) -> str:
    m = b["metric"]
    return (
        f"Once a character has spoken in the scene, does the model spell their name more easily the next "
        f"time? The rest of a repeated name costs {m['clean']:.2f} nats per token, against {m['random']:.2f} "
        f"for a name not yet used in the window; " + _versus(b["circuit"])
    )


def _line_summary(b) -> str:
    m = b["metric"]
    return (
        f"Speeches are set in short lines, so the model has to judge when a line is done. The newline at the "
        f"end of a speech line costs {m['clean']:.2f} nats, against {m['random']:.2f} with every attention "
        f"head switched off; " + _versus(b["circuit"])
    )


# Short scenes in the corpus's layout. Examples are kept only when switching
# the circuit off visibly changes the model's predictions on them.
COLON_PROMPTS = [
    "HORTENSIO:\nSay as he says, or we shall never go.\n\nKATHARINA:\nForward, I pray.\n\n"
    "HORTENSIO:\nPetruchio, go thy ways.\n\nKATHARINA:\nI will.",
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n\n"
    "First Citizen:\nYou are all resolved rather to die than to famish?",
    "ROMEO:\nShe speaks.\n\nJULIET:\nAy me!\n\nROMEO:\nO, speak again, bright angel!\n\nJULIET:\nO Romeo, Romeo!",
    "MENENIUS:\nWhat work's, my countrymen, in hand?\n\nCOMINIUS:\nYou have made good work.\n\n"
    "MENENIUS:\nWhat news?",
]

LINE_PROMPTS = [
    "ROMEO:\nBut, soft! what light through yonder window breaks?\nIt is the east, and Juliet is the sun.\n"
    "Arise, fair sun, and kill the envious moon,\nWho is already sick and pale with grief,\n",
    "KING RICHARD III:\nNow is the winter of our discontent\nMade glorious summer by this sun of York;\n"
    "And all the clouds that lour'd upon our house\nIn the deep bosom of the ocean buried.\n",
]

RECALL_PROMPTS = [
    "VINCENTIO:\nWhat is his name?\n\nPETRUCHIO:\nLucentio, gentle sir.\n\nVINCENTIO:\nHappily we met.\n\n"
    "PETRUCHIO:\nThe happier for thy son.",
    "GREMIO:\nGood morrow, neighbour Baptista.\n\nBAPTISTA:\nGood morrow, neighbour Gremio.\n\n"
    "GREMIO:\nAnd you, good sir!\n\nBAPTISTA:\nYou are welcome, sir.",
    "POLIXENES:\nNine changes of the watery star.\n\nLEONTES:\nStay your thanks a while.\n\n"
    "POLIXENES:\nSir, that's to-morrow.\n\nLEONTES:\nWe'll part the time.",
    "AUTOLYCUS:\nI am a poor fellow, sir.\n\nCLOWN:\nWhat, art thou robbed?\n\nAUTOLYCUS:\nAy, sir.\n\n"
    "CLOWN:\nLend me thy hand.",
]
