"""Reference outputs for the browser engine's parity tests.

Builds a small random model, rounds it to float16 the way export() stores it,
and records what PyTorch computes: token ids, logits under several ablations,
attention patterns and MLP activations. web/test/*.test.ts compare against them.

    python scripts/make_fixtures.py [--out web/test/fixtures]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from glassbox.export import export, round_to_f16  # noqa: E402
from glassbox.model import GPT, Ablation, Config  # noqa: E402
from glassbox.tokenizer import Tokenizer  # noqa: E402

TRAIN_TEXT = """\
First Citizen: Before we proceed any further, hear me speak.
All: Speak, speak. We're resolved; we'll not starve. You'd rather die?
It's 1609 and the price is 42 pence, or 3.50 for two; that's 100% too dear!
The café on the corner — open since 1887 — serves crème brûlée. ✓ Done.
    Indented lines,   runs of   spaces,\ttabs\tand

blank lines all show up in real text. She'll say: "I've seen it," and he'd nod.
""" * 3

TOKENIZER_CASES = [
    "",
    "hello world",
    "Hello, World!",
    "We're here; they'll go, you've seen, I'm done, she'd left, it's his, don't.",
    "'s 't 're 've 'm 'll 'd 'S 'LL",
    "multiple    spaces   between  words",
    "  leading and trailing spaces   ",
    "line one\nline two\n\n\nline five\n",
    "\ttabs\tand\r\nwindows newlines\r\n",
    "digits 0 12 345 6789 3.14159 1,000,000 2nd 4th",
    "punctuation!!! ??? ... --- (parens) [brackets] {braces} @#$%^&*",
    "café — ✓",
    "naïve résumé, crème brûlée, 日本語, emoji 🙂🚀 and ZWJ 👩‍💻",
    "mixed\u00a0nbsp\u2003em-space\u3000ideographic\u0085nel\u001cfs",
    "trailing whitespace before letter \n x",
    "First Citizen: Before we proceed any further, hear me speak.",
]


def ablation_cases(cfg: Config):
    return [
        ("none", Ablation()),
        ("mean_heads_neurons", Ablation(heads={(0, 1), (1, 2)}, neurons={(0, 5), (1, 17), (1, 100)}, mode="mean")),
        ("zero_heads_neurons", Ablation(heads={(0, 0), (1, 3)}, neurons={(0, 3), (0, 90), (1, 40)}, mode="zero")),
        ("mean_all_heads_layer0", Ablation(heads={(0, h) for h in range(cfg.n_heads)}, mode="mean")),
        ("zero_neurons_only", Ablation(neurons={(1, n) for n in range(0, cfg.d_mlp, 7)}, mode="zero")),
    ]


def build_model(vocab_size: int, seed: int) -> GPT:
    cfg = Config(vocab_size=vocab_size, n_ctx=64, d_model=32, n_layers=2, n_heads=4, d_mlp=128, dropout=0.0)
    torch.manual_seed(seed)
    model = GPT(cfg)
    # The default init is close to uniform; use larger weights so attention
    # patterns and logits are far from trivial and a wrong index shows up.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("ln1.weight") or name.endswith("ln2.weight") or name == "ln_f.weight":
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.3 * torch.randn_like(p))
        for block in model.blocks:
            block.attn.head_mean.copy_(0.5 * torch.randn_like(block.attn.head_mean))
            block.mlp.neuron_mean.copy_(0.5 * torch.randn_like(block.mlp.neuron_mean))
    model.eval()
    return round_to_f16(model)


def flat(t: torch.Tensor) -> list[float]:
    return [float(f"{v:.7g}") for v in t.reshape(-1).tolist()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="web/test/fixtures")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.train(TRAIN_TEXT, 300)
    model = build_model(tok.vocab_size, args.seed)
    cfg = model.cfg
    export(model, tok, out / "small.gbx", meta={"name": "parity-fixture", "seed": args.seed})

    tokenizer = {
        "vocab_size": tok.vocab_size,
        "cases": [{"text": s, "ids": tok.encode(s), "decoded": tok.decode(tok.encode(s))} for s in TOKENIZER_CASES],
        "token_strs": [tok.token_str(i) for i in range(tok.vocab_size)],
        # raw byte ids that are not valid UTF-8 on their own
        "decode_cases": [
            {"ids": ids, "text": tok.decode(ids)}
            for ids in ([0xC3], [0xC3, 97], [0xE2, 0x9C], [0xE2, 0x9C, 0x93], [0xFF, 0xFE, 65], [0xF0, 0x9F, 0x99])
        ],
    }

    prompts = {
        "short": "First Citizen: We're resolved; we'll not starve. The café — ✓ 42!",
        "full": (TRAIN_TEXT * 2),
    }
    runs = []
    with torch.no_grad():
        for key, text in prompts.items():
            ids = tok.encode(text)[: cfg.n_ctx]
            idx = torch.tensor([ids])
            cases = ablation_cases(cfg) if key == "short" else ablation_cases(cfg)[:2]
            for name, abl in cases:
                cache: dict = {}
                pattern_layers = range(cfg.n_layers) if name == "none" else [cfg.n_layers - 1]
                logits = model(idx, abl, cache)[0]
                runs.append({
                    "prompt": key,
                    "text": text,
                    "ids": ids,
                    "case": name,
                    "ablation": {
                        "heads": sorted(map(list, abl.heads)),
                        "neurons": sorted(map(list, abl.neurons)),
                        "mode": abl.mode,
                    },
                    "logits": flat(logits),
                    # every layer and the MLP for the clean run; the last layer otherwise
                    "patterns": {str(l): flat(cache[f"attn.{l}.pattern"][0]) for l in pattern_layers},
                    "mlp": {str(l): flat(cache[f"mlp.{l}.post"][0]) for l in pattern_layers} if name == "none" else {},
                })

    fixture = {"config": cfg.to_dict(), "tokenizer": tokenizer, "runs": runs}
    (out / "parity.json").write_text(json.dumps(fixture, ensure_ascii=False))
    print(f"wrote {out / 'small.gbx'} and {out / 'parity.json'} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
