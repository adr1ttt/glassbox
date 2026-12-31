"""Take a trained model apart and write what we find for the web page.

    python -m glassbox.analyze runs/tiny/model.pt --out web/public/results/tiny.json

Every number in the output is measured on the model; see docs/interfaces.md
(section 4) for the layout.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .analysis import heads as hs
from .analysis import induction, playtext
from .analysis.common import judge, load, train_info
from .tokenizer import Tokenizer


def token_pool(train_bin: Path, vocab_size: int, min_count: int = 200) -> torch.Tensor:
    """Tokens common enough in training that the model has a settled embedding for them."""
    counts = np.bincount(np.memmap(train_bin, dtype=np.uint16, mode="r"), minlength=vocab_size)
    return torch.from_numpy(np.flatnonzero(counts >= min_count))


def val_windows(val_bin: Path, n_ctx: int, max_windows: int | None = None) -> torch.Tensor:
    """Non-overlapping windows covering the validation split."""
    ids = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n = len(ids) // n_ctx
    if max_windows:
        n = min(n, max_windows)
    return torch.from_numpy(ids[: n * n_ctx].astype(np.int64)).view(n, n_ctx)


def run(checkpoint: Path, data_dir: Path | None = None, n_random: int = 30, seed: int = 0, log=print) -> dict:
    torch.manual_seed(seed)
    t0 = time.time()
    loaded = load(checkpoint, data_dir / "train.bin" if data_dir else None)
    model, ck = loaded.model, loaded.checkpoint
    ck_data = data_dir or Path(ck["spec"]["data"]["dir"])
    cfg = model.cfg
    tok = Tokenizer.load(ck_data / "tokenizer.json")
    pool = token_pool(ck_data / "train.bin", cfg.vocab_size)
    val = val_windows(ck_data / "val.bin", cfg.n_ctx)
    log(f"loaded step {ck.get('step')} ({'calibrated here' if loaded.calibrated_here else 'calibrated in training'}),"
        f" {len(pool)} tokens in the random pool, {len(val)} val windows")

    half = 40
    rep = hs.repeated_random_tokens(pool, 64, half, seed)
    scores = hs.head_scores(model, val[:32, :128], rep, half)
    log(f"head scores ({time.time() - t0:.0f}s)")

    ind = induction.analyze(model, tok, pool, half=half, n_random=n_random, seed=seed, text=val[:32, :128])
    log(f"induction measured ({time.time() - t0:.0f}s)")
    candidates = [ind] + playtext.analyze(model, tok, val, ind["circuit"]["heads"], n_random=n_random,
                                          seed=seed, log=log)
    verdicts = [judge(b) for b in candidates]
    for v in verdicts:
        log(f"{v['id']}: {'kept' if v['keep'] else 'dropped'} {v['reasons']}")
    behaviours = [b for b, v in zip(candidates, verdicts) if v["keep"]]
    dropped = [b for b, v in zip(candidates, verdicts) if not v["keep"]]
    log(f"done ({time.time() - t0:.0f}s)")

    return {
        "model": ck.get("spec", {}).get("name", checkpoint.parent.name),
        "config": cfg.to_dict(),
        "train": train_info(checkpoint, ck, model),
        "head_scores": {k: v.tolist() for k, v in scores.items()},
        "head_scores_setup": {"previous_token": "32 validation windows of 128 tokens",
                              "induction": f"64 sequences of {half} random tokens, repeated twice",
                              "duplicate_token": f"64 sequences of {half} random tokens, repeated twice"},
        "behaviours": behaviours,
        "candidates": verdicts,
        "dropped_behaviours": dropped,
        "analysis": {"seed": seed, "calibrated_here": loaded.calibrated_here, "ablation_mode": "mean"},
    }


def _round(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, help="data dir with train.bin, val.bin, tokenizer.json")
    ap.add_argument("--random-draws", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="torch threads, 0 for the default")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    result = run(args.checkpoint, args.data, args.random_draws, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_round(result), indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
