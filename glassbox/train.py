"""Train a model from a JSON config.

    python -m glassbox.train configs/tiny.json

Works on CPU, CUDA and Apple silicon. Checkpoints and a JSON-lines log go to
runs/<name>/. Re-running with the same config resumes from the last checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from .data import Batches, prepare
from .model import GPT, Config


def pick_device(want: str) -> str:
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step: int, t: dict) -> float:
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / t["warmup"]
    frac = (step - t["warmup"]) / max(1, t["steps"] - t["warmup"])
    return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * min(frac, 1.0)))


@torch.no_grad()
def evaluate(model, batches: Batches, iters: int, device, autocast) -> float:
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = batches.sample(device)
        with autocast:
            total += model.loss(x, y).item()
    model.train()
    return total / iters


@torch.no_grad()
def calibrate(model: GPT, batches: Batches, iters: int, device) -> None:
    """Store each head's and neuron's mean output, used for mean ablation."""
    model.eval()
    cfg = model.cfg
    head_sum = torch.zeros(cfg.n_layers, cfg.n_heads, cfg.d_head, device=device)
    neuron_sum = torch.zeros(cfg.n_layers, cfg.d_mlp, device=device)
    count = 0
    for _ in range(iters):
        x, _ = batches.sample(device)
        cache: dict = {}
        model(x, cache=cache)
        for l in range(cfg.n_layers):
            head_sum[l] += cache[f"attn.{l}.z"].float().sum(dim=(0, 2))
            neuron_sum[l] += cache[f"mlp.{l}.post"].float().sum(dim=(0, 1))
        count += x.numel()
    for l, block in enumerate(model.blocks):
        block.attn.head_mean.copy_(head_sum[l] / count)
        block.mlp.neuron_mean.copy_(neuron_sum[l] / count)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, help="override the step count")
    ap.add_argument("--compile", action="store_true", help="torch.compile the training step (Linux/WSL)")
    args = ap.parse_args(argv)

    spec = json.loads(Path(args.config).read_text())
    t = spec["train"]
    if args.steps:
        t["steps"] = args.steps
    run = Path("runs") / spec["name"]
    run.mkdir(parents=True, exist_ok=True)
    data_dir = Path(spec["data"]["dir"])
    if not (data_dir / "train.bin").exists():
        prepare(spec["data"]["text"], data_dir, spec["model"]["vocab_size"])

    torch.manual_seed(t.get("seed", 0))
    device = pick_device(args.device)
    dtype = {"cuda": torch.bfloat16, "cpu": torch.bfloat16}.get(device)
    autocast = torch.autocast(device_type=device, dtype=dtype) if dtype and t.get("bf16", True) else nullcontext()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = Config(**spec["model"])
    model = GPT(cfg).to(device)
    if device != "cpu":
        for block in model.blocks:
            block.attn.fused = True
    loss_fn = torch.compile(model.loss) if args.compile else model.loss
    accum = t.get("grad_accum", 1)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=(0.9, 0.95), weight_decay=t["weight_decay"])
    train = Batches(data_dir / "train.bin", cfg.n_ctx, t["batch_size"], seed=t.get("seed", 0),
                    repeat_frac=t.get("repeat_frac", 0.0))
    val = Batches(data_dir / "val.bin", cfg.n_ctx, t["batch_size"], seed=1)

    step = 0
    ck_path = run / "ckpt.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resuming from step {step}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{spec['name']}: {n_params / 1e6:.2f}M params on {device}, {len(train):,} train tokens, "
          f"{t['batch_size'] * accum * cfg.n_ctx:,} tokens/step")
    (run / "config.json").write_text(json.dumps(spec, indent=2))

    def save(final=False):
        torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "spec": spec}, ck_path)
        if final:
            torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "step": step, "spec": spec},
                       run / "model.pt")

    log = (run / "log.jsonl").open("a")
    model.train()
    t0 = time.time()
    while step < t["steps"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, t)
        # Early on every row carries a copy task, so the model forms its
        # copying heads before it settles into memorising the corpus.
        train.repeat_frac = 1.0 if step < t.get("copy_warmup", 0) else t.get("repeat_frac", 0.0)
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = train.sample(device)
            with autocast:
                loss = loss_fn(x, y)
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % t["log_every"] == 0:
            dt = (time.time() - t0) / t["log_every"]
            t0 = time.time()
            rec = {"step": step, "loss": round(loss.item(), 4), "lr": lr_at(step, t), "sec_per_step": round(dt, 3)}
            if step % t["eval_every"] == 0 or step == t["steps"]:
                rec["val_loss"] = round(evaluate(model, val, t["eval_iters"], device, autocast), 4)
                save()
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

    calibrate(model, train, t.get("calib_iters", 20), device)
    save(final=True)
    print(f"done: {run / 'model.pt'}")


if __name__ == "__main__":
    main()
