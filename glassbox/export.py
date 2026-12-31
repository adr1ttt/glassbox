"""Pack a checkpoint into a single .gbx file the browser can load.

Layout (all little-endian):

    0   4 bytes   magic "GBX1"
    4   u32       header length N
    8   N bytes   UTF-8 JSON header
    ..  padding   zero bytes up to the next multiple of 8
    ..  data      tensors back to back, float16

The header holds the model config, the tokenizer merges and a tensor index:
{"name": ..., "shape": [...], "offset": <bytes from start of data>, "size": <elements>}.
Tensor names are the PyTorch state_dict names, and matrices keep PyTorch's
[out_features, in_features] layout.

    python -m glassbox.export runs/tiny/model.pt web/public/models/tiny.gbx
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from .model import GPT, load_checkpoint
from .tokenizer import Tokenizer

MAGIC = b"GBX1"


def export(model: GPT, tok: Tokenizer, path: str | Path, meta: dict | None = None) -> int:
    state = {k: v for k, v in model.state_dict().items() if not k.endswith(".mask")}
    index, blobs, offset = [], [], 0
    for name, t in state.items():
        arr = t.detach().float().cpu().numpy().astype("<f2")
        index.append({"name": name, "shape": list(arr.shape), "offset": offset, "size": int(arr.size)})
        blobs.append(arr.tobytes())
        offset += arr.nbytes
    header = json.dumps({
        "format": 1, "dtype": "f16", "config": model.cfg.to_dict(),
        "tokenizer": {"type": "byte-bpe", "merges": tok.merges},
        "meta": meta or {}, "tensors": index,
    }).encode()
    pad = (-(8 + len(header))) % 8
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(header)) + header + b"\0" * pad)
        for b in blobs:
            f.write(b)
    return Path(path).stat().st_size


def round_to_f16(model: GPT) -> GPT:
    """Round weights the way export() stores them, so Python can produce
    reference outputs that match what the browser computes."""
    with torch.no_grad():
        for t in list(model.parameters()) + list(model.buffers()):
            if t.dtype.is_floating_point:
                t.copy_(t.half().float())
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--tokenizer", help="defaults to the one in the run's data dir")
    args = ap.parse_args(argv)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_checkpoint(args.checkpoint)
    tok_path = args.tokenizer or Path(ck["spec"]["data"]["dir"]) / "tokenizer.json"
    tok = Tokenizer.load(tok_path)
    meta = {"name": ck["spec"]["name"], "step": ck["step"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    size = export(model, tok, args.out, meta)
    print(f"wrote {args.out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
