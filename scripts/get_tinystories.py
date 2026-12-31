"""Download TinyStories (GPT-4 generated, V2) to data/tinystories.txt.

    python scripts/get_tinystories.py              # full train split, about 2.2 GB
    python scripts/get_tinystories.py --max-mb 300 # first 300 MB, cut at a story boundary

Standard library only. An interrupted full download resumes where it stopped.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "valid": "TinyStoriesV2-GPT4-valid.txt"}
STORY_END = b"<|endoftext|>"
BLOCK = 1 << 20


def human(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


class Progress:
    def __init__(self, total: int | None, done: int = 0):
        self.total, self.done, self.start, self.last = total, done, time.time(), 0.0
        self.first = done

    def update(self, n: int, force: bool = False) -> None:
        self.done += n
        now = time.time()
        if not force and now - self.last < 0.2:
            return
        self.last = now
        rate = (self.done - self.first) / max(now - self.start, 1e-6)
        if self.total:
            frac = min(self.done / self.total, 1.0)
            bar = "#" * int(30 * frac)
            eta = (self.total - self.done) / rate if rate > 0 else 0
            line = (f"[{bar:<30}] {frac:6.1%}  {human(self.done)} / {human(self.total)}  "
                    f"{human(rate)}/s  eta {eta:4.0f}s")
        else:
            line = f"{human(self.done)}  {human(rate)}/s"
        sys.stderr.write("\r" + line)
        sys.stderr.flush()

    def close(self) -> None:
        self.update(0, force=True)
        sys.stderr.write("\n")


def download(url: str, dest: Path, max_bytes: int | None = None) -> Path:
    """Fetch url into dest. With max_bytes, stop early and keep only whole stories."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() and max_bytes is None else 0

    req = urllib.request.Request(url, headers={"User-Agent": "glassbox-data/0.1"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        resumed = have > 0 and status == 206
        if have and not resumed:
            have = 0
        length = resp.headers.get("Content-Length")
        total = int(length) + have if length else None
        if max_bytes is not None and (total is None or total > max_bytes):
            total = max_bytes
        if resumed:
            print(f"resuming at {human(have)}", file=sys.stderr)

        bar = Progress(total, have)
        with open(part, "ab" if resumed else "wb") as f:
            written = have
            while max_bytes is None or written < max_bytes:
                want = BLOCK if max_bytes is None else min(BLOCK, max_bytes - written)
                chunk = resp.read(want)
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
                bar.update(len(chunk))
        bar.close()

    if max_bytes is not None:
        trim_to_last_story(part)
    os.replace(part, dest)
    return dest


def trim_to_last_story(path: Path) -> None:
    """Drop the partial story a byte cap leaves at the end of the file."""
    size = path.stat().st_size
    with open(path, "rb+") as f:
        tail = min(size, 64 * 1024)
        f.seek(size - tail)
        window = f.read()
        i = window.rfind(STORY_END)
        if i >= 0:
            cut = size - tail + i + len(STORY_END)
            if window[i + len(STORY_END) : i + len(STORY_END) + 1] == b"\n":
                cut += 1
            f.truncate(cut)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=sorted(FILES), default="train")
    ap.add_argument("--max-mb", type=float, help="stop after this many megabytes")
    ap.add_argument("--out", default="data/tinystories.txt")
    ap.add_argument("--url", help="download from here instead of Hugging Face")
    ap.add_argument("--force", action="store_true", help="download even if the output exists")
    args = ap.parse_args(argv)

    dest = Path(args.out)
    if dest.exists() and not args.force:
        print(f"{dest} already exists ({human(dest.stat().st_size)}); use --force to fetch it again")
        return
    url = args.url or BASE + FILES[args.split]
    max_bytes = int(args.max_mb * 1024 * 1024) if args.max_mb else None
    print(f"downloading {url}", file=sys.stderr)
    download(url, dest, max_bytes)
    print(f"wrote {dest} ({human(dest.stat().st_size)})")


if __name__ == "__main__":
    main()
