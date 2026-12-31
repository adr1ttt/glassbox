# Training the TinyStories model on your GPU

`configs/tiny.json` trains on Shakespeare in a few minutes on a CPU. The model
on the web page is bigger and is trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), which
needs a GPU. These steps are for Windows with an RTX 4060 (8 GB) and 16 GB of
RAM; any NVIDIA card with 8 GB or more works the same way.

## What you need

- A recent NVIDIA driver (check with `nvidia-smi` in PowerShell). The CUDA
  toolkit is not needed; the PyTorch wheel brings its own runtime.
- Python 3.10 to 3.13 from python.org, with "Add to PATH" ticked.
- About 5 GB of free disk: 2.2 GB of text, 1 GB of token ids, the rest for
  PyTorch.

Docker is not needed.

## Option A: native Windows (simplest)

From the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_4060.ps1
```

The script

1. creates `.venv` and installs the CUDA build of PyTorch from
   `download.pytorch.org/whl/cu128`,
2. checks that PyTorch can see the GPU,
3. downloads TinyStories to `data/tinystories.txt` (resumes if interrupted),
4. trains a byte-level BPE tokenizer and encodes the text using several CPU
   cores (a few minutes, done once),
5. trains `configs/rtx4060.json`, checkpointing to `runs/stories/` every 1000
   steps,
6. exports `web/public/models/stories.gbx` and writes the analysis to
   `web/public/results/stories.json`.

Options: `-MaxMB 500` downloads only the first 500 MB (enough for a good
model), `-Steps 2000` makes a quick trial run, `-SkipInstall` skips step 1.

If it stops for any reason, run the same command again. It picks up from the
last checkpoint.

## Option B: WSL2

Training under WSL2 is slightly faster because `torch.compile` works there.
The Windows NVIDIA driver is all WSL2 needs; do not install a Linux driver.
Clone the repository inside the Linux file system (for example `~/glassbox`,
not `/mnt/c/...`), which is much faster for the data files.

```bash
sudo apt install python3-venv build-essential
scripts/train_gpu.sh                 # or: COMPILE=1 scripts/train_gpu.sh
```

`MAX_MB`, `STEPS` and `SKIP_INSTALL=1` work like the PowerShell options.

## What to expect

The log prints one JSON line every 100 steps. `sec_per_step` around 0.2 to
0.4 means the run will take one to two hours. `val_loss` falls fast for the
first few thousand steps and slowly after that. If it rises again, stop and
report it with `runs/stories/log.jsonl`.

If you see `CUDA out of memory`, close other GPU programs or halve
`batch_size` in the config and double `grad_accum` (the tokens per step stay
the same). If there is memory to spare, `batch_size 64` with `grad_accum 1` is
a little faster.

## Why this size

| | |
|---|---|
| vocab | 4096 BPE tokens; TinyStories has a small vocabulary, and a small table keeps the export light |
| context | 512 tokens, longer than most stories, so induction can work across them |
| width / depth | d_model 384, 8 layers, 8 heads of 48, d_mlp 1536 |
| parameters | 16.0M (14.2M outside the embeddings) |
| batch | 32 x 2 accumulation x 512 = 32,768 tokens per step |
| training | 20,000 steps = 655M tokens, about 1.3 passes over TinyStories |
| compute | ~1.0e8 FLOP per token (6N for the weights plus causal attention), 6.8e16 in total |

An RTX 4060 does roughly 10 to 20 TFLOPS of useful bf16 work on a model this
small, so 6.8e16 FLOP is one to two hours. Memory at 16k tokens per micro-batch
is about 3 GB of activations plus 0.3 GB of weights and optimizer state, well
inside 8 GB. Attention uses PyTorch's fused kernel during training, so the
512 x 512 attention matrices are never stored. At 16M parameters the exported
file is 32 MB, small enough for the browser, and 8 x 8 heads is still a grid
you can look at one cell at a time.
