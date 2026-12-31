# Glassbox

A small language model you can take apart in the browser.

Glassbox trains a 2M-parameter GPT on Shakespeare, finds the parts of it
responsible for specific behaviours, and ships the model to a web page where
you can switch any attention head or MLP neuron off and watch the predictions
change, token by token. The model runs client-side in a hand-written
TypeScript forward pass; nothing is sent to a server.

Every claim the page makes about a model part comes from
`python -m glassbox.analyze`, and the analysis drops any behaviour that
doesn't survive its checks.

## What's in it

| | |
|---|---|
| `glassbox/model.py` | GPT with ablation and activation capture as plain `forward()` arguments, no hooks |
| `glassbox/tokenizer.py` | byte-level BPE, trained from scratch |
| `glassbox/train.py` | trainer for CPU, CUDA and MPS (resume, grad accumulation, optional `torch.compile`) |
| `glassbox/analysis/` | head scores, single-component ablation scans, circuit search, random baselines |
| `glassbox/export.py` | packs a checkpoint into one `.gbx` file (JSON header + fp16 tensors) |
| `web/src/engine/` | tokenizer and forward pass in TypeScript, run in a Web Worker |
| `web/src/ui/` | the page: playground, switchboard, attention view, findings |

The browser engine matches PyTorch to 1e-5 on the logits (fixtures from
`scripts/make_fixtures.py`) and runs 256 tokens through the tiny model in
about 350 ms in Node.

## Findings on the tiny model

4 layers, 6 heads, d_model 192, 1024-token BPE vocabulary, 256-token context,
4,000 steps on CPU, validation loss 3.68 nats. Mean ablation; the random
baseline switches off the same number of random heads and neurons, 30 draws.

| behaviour | metric (nats) | intact | circuit off | random parts off | all heads off |
|---|---|---|---|---|---|
| Knowing where a speaker's name ends | loss on the `:` after a name (450 cases) | 1.36 | 3.71 | 1.97 ± 0.21 | 5.04 |
| Ending a line of verse | loss on the newline ending a line (1,208 cases) | 0.84 | 2.00 | 0.92 ± 0.05 | 2.18 |

- **Names.** Names are split across tokens (HORTENSIO is H-OR-T-EN-S-IO).
  Five layer-0 heads plus L3 H0 and 12 neurons carry it. From the last token
  of a name, the layer-0 heads put 36-58% of their attention on the name's
  earlier pieces and under 5% on the newline before it.
- **Line ends.** Mostly MLP neurons (L2 N235 is the strongest single one),
  helped by L0 H2 and L0 H0.
- **Not found: copying (induction heads).** The model doesn't copy from its
  context at all, so the analysis drops it. Eight retraining attempts are
  written up in [docs/copying.md](docs/copying.md).

Two more candidates, "remembering who is on stage" and copying, were tested
and dropped. Their numbers are kept in `results/tiny.json` under
`dropped_behaviours`.

## Running it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
curl -o data/shakespeare.txt --create-dirs \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

python -m glassbox.train configs/tiny.json            # ~40 min on 4 CPU cores
python -m glassbox.export runs/tiny/model.pt web/public/models/tiny.gbx
python -m glassbox.analyze runs/tiny/model.pt --out web/public/results/tiny.json

cd web && npm ci && npm run dev
```

Tests: `pytest` and `cd web && npx vitest run`.

A bigger model (16M parameters, 8 layers, TinyStories) is set up for an
RTX 4060; see [docs/training-on-your-gpu.md](docs/training-on-your-gpu.md).
Open it on the page with `?model=stories`.

## How it fits together

[docs/interfaces.md](docs/interfaces.md) describes the three contracts: the
model's `forward()`, the `.gbx` file layout, and the results JSON the page
reads.

## License

MIT
