# Interfaces between the parts

Four parts talk to each other through three contracts. Change a contract here
first, then in the code on both sides.

```
 PyTorch model ──export.py──▶ .gbx file ──▶ browser engine (TS) ──▶ UI
       │                                                           ▲
       └──analyze.py──▶ results JSON ──────────────────────────────┘
```

## 1. The model (`glassbox/model.py`)

Pre-LayerNorm GPT, learned position embeddings, GELU (tanh approximation),
tied input/output embeddings, LayerNorm eps 1e-5. Attention is computed per
head; `z` is a head's output before the shared output projection, shape
`[B, H, T, d_head]`.

`forward(idx, ablation=None, cache=None)`

- `Ablation(heads={(layer, head)}, neurons={(layer, neuron)}, mode="mean"|"zero")`.
  Head ablation replaces that head's `z` with `head_mean[head]` (or 0).
  Neuron ablation replaces the post-GELU MLP activation with `neuron_mean`
  (or 0). Means are filled in by `train.calibrate()` at the end of training.
- `cache` dict keys: `embed`, `attn.{l}.pattern` `[B,H,T,T]`, `attn.{l}.z`,
  `mlp.{l}.post` `[B,T,d_mlp]`, `resid.{l}` (after block l).

## 2. The .gbx file (`glassbox/export.py`)

See the docstring in export.py for the byte layout. Tensors are float16,
PyTorch state_dict names, PyTorch `[out, in]` layout:

| name | shape |
|---|---|
| `tok.weight` | `[vocab, d_model]` (also the unembedding) |
| `pos.weight` | `[n_ctx, d_model]` |
| `blocks.{l}.ln1.weight` / `.bias` | `[d_model]` |
| `blocks.{l}.attn.qkv.weight` / `.bias` | `[3*d_model, d_model]` / `[3*d_model]`, rows are q, then k, then v; head h owns rows `h*d_head..(h+1)*d_head` within each |
| `blocks.{l}.attn.out.weight` / `.bias` | `[d_model, d_model]` |
| `blocks.{l}.attn.head_mean` | `[n_heads, d_head]` |
| `blocks.{l}.ln2.weight` / `.bias` | `[d_model]` |
| `blocks.{l}.mlp.up.weight` / `.bias` | `[d_mlp, d_model]` |
| `blocks.{l}.mlp.down.weight` / `.bias` | `[d_model, d_mlp]` |
| `blocks.{l}.mlp.neuron_mean` | `[d_mlp]` |
| `ln_f.weight` / `.bias` | `[d_model]` |

The tokenizer is embedded in the header (`tokenizer.merges`, a list of
`[a, b]` pairs; merge i creates token `256 + i`). Pre-tokenizer regex is in
`glassbox/tokenizer.py` (`SPLIT`).

## 3. Browser engine API (`web/src/engine/index.ts`)

```ts
export interface ModelConfig {
  vocabSize: number; nCtx: number; dModel: number;
  nLayers: number; nHeads: number; dMlp: number; dHead: number;
}
export type HeadRef = [layer: number, head: number];
export type NeuronRef = [layer: number, neuron: number];
export interface Ablation { heads: HeadRef[]; neurons: NeuronRef[]; mode: "mean" | "zero"; }

export interface RunOptions {
  ablation?: Ablation;
  capture?: boolean;      // fill `patterns` and `mlp`
}
export interface RunResult {
  T: number;
  logits: Float32Array;                 // T * vocab, row-major
  patterns?: Float32Array[];            // per layer, H * T * T (row = query)
  mlp?: Float32Array[];                 // per layer, T * d_mlp (post-GELU)
}

export class Tokenizer {
  readonly vocabSize: number;
  encode(text: string): number[];
  decode(ids: number[]): string;
  tokenStr(id: number): string;
}

export class Model {
  static load(url: string): Promise<Model>;
  static fromBuffer(buf: ArrayBuffer): Model;
  readonly config: ModelConfig;
  readonly tokenizer: Tokenizer;
  readonly meta: Record<string, unknown>;
  run(ids: number[], opts?: RunOptions): RunResult;   // ids.length <= nCtx
}

// helpers
export function softmaxRow(logits: Float32Array, t: number, vocab: number): Float32Array;
export function topK(probs: Float32Array, k: number): { id: number; p: number }[];
export function tokenLosses(r: RunResult, ids: number[], vocab: number): Float32Array; // length T-1, nats
```

`web/src/engine/worker.ts` exposes the same `run` over postMessage so the UI
never blocks; `web/src/engine/client.ts` is the promise wrapper the UI uses:
`EngineClient.load(url)`, `client.run(ids, opts)`, `client.config`,
`client.tokenizer` (tokenizer runs on the main thread, it's cheap).

## 4. Results JSON (`web/public/results/<model>.json`)

Written by `python -m glassbox.analyze`. Every number in it is measured; the UI
must not invent any.

```jsonc
{
  "model": "tiny",
  "config": { ...Config... },
  "train": { "steps": 4000, "val_loss": 1.23, "params": 2030000 },
  "head_scores": {                       // n_layers x n_heads grids
    "previous_token": [[...]],
    "induction": [[...]],
    "duplicate_token": [[...]]
  },
  "behaviours": [
    {
      "id": "induction",
      "title": "Copying what came before",
      "summary": "one-paragraph plain-English explanation",
      "metric": { "name": "loss on repeated half", "unit": "nats", "clean": 0.4, "random": 6.9 },
      "examples": ["prompt text the UI can load", "..."],
      "ablations": [                     // one row per single head, plus groups
        { "label": "L1 H3", "heads": [[1,3]], "neurons": [], "metric": 2.1 }
      ],
      "circuit": { "heads": [[0,2],[1,3]], "neurons": [], "metric": 5.9,
                   "random_baseline": { "metric_mean": 0.5, "metric_std": 0.1, "n": 20 } }
    }
  ]
}
```
