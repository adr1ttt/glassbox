// Forward pass of glassbox/model.py in eval mode, on plain Float32Arrays.
// Activations are row-major [T, features]; weights keep PyTorch's [out, in]
// layout so every dot product walks two contiguous rows.

import { parseGbx, type GbxFile } from "./gbx";
import { Tokenizer } from "./tokenizer";

export interface ModelConfig {
  vocabSize: number;
  nCtx: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  dMlp: number;
  dHead: number;
}

export type HeadRef = [layer: number, head: number];
export type NeuronRef = [layer: number, neuron: number];

export interface Ablation {
  heads: HeadRef[];
  neurons: NeuronRef[];
  mode: "mean" | "zero";
}

export interface RunOptions {
  ablation?: Ablation;
  capture?: boolean;
}

export interface RunResult {
  T: number;
  logits: Float32Array; // T * vocab
  patterns?: Float32Array[]; // per layer, H * T * T, row = query
  mlp?: Float32Array[]; // per layer, T * d_mlp, post-GELU, before ablation
}

interface LayerWeights {
  ln1w: Float32Array; ln1b: Float32Array;
  qkvW: Float32Array; qkvB: Float32Array;
  outW: Float32Array; outB: Float32Array;
  headMean: Float32Array;
  ln2w: Float32Array; ln2b: Float32Array;
  upW: Float32Array; upB: Float32Array;
  downW: Float32Array; downB: Float32Array;
  neuronMean: Float32Array;
}

const LN_EPS = 1e-5;
const GELU_C = Math.sqrt(2 / Math.PI);

export class Model {
  readonly config: ModelConfig;
  readonly tokenizer: Tokenizer;
  readonly meta: Record<string, unknown>;

  private readonly tokW: Float32Array;
  private readonly posW: Float32Array;
  private readonly lnfW: Float32Array;
  private readonly lnfB: Float32Array;
  private readonly layers: LayerWeights[];

  // scratch, sized for n_ctx and reused across runs
  private readonly x: Float32Array;
  private readonly h: Float32Array;
  private readonly qkv: Float32Array;
  private readonly z: Float32Array;
  private readonly proj: Float32Array;
  private readonly hid: Float32Array;
  private readonly row: Float64Array;

  static async load(url: string): Promise<Model> {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`failed to fetch ${url}: ${res.status} ${res.statusText}`);
    return Model.fromBuffer(await res.arrayBuffer());
  }

  static fromBuffer(buf: ArrayBuffer): Model {
    return new Model(parseGbx(buf));
  }

  private constructor(file: GbxFile) {
    const c = file.header.config;
    const cfg: ModelConfig = {
      vocabSize: c.vocab_size,
      nCtx: c.n_ctx,
      dModel: c.d_model,
      nLayers: c.n_layers,
      nHeads: c.n_heads,
      dMlp: c.d_mlp,
      dHead: Math.floor(c.d_model / c.n_heads),
    };
    if (cfg.dHead * cfg.nHeads !== cfg.dModel) throw new Error("gbx: d_model is not divisible by n_heads");
    this.config = cfg;
    this.meta = file.header.meta ?? {};
    this.tokenizer = new Tokenizer(file.header.tokenizer.merges);
    if (this.tokenizer.vocabSize > cfg.vocabSize) {
      throw new Error(`gbx: tokenizer has ${this.tokenizer.vocabSize} tokens but the model only ${cfg.vocabSize}`);
    }

    const get = (name: string, shape: number[]): Float32Array => {
      const t = file.tensors.get(name);
      if (!t) throw new Error(`gbx: missing tensor ${name}`);
      if (t.shape.length !== shape.length || t.shape.some((s, i) => s !== shape[i])) {
        throw new Error(`gbx: ${name} has shape [${t.shape}], expected [${shape}]`);
      }
      return t.data;
    };
    const { vocabSize: V, nCtx, dModel: D, nHeads: H, dHead: Dh, dMlp: M } = cfg;
    this.tokW = get("tok.weight", [V, D]);
    this.posW = get("pos.weight", [nCtx, D]);
    this.lnfW = get("ln_f.weight", [D]);
    this.lnfB = get("ln_f.bias", [D]);
    this.layers = [];
    for (let l = 0; l < cfg.nLayers; l++) {
      const p = `blocks.${l}.`;
      this.layers.push({
        ln1w: get(p + "ln1.weight", [D]), ln1b: get(p + "ln1.bias", [D]),
        qkvW: get(p + "attn.qkv.weight", [3 * D, D]), qkvB: get(p + "attn.qkv.bias", [3 * D]),
        outW: get(p + "attn.out.weight", [D, D]), outB: get(p + "attn.out.bias", [D]),
        headMean: get(p + "attn.head_mean", [H, Dh]),
        ln2w: get(p + "ln2.weight", [D]), ln2b: get(p + "ln2.bias", [D]),
        upW: get(p + "mlp.up.weight", [M, D]), upB: get(p + "mlp.up.bias", [M]),
        downW: get(p + "mlp.down.weight", [D, M]), downB: get(p + "mlp.down.bias", [D]),
        neuronMean: get(p + "mlp.neuron_mean", [M]),
      });
    }

    this.x = new Float32Array(nCtx * D);
    this.h = new Float32Array(nCtx * D);
    this.qkv = new Float32Array(nCtx * 3 * D);
    this.z = new Float32Array(nCtx * D);
    this.proj = new Float32Array(nCtx * D);
    this.hid = new Float32Array(nCtx * M);
    this.row = new Float64Array(nCtx);
  }

  run(ids: number[], opts: RunOptions = {}): RunResult {
    const { vocabSize: V, nCtx, dModel: D, nLayers: L, nHeads: H, dHead: Dh, dMlp: M } = this.config;
    const T = ids.length;
    if (T < 1) throw new Error("run: need at least one token");
    if (T > nCtx) throw new Error(`run: ${T} tokens is more than n_ctx (${nCtx})`);
    for (const id of ids) {
      if (!Number.isInteger(id) || id < 0 || id >= V) throw new RangeError(`run: token id ${id} out of range`);
    }
    const capture = opts.capture === true;
    const abl = this.ablationMasks(opts.ablation);
    const { x, h, qkv, z, proj, hid } = this;

    for (let t = 0; t < T; t++) {
      const tok = ids[t]! * D, pos = t * D, o = t * D;
      for (let i = 0; i < D; i++) x[o + i] = this.tokW[tok + i]! + this.posW[pos + i]!;
    }

    const patterns: Float32Array[] | undefined = capture ? [] : undefined;
    const mlp: Float32Array[] | undefined = capture ? [] : undefined;

    for (let l = 0; l < L; l++) {
      const w = this.layers[l]!;
      const ablHeads = abl.heads[l];
      const ablNeurons = abl.neurons[l];

      // attention
      layerNorm(h, x, w.ln1w, w.ln1b, T, D);
      linear(qkv, h, w.qkvW, w.qkvB, T, D, 3 * D);
      const pat = capture ? new Float32Array(H * T * T) : null;
      for (let hd = 0; hd < H; hd++) {
        const ablated = ablHeads !== undefined && ablHeads.has(hd);
        if (ablated) {
          const mean = w.headMean;
          for (let t = 0; t < T; t++) {
            const zo = t * D + hd * Dh;
            for (let j = 0; j < Dh; j++) z[zo + j] = abl.mean ? mean[hd * Dh + j]! : 0;
          }
          if (!pat) continue;
        }
        this.attendHead(hd, T, pat, ablated);
      }
      if (pat) patterns!.push(pat);
      linear(proj, z, w.outW, w.outB, T, D, D);
      addInPlace(x, proj, T * D);

      // MLP
      layerNorm(h, x, w.ln2w, w.ln2b, T, D);
      linear(hid, h, w.upW, w.upB, T, D, M);
      geluInPlace(hid, T * M);
      if (mlp) mlp.push(hid.slice(0, T * M));
      if (ablNeurons !== undefined) {
        for (const n of ablNeurons) {
          const v = abl.mean ? w.neuronMean[n]! : 0;
          for (let t = 0; t < T; t++) hid[t * M + n] = v;
        }
      }
      linear(proj, hid, w.downW, w.downB, T, M, D);
      addInPlace(x, proj, T * D);
    }

    layerNorm(h, x, this.lnfW, this.lnfB, T, D);
    const logits = new Float32Array(T * V);
    linear(logits, h, this.tokW, null, T, D, V);

    const result: RunResult = { T, logits };
    if (capture) {
      result.patterns = patterns;
      result.mlp = mlp;
    }
    return result;
  }

  /** Causal softmax attention for one head. Writes z unless `skipZ`, and the pattern if `pat`. */
  private attendHead(hd: number, T: number, pat: Float32Array | null, skipZ: boolean): void {
    const { dModel: D, dHead: Dh } = this.config;
    const { qkv, z, row } = this;
    const stride = 3 * D;
    const qOff = hd * Dh, kOff = D + hd * Dh, vOff = 2 * D + hd * Dh;
    const scale = 1 / Math.sqrt(Dh);
    for (let t = 0; t < T; t++) {
      const q = t * stride + qOff;
      let max = -Infinity;
      for (let s = 0; s <= t; s++) {
        const k = s * stride + kOff;
        let dot = 0;
        for (let j = 0; j < Dh; j++) dot += qkv[q + j]! * qkv[k + j]!;
        dot *= scale;
        row[s] = dot;
        if (dot > max) max = dot;
      }
      let sum = 0;
      for (let s = 0; s <= t; s++) {
        const e = Math.exp(row[s]! - max);
        row[s] = e;
        sum += e;
      }
      const inv = 1 / sum;
      for (let s = 0; s <= t; s++) row[s]! *= inv;
      if (pat) {
        const po = (hd * T + t) * T;
        for (let s = 0; s <= t; s++) pat[po + s] = row[s]!;
      }
      if (skipZ) continue;
      const zo = t * D + hd * Dh;
      for (let j = 0; j < Dh; j++) z[zo + j] = 0;
      for (let s = 0; s <= t; s++) {
        const p = row[s]!, v = s * stride + vOff;
        for (let j = 0; j < Dh; j++) z[zo + j]! += p * qkv[v + j]!;
      }
    }
  }

  private ablationMasks(a: Ablation | undefined) {
    const { nLayers, nHeads, dMlp } = this.config;
    const heads: (Set<number> | undefined)[] = new Array(nLayers);
    const neurons: (Set<number> | undefined)[] = new Array(nLayers);
    if (a) {
      if (a.mode !== "mean" && a.mode !== "zero") throw new Error(`ablation: unknown mode ${String(a.mode)}`);
      for (const [l, hd] of a.heads) {
        if (!inRange(l, nLayers) || !inRange(hd, nHeads)) throw new RangeError(`ablation: no head L${l} H${hd}`);
        (heads[l] ??= new Set()).add(hd);
      }
      for (const [l, n] of a.neurons) {
        if (!inRange(l, nLayers) || !inRange(n, dMlp)) throw new RangeError(`ablation: no neuron L${l} N${n}`);
        (neurons[l] ??= new Set()).add(n);
      }
    }
    return { heads, neurons, mean: a?.mode !== "zero" };
  }
}

function inRange(i: number, n: number): boolean {
  return Number.isInteger(i) && i >= 0 && i < n;
}

/**
 * y[t, o] = b[o] + sum_i W[o, i] * x[t, i]. Works on blocks of four tokens and
 * two output rows, so each weight and activation load feeds several products.
 */
function linear(
  y: Float32Array, x: Float32Array, W: Float32Array, b: Float32Array | null,
  T: number, nIn: number, nOut: number,
): void {
  let t = 0;
  for (; t + 4 <= T; t += 4) {
    const x0 = t * nIn, x1 = x0 + nIn, x2 = x1 + nIn, x3 = x2 + nIn;
    const y0 = t * nOut, y1 = y0 + nOut, y2 = y1 + nOut, y3 = y2 + nOut;
    let o = 0;
    for (; o + 2 <= nOut; o += 2) {
      const wa = o * nIn, wb = wa + nIn;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
      for (let i = 0; i < nIn; i++) {
        const u = W[wa + i]!, v = W[wb + i]!;
        const p0 = x[x0 + i]!, p1 = x[x1 + i]!, p2 = x[x2 + i]!, p3 = x[x3 + i]!;
        a0 += u * p0; a1 += u * p1; a2 += u * p2; a3 += u * p3;
        b0 += v * p0; b1 += v * p1; b2 += v * p2; b3 += v * p3;
      }
      const ba = b ? b[o]! : 0, bb = b ? b[o + 1]! : 0;
      y[y0 + o] = a0 + ba; y[y1 + o] = a1 + ba; y[y2 + o] = a2 + ba; y[y3 + o] = a3 + ba;
      y[y0 + o + 1] = b0 + bb; y[y1 + o + 1] = b1 + bb; y[y2 + o + 1] = b2 + bb; y[y3 + o + 1] = b3 + bb;
    }
    for (; o < nOut; o++) {
      const wo = o * nIn;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let i = 0; i < nIn; i++) {
        const w = W[wo + i]!;
        s0 += w * x[x0 + i]!; s1 += w * x[x1 + i]!; s2 += w * x[x2 + i]!; s3 += w * x[x3 + i]!;
      }
      const bo = b ? b[o]! : 0;
      y[y0 + o] = s0 + bo; y[y1 + o] = s1 + bo; y[y2 + o] = s2 + bo; y[y3 + o] = s3 + bo;
    }
  }
  for (; t < T; t++) {
    const xt = t * nIn, yt = t * nOut;
    for (let o = 0; o < nOut; o++) {
      const wo = o * nIn;
      let s = 0;
      for (let i = 0; i < nIn; i++) s += W[wo + i]! * x[xt + i]!;
      y[yt + o] = s + (b ? b[o]! : 0);
    }
  }
}

function layerNorm(y: Float32Array, x: Float32Array, w: Float32Array, b: Float32Array, T: number, D: number): void {
  for (let t = 0; t < T; t++) {
    const o = t * D;
    let mean = 0;
    for (let i = 0; i < D; i++) mean += x[o + i]!;
    mean /= D;
    let v = 0;
    for (let i = 0; i < D; i++) {
      const d = x[o + i]! - mean;
      v += d * d;
    }
    const inv = 1 / Math.sqrt(v / D + LN_EPS);
    for (let i = 0; i < D; i++) y[o + i] = (x[o + i]! - mean) * inv * w[i]! + b[i]!;
  }
}

function geluInPlace(a: Float32Array, n: number): void {
  for (let i = 0; i < n; i++) {
    const v = a[i]!;
    a[i] = 0.5 * v * (1 + Math.tanh(GELU_C * (v + 0.044715 * v * v * v)));
  }
}

function addInPlace(x: Float32Array, y: Float32Array, n: number): void {
  for (let i = 0; i < n; i++) x[i]! += y[i]!;
}

export function softmaxRow(logits: Float32Array, t: number, vocab: number): Float32Array {
  const o = t * vocab;
  let max = -Infinity;
  for (let i = 0; i < vocab; i++) if (logits[o + i]! > max) max = logits[o + i]!;
  const out = new Float32Array(vocab);
  let sum = 0;
  for (let i = 0; i < vocab; i++) {
    const e = Math.exp(logits[o + i]! - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < vocab; i++) out[i]! /= sum;
  return out;
}

export function topK(probs: Float32Array, k: number): { id: number; p: number }[] {
  const best: { id: number; p: number }[] = [];
  if (k <= 0) return best;
  for (let id = 0; id < probs.length; id++) {
    const p = probs[id]!;
    if (best.length === k && p <= best[k - 1]!.p) continue;
    let i = best.length < k ? best.length : k - 1;
    while (i > 0 && best[i - 1]!.p < p) i--;
    best.splice(i, 0, { id, p });
    if (best.length > k) best.pop();
  }
  return best;
}

/** Cross-entropy of each next token, in nats. Entry t is the loss of predicting ids[t + 1]. */
export function tokenLosses(r: RunResult, ids: number[], vocab: number): Float32Array {
  const n = Math.max(0, r.T - 1);
  const out = new Float32Array(n);
  for (let t = 0; t < n; t++) {
    const o = t * vocab;
    let max = -Infinity;
    for (let i = 0; i < vocab; i++) if (r.logits[o + i]! > max) max = r.logits[o + i]!;
    let sum = 0;
    for (let i = 0; i < vocab; i++) sum += Math.exp(r.logits[o + i]! - max);
    out[t] = max + Math.log(sum) - r.logits[o + ids[t + 1]!]!;
  }
  return out;
}
