import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Model, type Ablation, type HeadRef, type NeuronRef } from "../src/engine";
import { fixturePath, maxAbsDiff, readArrayBuffer } from "./helpers";

interface Run {
  prompt: string;
  text: string;
  ids: number[];
  case: string;
  ablation: { heads: HeadRef[]; neurons: NeuronRef[]; mode: "mean" | "zero" };
  logits: number[];
  patterns: Record<string, number[]>;
  mlp: Record<string, number[]>;
}

interface Fixture {
  config: { vocab_size: number; n_ctx: number; d_model: number; n_layers: number; n_heads: number; d_mlp: number };
  tokenizer: {
    vocab_size: number;
    cases: { text: string; ids: number[]; decoded: string }[];
    token_strs: string[];
    decode_cases: { ids: number[]; text: string }[];
  };
  runs: Run[];
}

const fx = JSON.parse(readFileSync(fixturePath("parity.json"), "utf8")) as Fixture;
const model = Model.fromBuffer(readArrayBuffer(fixturePath("small.gbx")));
const tok = model.tokenizer;
const TOL = 1e-3;

describe("gbx", () => {
  it("reads the config and meta", () => {
    const c = fx.config;
    expect(model.config).toEqual({
      vocabSize: c.vocab_size, nCtx: c.n_ctx, dModel: c.d_model, nLayers: c.n_layers,
      nHeads: c.n_heads, dMlp: c.d_mlp, dHead: c.d_model / c.n_heads,
    });
    expect(model.meta.name).toBe("parity-fixture");
  });
});

describe("tokenizer", () => {
  it("has the same vocabulary size", () => {
    expect(tok.vocabSize).toBe(fx.tokenizer.vocab_size);
  });

  for (const c of fx.tokenizer.cases) {
    it(`encodes ${JSON.stringify(c.text)}`, () => {
      expect(tok.encode(c.text)).toEqual(c.ids);
      expect(tok.decode(c.ids)).toBe(c.decoded);
    });
  }

  it("encodes every prompt the parity runs use", () => {
    for (const r of fx.runs) expect(tok.encode(r.text).slice(0, fx.config.n_ctx)).toEqual(r.ids);
  });

  it("renders single tokens like token_str", () => {
    fx.tokenizer.token_strs.forEach((s, i) => expect(tok.tokenStr(i)).toBe(s));
  });

  it("decodes invalid UTF-8 the same way", () => {
    for (const c of fx.tokenizer.decode_cases) expect(tok.decode(c.ids)).toBe(c.text);
  });
});

describe("forward pass", () => {
  const { n_layers: L, n_heads: H, vocab_size: V, d_mlp: M } = fx.config;

  for (const r of fx.runs) {
    it(`matches PyTorch logits: ${r.prompt} / ${r.case}`, () => {
      const ablation: Ablation | undefined = r.case === "none" ? undefined : r.ablation;
      const out = model.run(r.ids, { ablation, capture: true });
      const T = r.ids.length;
      expect(out.T).toBe(T);
      expect(out.logits.length).toBe(T * V);
      expect(maxAbsDiff(out.logits, r.logits)).toBeLessThan(TOL);

      expect(out.patterns).toHaveLength(L);
      for (const [l, want] of Object.entries(r.patterns)) {
        const got = out.patterns![Number(l)]!;
        expect(got.length).toBe(H * T * T);
        expect(maxAbsDiff(got, want)).toBeLessThan(TOL);
      }
      for (const [l, want] of Object.entries(r.mlp)) {
        const got = out.mlp![Number(l)]!;
        expect(got.length).toBe(T * M);
        expect(maxAbsDiff(got, want)).toBeLessThan(TOL);
      }
    });
  }

  it("gives the same logits with and without capture, and across repeated runs", () => {
    const r = fx.runs.find((x) => x.case === "mean_heads_neurons")!;
    const a = model.run(r.ids, { ablation: r.ablation, capture: true });
    model.run(fx.runs[0]!.ids);
    const b = model.run(r.ids, { ablation: r.ablation });
    expect(b.patterns).toBeUndefined();
    expect(maxAbsDiff(a.logits, b.logits)).toBe(0);
  });

  it("treats an empty ablation as no ablation", () => {
    const ids = fx.runs[0]!.ids;
    const a = model.run(ids);
    const b = model.run(ids, { ablation: { heads: [], neurons: [], mode: "zero" } });
    expect(maxAbsDiff(a.logits, b.logits)).toBe(0);
  });

  it("rejects bad input", () => {
    expect(() => model.run([])).toThrow();
    expect(() => model.run(new Array(fx.config.n_ctx + 1).fill(0))).toThrow();
    expect(() => model.run([V])).toThrow();
    expect(() => model.run([1], { ablation: { heads: [[L, 0]], neurons: [], mode: "mean" } })).toThrow();
    expect(() => model.run([1], { ablation: { heads: [], neurons: [[0, M]], mode: "mean" } })).toThrow();
  });
});
