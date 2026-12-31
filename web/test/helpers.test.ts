import { describe, expect, it } from "vitest";
import { softmaxRow, tokenLosses, topK, type RunResult } from "../src/engine";

describe("helpers", () => {
  const vocab = 4;
  const logits = Float32Array.from([0, 1, 2, 3, 5, 0, 0, 0]);

  it("softmaxRow normalises one row", () => {
    const p = softmaxRow(logits, 1, vocab);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(p[0]).toBeCloseTo(Math.exp(5) / (Math.exp(5) + 3), 6);
  });

  it("topK returns the k largest in order", () => {
    const p = Float32Array.from([0.1, 0.4, 0.05, 0.3, 0.15]);
    expect(topK(p, 3).map((e) => e.id)).toEqual([1, 3, 4]);
    expect(topK(p, 10)).toHaveLength(5);
    expect(topK(p, 0)).toEqual([]);
  });

  it("tokenLosses is the cross-entropy of the next token", () => {
    const r: RunResult = { T: 2, logits };
    const loss = tokenLosses(r, [0, 2], vocab);
    expect(loss).toHaveLength(1);
    const lse = Math.log(1 + Math.E + Math.E ** 2 + Math.E ** 3);
    expect(loss[0]).toBeCloseTo(lse - 2, 5);
  });
});
