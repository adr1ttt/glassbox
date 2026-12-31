import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { Model } from "../src/engine";
import { readArrayBuffer } from "./helpers";

const path = fileURLToPath(new URL("../public/models/tiny.gbx", import.meta.url));

describe.skipIf(!existsSync(path))("tiny.gbx benchmark", () => {
  it("runs a full context quickly", () => {
    const model = Model.fromBuffer(readArrayBuffer(path));
    const { nCtx, vocabSize } = model.config;
    const ids = model.tokenizer.encode("ROMEO: But soft, what light through yonder window breaks? ".repeat(40)).slice(0, nCtx);
    expect(ids.length).toBe(nCtx);
    model.run(ids); // warm up the JIT
    const n = 5;
    const t0 = performance.now();
    for (let i = 0; i < n; i++) model.run(ids, { capture: true });
    const ms = (performance.now() - t0) / n;
    console.log(`tiny.gbx: ${nCtx} tokens, ${vocabSize} vocab, ${ms.toFixed(1)} ms per run (with capture)`);
    expect(ms).toBeLessThan(1000);
  });
});
