/// <reference lib="webworker" />
// Runs the model off the main thread. Results go back as transferred buffers.

import { Model } from "./model";
import type { Request, Response } from "./protocol";

declare const self: DedicatedWorkerGlobalScope;

let model: Model | null = null;

self.onmessage = (ev: MessageEvent<Request>) => {
  const req = ev.data;
  try {
    if (req.type === "load") {
      model = Model.fromBuffer(req.buffer);
      reply({ id: req.id, ok: true, type: "load", config: model.config });
      return;
    }
    if (!model) throw new Error("no model loaded");
    const result = model.run(req.ids, req.opts);
    const transfer: ArrayBuffer[] = [result.logits.buffer as ArrayBuffer];
    for (const a of result.patterns ?? []) transfer.push(a.buffer as ArrayBuffer);
    for (const a of result.mlp ?? []) transfer.push(a.buffer as ArrayBuffer);
    reply({ id: req.id, ok: true, type: "run", result }, transfer);
  } catch (err) {
    reply({ id: req.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};

function reply(msg: Response, transfer: Transferable[] = []): void {
  self.postMessage(msg, transfer);
}
