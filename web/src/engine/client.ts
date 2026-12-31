// Promise wrapper around the engine worker. The tokenizer lives on the main
// thread (it is cheap); the forward pass runs in the worker.

import { readHeader } from "./gbx";
import type { ModelConfig, RunOptions, RunResult } from "./model";
import type { Request, Response } from "./protocol";
import { Tokenizer } from "./tokenizer";

type Pending = { resolve: (r: Response) => void; reject: (e: Error) => void };

export class EngineClient {
  readonly tokenizer: Tokenizer;
  readonly meta: Record<string, unknown>;
  private readonly worker: Worker;
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;
  private cfg: ModelConfig | null = null;

  /** Fetch a .gbx file and start a worker for it. Pass `worker` to supply your own. */
  static async load(url: string, worker?: Worker): Promise<EngineClient> {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`failed to fetch ${url}: ${res.status} ${res.statusText}`);
    return EngineClient.fromBuffer(await res.arrayBuffer(), worker);
  }

  static async fromBuffer(buffer: ArrayBuffer, worker?: Worker): Promise<EngineClient> {
    const { header } = readHeader(buffer);
    const tokenizer = new Tokenizer(header.tokenizer.merges);
    const w = worker ?? new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    const client = new EngineClient(w, tokenizer, header.meta ?? {});
    try {
      const res = await client.request({ id: 0, type: "load", buffer }, [buffer]);
      if (res.ok && res.type === "load") client.cfg = res.config;
    } catch (err) {
      client.terminate();
      throw err;
    }
    return client;
  }

  private constructor(worker: Worker, tokenizer: Tokenizer, meta: Record<string, unknown>) {
    this.worker = worker;
    this.tokenizer = tokenizer;
    this.meta = meta;
    worker.onmessage = (ev: MessageEvent<Response>) => {
      const p = this.pending.get(ev.data.id);
      if (!p) return;
      this.pending.delete(ev.data.id);
      if (ev.data.ok) p.resolve(ev.data);
      else p.reject(new Error(ev.data.error));
    };
    worker.onerror = (ev: ErrorEvent) => {
      const err = new Error(`engine worker failed: ${ev.message}`);
      for (const p of this.pending.values()) p.reject(err);
      this.pending.clear();
    };
  }

  get config(): ModelConfig {
    if (!this.cfg) throw new Error("engine: model not loaded yet");
    return this.cfg;
  }

  async run(ids: number[], opts?: RunOptions): Promise<RunResult> {
    const res = await this.request({ id: 0, type: "run", ids, opts });
    if (res.ok && res.type === "run") return res.result;
    throw new Error("engine: unexpected reply");
  }

  terminate(): void {
    this.worker.terminate();
    const err = new Error("engine terminated");
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }

  private request(req: Request, transfer: Transferable[] = []): Promise<Response> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...req, id }, transfer);
    });
  }
}
