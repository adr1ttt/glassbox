// Messages between EngineClient (main thread) and the engine worker.

import type { ModelConfig, RunOptions, RunResult } from "./model";

export type Request =
  | { id: number; type: "load"; buffer: ArrayBuffer }
  | { id: number; type: "run"; ids: number[]; opts?: RunOptions };

export type Response =
  | { id: number; ok: true; type: "load"; config: ModelConfig }
  | { id: number; ok: true; type: "run"; result: RunResult }
  | { id: number; ok: false; error: string };
