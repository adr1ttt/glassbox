import type { EngineClient } from "../engine/client";
import { tokenLosses, type ModelConfig, type RunResult, type Tokenizer } from "../engine/index";
import {
  ablationKey,
  hasAblation,
  toEngineAblation,
  type Analysis,
  type AppState,
  type Pass,
  type Store,
} from "./state";

type Status = { running: boolean; error: string | null };

/**
 * Keeps an Analysis in sync with the store: re-runs the model in the worker
 * whenever the prompt or the ablation changes, and drops stale results.
 */
export class Session {
  analysis: Analysis | null = null;
  status: Status = { running: false, error: null };
  readonly config: ModelConfig;
  readonly tokenizer: Tokenizer;

  private seq = 0;
  private timer = 0;
  private intactCache: { key: string; pass: Pass } | null = null;
  private listeners = new Set<() => void>();

  constructor(private client: EngineClient, private store: Store) {
    this.config = client.config;
    this.tokenizer = client.tokenizer;
    store.on((s, prev) => {
      if (s.text !== prev.text) this.schedule(180);
      else if (ablationKey(s.ablation) !== ablationKey(prev.ablation)) this.schedule(0);
    });
    this.schedule(0);
  }

  onUpdate(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  encode(text: string): { ids: number[]; truncated: boolean } {
    const ids = this.tokenizer.encode(text);
    const max = this.config.nCtx;
    return ids.length > max ? { ids: ids.slice(0, max), truncated: true } : { ids, truncated: false };
  }

  /** Mean loss on the current prompt with a given set of heads removed, for sweeps. */
  async meanLossWithHeads(ids: number[], heads: [number, number][], mode: "mean" | "zero"): Promise<number> {
    const run = await this.client.run(ids, { ablation: { heads, neurons: [], mode } });
    return this.pass(run, ids).meanLoss;
  }

  private schedule(delay: number) {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.refresh(this.store.state), delay);
  }

  private emit() {
    for (const fn of this.listeners) fn();
  }

  private pass(run: RunResult, ids: number[]): Pass {
    const losses = tokenLosses(run, ids, this.config.vocabSize);
    let sum = 0;
    for (const x of losses) sum += x;
    return { run, losses, meanLoss: losses.length ? sum / losses.length : NaN };
  }

  private async refresh(state: AppState) {
    const seq = ++this.seq;
    const { ids, truncated } = this.encode(state.text);
    if (ids.length < 2) {
      this.analysis = null;
      this.status = { running: false, error: null };
      this.emit();
      return;
    }
    this.status = { running: true, error: this.status.error };
    this.emit();
    try {
      const key = ids.join(",");
      let intact = this.intactCache?.key === key ? this.intactCache.pass : null;
      if (!intact) {
        intact = this.pass(await this.client.run(ids, { capture: true }), ids);
        this.intactCache = { key, pass: intact };
      }
      let ablated: Pass | null = null;
      if (hasAblation(state.ablation)) {
        const ablation = toEngineAblation(state.ablation, this.config);
        ablated = this.pass(await this.client.run(ids, { ablation, capture: true }), ids);
      }
      if (seq !== this.seq) return;
      this.analysis = { ids, truncated, intact, ablated };
      this.status = { running: false, error: null };
    } catch (err) {
      if (seq !== this.seq) return;
      this.status = { running: false, error: err instanceof Error ? err.message : String(err) };
    }
    this.emit();
  }
}
