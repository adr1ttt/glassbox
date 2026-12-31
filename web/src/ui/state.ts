import type { Ablation, HeadRef, ModelConfig, NeuronRef, RunResult } from "../engine/index";

export type ViewId = "playground" | "switchboard" | "attention" | "findings";

export interface AblationState {
  heads: HeadRef[];
  mlpLayers: number[];
  neurons: NeuronRef[];
  mode: "mean" | "zero";
}

export interface AppState {
  text: string;
  ablation: AblationState;
  view: ViewId;
  attnLayer: number;
  attnHead: number;
}

export interface Pass {
  run: RunResult;
  losses: Float32Array; // length T-1; losses[i] is the loss on token i+1
  meanLoss: number;
}

export interface Analysis {
  ids: number[];
  truncated: boolean;
  intact: Pass;
  ablated: Pass | null;
}

type Listener = (state: AppState, prev: AppState) => void;

export class Store {
  private listeners = new Set<Listener>();

  constructor(public state: AppState) {}

  set(patch: Partial<AppState>) {
    const prev = this.state;
    this.state = { ...prev, ...patch };
    for (const fn of this.listeners) fn(this.state, prev);
  }

  setAblation(patch: Partial<AblationState>) {
    this.set({ ablation: { ...this.state.ablation, ...patch } });
  }

  on(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
}

export const emptyAblation = (): AblationState => ({ heads: [], mlpLayers: [], neurons: [], mode: "mean" });

export function hasAblation(a: AblationState): boolean {
  return a.heads.length > 0 || a.mlpLayers.length > 0 || a.neurons.length > 0;
}

export function countAblated(a: AblationState): { heads: number; mlps: number; neurons: number } {
  return { heads: a.heads.length, mlps: a.mlpLayers.length, neurons: a.neurons.length };
}

export function isHeadOff(a: AblationState, layer: number, head: number): boolean {
  return a.heads.some(([l, h]) => l === layer && h === head);
}

export function toggleHead(a: AblationState, layer: number, head: number): HeadRef[] {
  return isHeadOff(a, layer, head)
    ? a.heads.filter(([l, h]) => !(l === layer && h === head))
    : [...a.heads, [layer, head] as HeadRef].sort((x, y) => x[0] - y[0] || x[1] - y[1]);
}

/** Expand the UI's view of an ablation (whole MLP layers + single neurons) into the engine's. */
export function toEngineAblation(a: AblationState, cfg: ModelConfig): Ablation {
  const neurons: NeuronRef[] = [];
  const whole = new Set(a.mlpLayers);
  for (const layer of whole) for (let n = 0; n < cfg.dMlp; n++) neurons.push([layer, n]);
  for (const [l, n] of a.neurons) if (!whole.has(l)) neurons.push([l, n]);
  return { heads: a.heads, neurons, mode: a.mode };
}

export function ablationKey(a: AblationState): string {
  return JSON.stringify([a.heads, [...a.mlpLayers].sort(), a.neurons, a.mode]);
}

export function describeAblation(a: AblationState): string {
  const parts: string[] = [];
  if (a.heads.length) parts.push(plural(a.heads.length, "head"));
  if (a.mlpLayers.length) parts.push(plural(a.mlpLayers.length, "MLP layer"));
  if (a.neurons.length) parts.push(plural(a.neurons.length, "neuron"));
  return parts.join(", ");
}

export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** Parse neuron ids typed as "2:145", "L2 N145", "2.145" separated by commas or spaces. */
export function parseNeurons(text: string, cfg: ModelConfig): { neurons: NeuronRef[]; errors: string[] } {
  const neurons: NeuronRef[] = [];
  const errors: string[] = [];
  const seen = new Set<string>();
  for (const raw of text.split(/[,;\n]+/)) {
    const part = raw.trim();
    if (!part) continue;
    const m = /^l?\s*(\d+)\s*(?:[:./\s]|\s*n)\s*n?\s*(\d+)$/i.exec(part);
    if (!m) {
      errors.push(`"${part}" is not layer:neuron`);
      continue;
    }
    const layer = Number(m[1]);
    const neuron = Number(m[2]);
    if (layer >= cfg.nLayers || neuron >= cfg.dMlp) {
      errors.push(`${layer}:${neuron} is out of range`);
      continue;
    }
    const key = `${layer}:${neuron}`;
    if (!seen.has(key)) {
      seen.add(key);
      neurons.push([layer, neuron]);
    }
  }
  return { neurons, errors };
}

export function formatNeurons(neurons: NeuronRef[]): string {
  return neurons.map(([l, n]) => `${l}:${n}`).join(", ");
}
