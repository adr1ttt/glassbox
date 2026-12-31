import type { HeadRef, NeuronRef } from "../engine/index";

/** Shape of web/public/results/<model>.json, see docs/interfaces.md section 4. */
export interface Results {
  model: string;
  config: Record<string, number | string>;
  train?: { steps?: number; val_loss?: number; params?: number };
  head_scores?: Record<string, number[][]>;
  behaviours: Behaviour[];
}

export interface Behaviour {
  id: string;
  title: string;
  summary: string;
  metric: { name: string; unit: string; clean: number; random?: number };
  examples: string[];
  ablations: AblationRow[];
  circuit: {
    heads: HeadRef[];
    neurons: NeuronRef[];
    metric: number;
    random_baseline?: { metric_mean: number; metric_std: number; n: number };
  };
}

export interface AblationRow {
  label: string;
  heads: HeadRef[];
  neurons: NeuronRef[];
  metric: number;
}

export async function loadResults(url: string): Promise<Results | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const data = (await res.json()) as Results;
    if (!data || !Array.isArray(data.behaviours)) return null;
    return data;
  } catch {
    return null;
  }
}
