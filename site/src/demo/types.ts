// Shape of public/data/episodes.json, written by `rl-lab export` (rl_lab.export.cli).
import type { Layout } from "../env/doorkey.ts";

export type Outcome = "success" | "timeout" | "lava";

export interface Rollout {
  actions: number[];
  return: number;
  outcome: Outcome | null;
}

export interface LayoutEntry {
  seed: number;
  layout: Layout;
  episodes: Record<string, { greedy: Rollout; sampled: Rollout }>;
}

export interface PlanOption {
  plan: string[];
  p: number;
}

export interface PlanEvent {
  memory_version: number;
  plans: PlanOption[];
  step: number;
  source: string;
}

export interface Reflection {
  update: number;
  step: number;
  summary: string;
  lesson: string;
  outcome: string;
  memory: string[];
  memory_version: number;
}

export interface Trace {
  plans: Record<string, PlanEvent[]>;
  reflections: Reflection[];
}

export interface ModelInfo {
  file: string;
  onnx: string;
  opset: number;
  obs_shape: number[];
  checked: number;
  max_abs_logit_diff: number;
  argmax_agreement: number;
}

export interface EnvDemo {
  runs: Record<string, string>;
  models: Record<string, ModelInfo>;
  layouts: LayoutEntry[];
  traces?: Record<string, Trace>;
}

export interface DemoManifest {
  envs: Record<string, EnvDemo>;
}

const isInt = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);
const isIntList = (v: unknown): boolean => Array.isArray(v) && v.every(isInt);

/**
 * Structural check of the fetched manifest before anything is drawn from it: every number the
 * renderer interpolates into SVG markup must really be an integer, so the data can never inject
 * markup. Throws with the first problem found.
 */
export function assertManifest(data: unknown): asserts data is DemoManifest {
  const fail = (where: string): never => {
    throw new Error(`episodes.json: unexpected shape at ${where}`);
  };
  if (typeof data !== "object" || data === null || typeof (data as DemoManifest).envs !== "object") fail("envs");
  for (const [task, env] of Object.entries((data as DemoManifest).envs)) {
    if (!Array.isArray(env.layouts)) fail(`${task}.layouts`);
    env.layouts.forEach((lay, i) => {
      const L = lay.layout;
      const where = `${task}.layouts[${i}]`;
      if (!L || !isInt(L.width) || !isInt(L.height) || !isInt(L.agent_dir) || !isInt(L.max_steps)) fail(where);
      if (!isIntList(L.agent_pos) || L.agent_pos.length !== 2) fail(`${where}.agent_pos`);
      if (!Array.isArray(L.grid) || !L.grid.every((col) => Array.isArray(col) && col.every(isIntList))) fail(`${where}.grid`);
      for (const [m, eps] of Object.entries(lay.episodes))
        for (const mode of ["greedy", "sampled"] as const)
          if (!isIntList(eps[mode]?.actions)) fail(`${where}.episodes.${m}.${mode}`);
    });
  }
}
