// Build-time data: the report's site JSON (results/site) and the exported demo manifest.
// Everything the page states as a number comes from these files.
import fs from "node:fs";
import path from "node:path";

export interface Interval {
  iqm: number | null;
  lo: number | null;
  hi: number | null;
  n: number;
}

export interface FinalCell extends Interval {
  method: string;
  env: string; // a task id, or "all" for the pooled estimate
  // The headline interval samples each action from the policy; this one plays the same final
  // episodes with the most likely action.
  greedy?: Interval;
}

export interface EfficiencyCell {
  method: string;
  env: string;
  threshold: number;
  median_steps: number | null;
  reached: number;
  n: number;
}

export interface CostCell {
  method: string;
  env: string;
  wall_min: number | null;
  llm_calls_per_1k: number | null;
  backend_calls_per_1k: number | null;
  tokens_per_1k: number | null;
  all_tokens_per_1k: number | null;
  cache_hit_rate: number | null;
  latency_p50_s: number | null;
  latency_p95_s: number | null;
  fallbacks: number | null;
}

export interface AblationRow extends Interval {
  label: string;
  method: string;
  tag: string; // "reference" for the unablated main-sweep runs
  llm_calls_per_1k: number | null;
  backend_calls_per_1k: number | null;
  wall_min: number | null;
}

export interface Summary {
  methods: Array<{ id: string; label: string }>;
  envs: Array<{ id: string; label: string; total_steps: number }>;
  final: FinalCell[];
  efficiency: EfficiencyCell[];
  cost: CostCell[];
  ablations: AblationRow[];
  meta: { main_runs: number; ablation_runs: number; git_shas: string[]; seeds: number[] };
}

export interface Curve {
  method: string;
  env: string;
  steps: number[];
  iqm: number[];
  lo: number[];
  hi: number[];
  seeds: number;
}

export interface SiteData {
  summary: Summary;
  curves: Curve[];
  /** Every number the paper reports, keyed "kind:a:b" (results/paper/numbers.json). */
  numbers: Record<string, string>;
  resultsDir: string;
}

export function resultsDir(root: string): string {
  return path.resolve(root, process.env["RL_LAB_RESULTS"] ?? "../results");
}

function readJson<T>(file: string): T {
  if (!fs.existsSync(file)) {
    throw new Error(
      `missing ${file}: run \`rl-lab report\` (or set RL_LAB_RESULTS to a results directory)`,
    );
  }
  return JSON.parse(fs.readFileSync(file, "utf-8")) as T;
}

export function loadSiteData(root: string): SiteData {
  const dir = resultsDir(root);
  return {
    summary: readJson<Summary>(path.join(dir, "site", "summary.json")),
    curves: readJson<Curve[]>(path.join(dir, "site", "curves.json")),
    numbers: readJson<Record<string, string>>(path.join(dir, "paper", "numbers.json")),
    resultsDir: dir,
  };
}

export function finalCell(s: Summary, method: string, env: string): FinalCell | undefined {
  return s.final.find((c) => c.method === method && c.env === env);
}
