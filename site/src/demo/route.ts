// What the recorded teacher planned for the situation the student is in now.
import type { DoorKeyEnv } from "../env/doorkey.ts";
import { currentStep, describe, extract, parseStep } from "../env/symbolic.ts";
import type { PlanEvent, Trace } from "./types.ts";

export interface RouteView {
  /** The planner's input text for this observation. */
  desc: string;
  /** Most probable plan in the teacher's recorded distribution, or null if never planned. */
  plan: string[] | null;
  /** Its probability under the teacher's soft distribution (share of samples). */
  p: number | null;
  /** How many distinct plans the samples produced. */
  options: number;
  /** Index of the first unfinished step; -1 when every step is done. */
  current: number;
  /** Reflexion memory version the plan was made with (0 without Reflexion). */
  memoryVersion: number | null;
  /** The recorded planner call this view comes from (identity matters: the log highlights it). */
  event: PlanEvent | null;
}

export function latestPlan(trace: Trace | undefined, desc: string): PlanEvent | null {
  const events = trace?.plans[desc];
  if (!events || events.length === 0) return null;
  return events.reduce((a, b) => (b.memory_version >= a.memory_version ? b : a));
}

export function routeAt(env: DoorKeyEnv, colored: boolean, trace: Trace | undefined): RouteView {
  const state = extract(env.observation(), env.width, env.height);
  const desc = describe(state, colored);
  const event = latestPlan(trace, desc);
  if (!event || event.plans.length === 0)
    return { desc, plan: null, p: null, options: 0, current: -1, memoryVersion: null, event: null };
  const top = event.plans.reduce((a, b) => (b.p > a.p ? b : a));
  const steps = top.plan.map(parseStep);
  return {
    desc,
    plan: top.plan,
    p: top.p,
    options: event.plans.length,
    current: currentStep(steps, state),
    memoryVersion: event.memory_version,
    event,
  };
}

/** The lessons that were in the planner's memory at a given memory version (empty at 0). */
export function memoryAt(trace: Trace | undefined, version: number | null): string[] {
  if (!trace || !version) return [];
  const hit = trace.reflections.find((r) => r.memory_version === version);
  if (hit) return hit.memory;
  // Duplicate lessons do not bump the version: take the last reflection at or below it.
  let best: string[] = [];
  for (const r of trace.reflections) if (r.memory_version <= version) best = r.memory;
  return best;
}
