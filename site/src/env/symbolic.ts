// Symbolic reading of a historical observation and the planner's text, ported from
// rl_lab.envs.symbolic, rl_lab.teacher.describe and rl_lab.teacher.options.step_done.
// Parity with Python is tested step by step in tests/parity.test.ts.
import { COLOR_NAMES, DIR_TO_VEC, NO_AGENT, OBJECT } from "./constants.ts";

export interface SeenObject {
  kind: "key" | "door";
  color: string;
  x: number;
  y: number;
  state: number;
}

export interface SymbolicState {
  agentX: number;
  agentY: number;
  agentDir: number;
  carrying: { kind: "key"; color: string } | null;
  keys: SeenObject[];
  doors: SeenObject[];
  width: number;
  height: number;
}

/** Observation is (W, H, 4) flattened in C order: index (x * H + y) * 4 + channel. */
export function extract(obs: Uint8Array, width: number, height: number): SymbolicState {
  const at = (x: number, y: number, c: number): number => obs[(x * height + y) * 4 + c] ?? 0;
  const colorName = (code: number): string => COLOR_NAMES[code] ?? `colour-${code}`;
  let agent: [number, number, number] | null = null;
  for (let x = 0; x < width; x++)
    for (let y = 0; y < height; y++) {
      const d = at(x, y, 3);
      if (d !== NO_AGENT) {
        if (agent) throw new Error("expected exactly one agent cell");
        agent = [x, y, d];
      }
    }
  if (!agent) throw new Error("expected exactly one agent cell");
  const [ax, ay, dir] = agent;
  const carrying =
    at(ax, ay, 0) === OBJECT.key ? { kind: "key" as const, color: colorName(at(ax, ay, 1)) } : null;
  const keys: SeenObject[] = [];
  const doors: SeenObject[] = [];
  for (let x = 0; x < width; x++)
    for (let y = 0; y < height; y++) {
      const obj = at(x, y, 0);
      if (obj === OBJECT.key && !(x === ax && y === ay))
        keys.push({ kind: "key", color: colorName(at(x, y, 1)), x, y, state: 0 });
      else if (obj === OBJECT.door)
        doors.push({ kind: "door", color: colorName(at(x, y, 1)), x, y, state: at(x, y, 2) });
    }
  return { agentX: ax, agentY: ay, agentDir: dir, carrying, keys, doors, width, height };
}

/** LLM4Teach's situation text: "Agent sees <key>, <door>, holds <nothing>." */
export function describe(state: SymbolicState, withColors: boolean): string {
  const name = (o: { kind: string; color: string }): string =>
    `<${withColors ? `${o.color} ${o.kind}` : o.kind}>`;
  const seen: string[] = [];
  for (const o of [...state.keys, ...state.doors]) {
    const n = name(o);
    if (!seen.includes(n)) seen.push(n);
  }
  const sees = seen.length ? seen.join(", ") : "<nothing>";
  const holds = state.carrying ? name(state.carrying) : "<nothing>";
  return `Agent sees ${sees}, holds ${holds}.`;
}

export type Verb = "explore" | "go to" | "pick up" | "open" | "drop";

export interface PlanStep {
  verb: Verb;
  object: { kind: "key" | "door"; color: string | null } | null;
  text: string;
}

const STEP_RE = /^(go to|pick up|open|drop) <(?:(red|green|blue|purple|yellow|grey) )?(key|door)>$/;

/** Parse one canonical step string as recorded by the planner (str(Step) in Python). */
export function parseStep(text: string): PlanStep {
  if (text === "explore") return { verb: "explore", object: null, text };
  const m = STEP_RE.exec(text);
  if (!m) throw new Error(`not a recorded plan step: ${text}`);
  return {
    verb: m[1] as Verb,
    object: { kind: m[3] as "key" | "door", color: m[2] ?? null },
    text,
  };
}

function matches(ref: NonNullable<PlanStep["object"]>, kind: string, color: string): boolean {
  return ref.kind === kind && (ref.color === null || ref.color === color);
}

function positions(ref: NonNullable<PlanStep["object"]>, s: SymbolicState): Array<[number, number]> {
  const pool = ref.kind === "key" ? s.keys : s.doors;
  return pool.filter((o) => matches(ref, o.kind, o.color)).map((o) => [o.x, o.y]);
}

function known(ref: NonNullable<PlanStep["object"]>, s: SymbolicState): boolean {
  const carried = s.carrying !== null && matches(ref, s.carrying.kind, s.carrying.color);
  return carried || positions(ref, s).length > 0;
}

/** Stateless completion test the teacher uses to find the first unfinished step. */
export function stepDone(step: PlanStep, rest: PlanStep[], s: SymbolicState): boolean {
  if (step.verb === "explore") return rest.some((r) => r.object !== null && known(r.object, s));
  const ref = step.object;
  if (!ref) return false;
  const carried = s.carrying !== null && matches(ref, s.carrying.kind, s.carrying.color);
  if (step.verb === "go to") {
    const vec = DIR_TO_VEC[s.agentDir];
    if (!vec) return false;
    const fx = s.agentX + vec[0];
    const fy = s.agentY + vec[1];
    return positions(ref, s).some(([x, y]) => x === fx && y === fy);
  }
  if (step.verb === "pick up") return carried;
  if (step.verb === "drop") return !carried;
  return false; // "open": an opened door ends the episode
}

/** Index of the first unfinished step of ``plan`` in ``state``; -1 when all are done. */
export function currentStep(plan: PlanStep[], s: SymbolicState): number {
  return plan.findIndex((step, i) => !stepDone(step, plan.slice(i + 1), s));
}
