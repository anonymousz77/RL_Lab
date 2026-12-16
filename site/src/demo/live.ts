// Live mode: the exported ONNX policies act on the TypeScript DoorKey port in this browser.
// Greedy live episodes are checked against the recorded Python episodes action by action.
import { DoorKeyEnv, type Layout } from "../env/doorkey.ts";
import { DEMO_METHODS, METHOD_BY_ID } from "../methods.ts";
import type { DemoPlayer, LiveActions, Selection } from "./player.ts";
import type { DemoManifest } from "./types.ts";

type Ort = typeof import("onnxruntime-web/wasm");
type Session = Awaited<ReturnType<Ort["InferenceSession"]["create"]>>;

let ortModule: Promise<Ort> | null = null;
const sessions = new Map<string, Promise<Session>>();

function loadOrt(): Promise<Ort> {
  // The bundler emits the WebAssembly runtime as a hashed same-origin asset (see the CSP).
  ortModule ??= import("onnxruntime-web/wasm").then(
    (ort) => {
      ort.env.wasm.numThreads = 1;
      return ort;
    },
    (err: unknown) => {
      ortModule = null; // a failed load is retried on the next attempt, not cached
      throw err;
    },
  );
  return ortModule;
}

function session(ort: Ort, file: string): Promise<Session> {
  let s = sessions.get(file);
  if (!s) {
    s = ort.InferenceSession.create(`/data/${file}`, { executionProviders: ["wasm"] });
    sessions.set(file, s);
    // A failed fetch or compile is retried on the next attempt, not cached.
    s.catch(() => sessions.delete(file));
  }
  return s;
}

/** Small seeded PRNG (mulberry32) so a live sample can be replayed from the URL-less state. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function argmax(v: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if ((v[i] ?? -Infinity) > (v[best] ?? -Infinity)) best = i;
  return best;
}

export function sample(logits: ArrayLike<number>, u: number): number {
  const m = Math.max(...Array.from(logits));
  const e = Array.from(logits, (x) => Math.exp(x - m));
  const z = e.reduce((a, b) => a + b, 0);
  let acc = 0;
  for (let i = 0; i < e.length; i++) {
    acc += (e[i] ?? 0) / z;
    if (u < acc) return i;
  }
  return e.length - 1;
}

export async function rollout(
  ort: Ort,
  s: Session,
  layout: Layout,
  greedy: boolean,
  rng: () => number,
): Promise<number[]> {
  const env = new DoorKeyEnv(layout);
  let obs = env.observation();
  const actions: number[] = [];
  for (let t = 0; t < layout.max_steps; t++) {
    const input = new ort.Tensor("float32", Float32Array.from(obs), [1, env.width, env.height, 4]);
    const out = await s.run({ obs: input });
    const logits = out["logits"]?.data as Float32Array | undefined;
    if (!logits) throw new Error("the policy returned no logits");
    const a = greedy ? argmax(logits) : sample(logits, rng());
    actions.push(a);
    const r = env.step(a);
    obs = r.obs;
    if (r.terminated || r.truncated) break;
  }
  return actions;
}

/** One policy's greedy live episode against its recorded one; diff is the first differing step or -1. */
export interface GreedyCheck {
  name: string;
  length: number;
  diff: number;
}

/** The status line after a greedy live run: a match is claimed only if every policy matches. */
export function greedyStatus(checks: readonly GreedyCheck[]): string {
  const notes = checks.map((c) =>
    c.diff === -1 ? `${c.name} ${c.length} of ${c.length}` : `${c.name} differs from step ${c.diff + 1}`,
  );
  const lead = checks.every((c) => c.diff === -1)
    ? "Actions match the recorded Python episodes"
    : "Not every action matches the recorded Python episodes";
  return `the policies are acting in this browser. ${lead}: ${notes.join(", ")}.`;
}

function firstDifference(a: readonly number[], b: readonly number[]): number {
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return -1;
}

export function initLive(player: DemoPlayer, manifest: DemoManifest): void {
  const button = player.root.querySelector<HTMLButtonElement>("[data-live]");
  const again = player.root.querySelector<HTMLButtonElement>("[data-resample]");
  const status = player.root.querySelector<HTMLElement>("[data-live-status]");
  if (!button || !status || !again) return;
  const recordedText = status.textContent ?? "";
  let on = false;
  let draws = 0;
  let generation = 0;

  async function run(sel: Selection): Promise<void> {
    const mine = ++generation;
    const entry = manifest.envs[sel.task];
    const lay = entry?.layouts[sel.layout];
    if (!entry || !lay) return;
    status!.textContent = "Loading ONNX Runtime and the policies…";
    button!.disabled = true;
    let failure: string | null = null;
    const actions: LiveActions = {};
    const checks: GreedyCheck[] = [];
    try {
      const ort = await loadOrt();
      const rng = mulberry32(lay.seed * 1009 + ++draws);
      for (const m of DEMO_METHODS) {
        const model = entry.models[m];
        if (!model) continue;
        const s = await session(ort, model.file);
        actions[m] = await rollout(ort, s, lay.layout, sel.mode === "greedy", rng);
        if (sel.mode === "greedy") {
          const rec = lay.episodes[m]?.greedy.actions ?? [];
          const d = firstDifference(actions[m] ?? [], rec);
          checks.push({ name: METHOD_BY_ID.get(m)?.short ?? m, length: rec.length, diff: d });
        }
      }
    } catch (err) {
      failure = err instanceof Error ? err.message : String(err);
    }
    // A newer run, or switching live mode off, owns the controls and the status from here on.
    if (mine !== generation) return;
    if (failure !== null) {
      on = false;
      player.setLive(null);
      status!.textContent = `Live mode could not start (${failure}). The recorded episodes are still shown.`;
    } else if (on) {
      player.setLive(actions);
      status!.textContent = "";
      const lead = document.createElement("strong");
      lead.textContent = "Live: ";
      status!.append(
        lead,
        sel.mode === "greedy"
          ? greedyStatus(checks)
          : "a fresh sample from each policy in this browser, so it differs from the recorded sample.",
      );
    }
    button!.disabled = false;
    button!.textContent = on ? "Back to the recorded episodes" : "Run the policies live in this browser";
    again!.hidden = !(on && sel.mode === "sampled");
  }

  button.addEventListener("click", () => {
    if (on) {
      on = false;
      generation++;
      player.setLive(null);
      status.textContent = recordedText;
      button.disabled = false;
      button.textContent = "Run the policies live in this browser";
      again.hidden = true;
      return;
    }
    on = true;
    void run(player.sel);
  });
  again.addEventListener("click", () => {
    if (on) void run(player.sel);
  });
  player.onSelection = (sel) => {
    if (on) void run(sel);
    else status.textContent = recordedText;
  };
  button.disabled = false; // usable only now that its handler exists
}
