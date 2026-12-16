// The demo's markup with its first frame drawn at build time, so the figure is complete before
// any script runs; src/demo/player.ts takes over in the browser.
import fs from "node:fs";
import path from "node:path";
import { DoorKeyEnv } from "../env/doorkey.ts";
import { gridSvg, stateText } from "../demo/grid.ts";
import { memoryAt, routeAt } from "../demo/route.ts";
import type { DemoManifest, EnvDemo, Trace } from "../demo/types.ts";
import { DEMO_METHODS, METHOD_BY_ID, TASKS } from "../methods.ts";
import { bullet, esc } from "./render.ts";

export const DEFAULT_TASK = "simple";
export const ROUTE_METHODS = ["teacher_llm", "teacher_llm_reflexion"] as const;

export function loadManifest(root: string): DemoManifest {
  const file = path.join(root, "public", "data", "episodes.json");
  if (!fs.existsSync(file))
    throw new Error(`missing ${file}: run \`rl-lab export all\` to record the demo episodes`);
  return JSON.parse(fs.readFileSync(file, "utf-8")) as DemoManifest;
}

export function demoTasks(m: DemoManifest): string[] {
  return TASKS.map((t) => t.id).filter((id) => (m.envs[id]?.layouts.length ?? 0) > 0);
}

function stops(plan: string[] | null, current: number): string {
  if (!plan) return `<li class="stop is-none">No recorded plan for this situation</li>`;
  return plan
    .map((s, i) => {
      const state = current === -1 || i < current ? "is-done" : i === current ? "is-now" : "is-next";
      const sr = state === "is-done" ? "done" : state === "is-now" ? "current step" : "to come";
      return `<li class="stop ${state}"><span class="vh">${sr}: </span>${esc(s)}</li>`;
    })
    .join("");
}

/** Lessons in the prompt for the plan in use (the player.ts wording, drawn before any script runs). */
function noticesBoard(trace: Trace | undefined, version: number | null): string {
  const last = trace?.reflections[trace.reflections.length - 1];
  const memory = version === null ? (last?.memory ?? []) : memoryAt(trace, version);
  const note =
    version === null
      ? "No plan for this situation: the last memory recorded in training."
      : version
        ? `Memory version ${version}, the one in the prompt when this plan was made.`
        : "This plan was made before the first lesson was stored.";
  const items = memory.length
    ? memory.map((t) => `<li><span>${esc(t)}</span></li>`).join("")
    : `<li class="empty">${version === null ? "No lessons were recorded for this run." : "No lessons in memory yet."}</li>`;
  return (
    `<div class="notices" data-notices><h3 class="notices-title">Service notices: lessons in the planner's memory</h3>` +
    `<p class="notices-note" data-lessons-note>${esc(note)}</p><ol data-lessons>${items}</ol></div>`
  );
}

export function routeStrip(method: string, entry: EnvDemo | undefined, env: DoorKeyEnv, colored: boolean): string {
  const m = METHOD_BY_ID.get(method);
  const trace: Trace | undefined = entry?.traces?.[method];
  const view = routeAt(env, colored, trace);
  const meta =
    view.p === null
      ? "The teacher never met this situation during training."
      : `${Math.round(view.p * 100)}% of the teacher's samples chose this plan · ${view.options} distinct plan${view.options === 1 ? "" : "s"}`;
  const notices = method === "teacher_llm_reflexion" ? noticesBoard(trace, view.event ? view.memoryVersion : null) : "";
  return (
    `<section class="route" data-route-for="${method}" data-line="${method}" aria-label="${esc(m?.label ?? method)}: teacher's plan">` +
    `<header class="route-head">${bullet(method)}<span class="route-name">${esc(m?.label ?? method)}</span>` +
    `<span class="route-run" data-run>${esc(entry?.runs[method] ?? "")}</span></header>` +
    `<p class="board"><span class="board-label">Situation</span> <code data-desc>${esc(view.desc)}</code></p>` +
    `<ol class="stops" data-stops>${stops(view.plan, view.current)}</ol>` +
    `<p class="route-meta" data-route-meta>${esc(meta)}</p>` +
    notices +
    `</section>`
  );
}

/** The training log's frame; src/demo/log.ts fills the lanes from the recorded traces. */
export function trainingLog(entry: EnvDemo | undefined): string {
  const traces = entry?.traces ?? {};
  const counts = ROUTE_METHODS.filter((m) => traces[m]).map((m) => {
    const t = traces[m];
    const plans = Object.values(t?.plans ?? {}).reduce((n, evs) => n + evs.length, 0);
    const refl = t?.reflections.length ?? 0;
    const label = METHOD_BY_ID.get(m)?.label ?? m;
    return `${label}: ${plans} planner call${plans === 1 ? "" : "s"}${refl ? `, ${refl} reflections` : ""}`;
  });
  return (
    `<section class="log" data-log aria-labelledby="log-h"${counts.length ? "" : " hidden"}>` +
    `<div class="log-head"><h3 id="log-h" class="log-title">Training log</h3>` +
    `<button type="button" class="btn" data-log-follow hidden>Follow the agent</button></div>` +
    `<p class="log-intro">Every call the two teachers made to the planner, and every reflection, placed at the ` +
    `environment step it happened, over the half of training in which the teacher speaks. The ringed mark is the ` +
    `call whose plan the student's current situation gets. Without Reflexion the teacher asks once per situation ` +
    `and keeps the answer, so all its calls come at the very start; with Reflexion every new lesson changes the ` +
    `prompt, and a situation is asked again the next time it comes up. Pick a mark, or focus a lane and use the ` +
    `arrow keys, to read any call or reflection.</p>` +
    `<div class="log-lanes" data-log-lanes><p class="log-static">${esc(counts.join(" · "))}</p></div>` +
    `<p class="log-key"><span><i class="key-tick" aria-hidden="true"></i>planner call</span>` +
    `<span><i class="key-tick is-fallback" aria-hidden="true"></i>call answered by the fallback plan</span>` +
    `<span><i class="key-dot" aria-hidden="true"></i>lesson stored</span>` +
    `<span><i class="key-dot is-hollow" aria-hidden="true"></i>near-duplicate or invalid lesson, nothing stored</span></p>` +
    `<div class="log-detail" data-log-detail aria-live="polite"></div>` +
    `</section>`
  );
}

export function demoFigure(manifest: DemoManifest, liveMegabytes: number, budgets: ReadonlyMap<string, number>): string {
  const tasks = demoTasks(manifest);
  if (tasks.length === 0) return `<p class="pending">The demo episodes have not been exported yet.</p>`;
  const task = tasks.includes(DEFAULT_TASK) ? DEFAULT_TASK : (tasks[0] ?? DEFAULT_TASK);
  const entry = manifest.envs[task];
  const lay = entry?.layouts[0];
  if (!entry || !lay) return "";
  const colored = task === "colored";
  const options = tasks
    .map((t) => {
      const info = TASKS.find((x) => x.id === t);
      const budget = budgets.get(t);
      return `<option value="${t}"${budget ? ` data-budget="${Math.round(budget)}"` : ""}${t === task ? " selected" : ""}>${esc(info?.label ?? t)}</option>`;
    })
    .join("");
  const layoutButtons = entry.layouts
    .map(
      (_, i) =>
        `<button type="button" data-layout="${i}" aria-pressed="${i === 0}" disabled>${i + 1}</button>`,
    )
    .join("");
  let longest = 0;
  const panels = DEMO_METHODS.map((method) => {
    const m = METHOD_BY_ID.get(method);
    const rec = lay.episodes[method]?.greedy;
    longest = Math.max(longest, rec?.actions.length ?? 0);
    const env = new DoorKeyEnv(lay.layout);
    const title = `${m?.label ?? method}, step 0`;
    const body = rec
      ? gridSvg(env, { method, trail: [[...env.agentPos]], title, idPrefix: `p-${method}` })
      : `<p class="pending">No ${esc(m?.label ?? method)} run on this task yet.</p>`;
    return (
      `<figure class="panel" data-panel="${method}" data-line="${method}">` +
      `<figcaption class="panel-head">${bullet(method)}<span class="panel-name">${esc(m?.label ?? method)}</span>` +
      `<span class="panel-outcome" data-outcome></span></figcaption>` +
      `<div class="stage" data-stage>${body}</div>` +
      `<p class="status" data-status>Step 0 · ${esc(stateText(env))}</p></figure>`
    );
  }).join("");
  const env0 = new DoorKeyEnv(lay.layout);
  const routes = ROUTE_METHODS.map((method) => routeStrip(method, entry, env0, colored)).join("");
  return (
    `<div class="demo" data-demo data-default-task="${task}">` +
    `<div class="demo-controls">` +
    `<label class="field"><span class="field-label">Task</span><select data-task-select disabled>${options}</select></label>` +
    `<div class="field" role="group" aria-label="Layout"><span class="field-label" aria-hidden="true">Layout</span><div class="seg" data-layouts>${layoutButtons}</div></div>` +
    `<div class="field" role="radiogroup" aria-label="Policy"><span class="field-label" aria-hidden="true">Policy</span><div class="seg">` +
    `<button type="button" role="radio" aria-checked="true" data-mode="greedy" disabled>Greedy</button>` +
    `<button type="button" role="radio" aria-checked="false" data-mode="sampled" disabled>Sampled</button></div></div>` +
    `</div>` +
    `<div class="panels">${panels}</div>` +
    `<div class="transport">` +
    `<button type="button" class="btn" data-play disabled>Play</button>` +
    `<button type="button" class="btn icon" data-back aria-label="Step back" disabled><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3L5 8l5 5"/></svg></button>` +
    `<button type="button" class="btn icon" data-fwd aria-label="Step forward" disabled><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6 3l5 5-5 5"/></svg></button>` +
    `<input type="range" class="scrub" min="0" max="${longest}" step="1" value="0" data-scrub aria-label="Episode step" disabled>` +
    `<output class="clock" data-clock>0 / ${longest}</output>` +
    `</div>` +
    `<div class="routes">${routes}</div>` +
    trainingLog(entry) +
    `<div class="live"><div class="live-buttons"><button type="button" class="btn" data-live disabled>Run the policies live in this browser</button>` +
    `<button type="button" class="btn" data-resample hidden>Draw another sample</button></div>` +
    `<p class="live-status" data-live-status role="status">The panels replay episodes recorded in Python. Live mode downloads the ONNX ` +
    `policies and the ONNX Runtime WebAssembly build (${liveMegabytes.toFixed(0)} MB before compression) and steps the TypeScript port of the environment instead.</p></div>` +
    `<noscript><p class="pending">The controls need JavaScript; the first frame above is drawn without it.</p></noscript>` +
    `</div>`
  );
}
