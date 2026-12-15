// The side-by-side demo: one shared clock drives three replays and the teacher's route strips.
// The position (task, layout, policy, step) lives in the URL, so a shared link reopens it.
import { METHOD_BY_ID, DEMO_METHODS } from "../methods.ts";
import { gridSvg, stateText } from "./grid.ts";
import { TrainingLog } from "./log.ts";
import { Replay } from "./replay.ts";
import { memoryAt, routeAt } from "./route.ts";
import type { DemoManifest, EnvDemo, PlanEvent, Rollout } from "./types.ts";

export type Mode = "greedy" | "sampled";
const ROUTE_METHODS = ["teacher_llm", "teacher_llm_reflexion"];
const STEP_MS = 170;

export interface Selection {
  task: string;
  layout: number;
  mode: Mode;
}

export type LiveActions = Record<string, number[]>;

function outcomeText(r: Replay, recorded: Rollout | undefined, live: boolean): { text: string; success: boolean } {
  const last = r.lastResult;
  const n = r.length;
  let outcome = live ? null : (recorded?.outcome ?? null);
  if (live || outcome === null) {
    if (last?.terminated && last.reward > 0) outcome = "success";
    else if (last?.terminated) outcome = "lava";
    else outcome = "timeout";
  }
  if (outcome === "success") return { text: `Door opened at step ${n}`, success: true };
  if (outcome === "lava") return { text: `Lava at step ${n}`, success: false };
  return { text: `Timed out after ${n} steps`, success: false };
}

export class DemoPlayer {
  readonly root: HTMLElement;
  private readonly manifest: DemoManifest;
  sel: Selection;
  private t = 0;
  private timer: number | null = null;
  private replays = new Map<string, Replay>();
  private live: LiveActions | null = null;
  private urlTimer: number | null = null;
  /** The address bar follows the demo only once the reader drives it, or arrived with a demo link. */
  private urlFollows = false;
  private readonly log: TrainingLog | null;
  /** Called after the task, layout or policy changes (live mode recomputes its episodes). */
  onSelection: ((sel: Selection) => void) | null = null;

  constructor(root: HTMLElement, manifest: DemoManifest) {
    this.root = root;
    this.manifest = manifest;
    const tasks = Object.keys(manifest.envs).filter((k) => (manifest.envs[k]?.layouts.length ?? 0) > 0);
    const q = new URLSearchParams(location.search);
    const fallback = root.dataset["defaultTask"] ?? tasks[0] ?? "simple";
    const task = q.get("task") && tasks.includes(q.get("task") ?? "") ? (q.get("task") ?? fallback) : fallback;
    const layouts = manifest.envs[task]?.layouts.length ?? 1;
    const layout = Math.min(layouts - 1, Math.max(0, Number(q.get("layout") ?? "1") - 1 || 0));
    const mode: Mode = q.get("policy") === "sampled" ? "sampled" : "greedy";
    this.sel = { task, layout, mode };
    this.urlFollows = q.has("task") || q.has("step");
    const logEl = root.querySelector<HTMLElement>("[data-log]");
    this.log = logEl ? new TrainingLog(logEl) : null;
    this.build();
    this.load();
    this.logTask();
    this.t = Math.max(0, Math.min(this.maxLen, Number(q.get("step") ?? "0") || 0));
    this.bind();
    this.render();
    if (q.has("task") || q.has("step")) root.scrollIntoView({ block: "start" });
  }

  get entry(): EnvDemo | undefined {
    return this.manifest.envs[this.sel.task];
  }

  get maxLen(): number {
    return Math.max(0, ...Array.from(this.replays.values(), (r) => r.length));
  }

  private q<T extends Element>(sel: string): T | null {
    return this.root.querySelector<T>(sel);
  }

  /** Rebuild the layout buttons for the current task and enable every control. */
  private build(): void {
    const seg = this.q<HTMLElement>("[data-layouts]");
    if (seg) {
      seg.replaceChildren();
      (this.entry?.layouts ?? []).forEach((lay, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.dataset["layout"] = String(i);
        b.textContent = String(i + 1);
        b.setAttribute("aria-label", `Layout ${i + 1} (seed ${lay.seed})`);
        b.setAttribute("aria-pressed", String(i === this.sel.layout));
        seg.append(b);
      });
    }
    const select = this.q<HTMLSelectElement>("[data-task-select]");
    if (select) select.value = this.sel.task;
    for (const b of this.root.querySelectorAll<HTMLButtonElement>("[data-mode]"))
      b.setAttribute("aria-checked", String(b.dataset["mode"] === this.sel.mode));
    // Only the replay's own controls; live mode enables its buttons once its handlers exist.
    for (const el of this.root.querySelectorAll<HTMLButtonElement | HTMLInputElement | HTMLSelectElement>(
      "[data-task-select], [data-layout], [data-mode], [data-play], [data-back], [data-fwd], [data-scrub]",
    ))
      el.disabled = false;
  }

  private load(): void {
    const lay = this.entry?.layouts[this.sel.layout];
    this.replays.clear();
    if (!lay) return;
    for (const m of DEMO_METHODS) {
      const actions = this.live?.[m] ?? lay.episodes[m]?.[this.sel.mode]?.actions;
      if (actions) this.replays.set(m, new Replay(lay.layout, actions));
    }
    const scrub = this.q<HTMLInputElement>("[data-scrub]");
    if (scrub) scrub.max = String(this.maxLen);
  }

  setLive(actions: LiveActions | null): void {
    this.live = actions;
    const t = this.t;
    this.load();
    this.t = Math.min(t, this.maxLen);
    this.render();
  }

  select(change: Partial<Selection>): void {
    this.urlFollows = true;
    const taskChanged = change.task !== undefined && change.task !== this.sel.task;
    this.sel = { ...this.sel, ...change };
    if (taskChanged) {
      this.sel.layout = Math.min(this.sel.layout, (this.entry?.layouts.length ?? 1) - 1);
    }
    this.pause();
    this.live = null;
    this.build();
    this.load();
    if (taskChanged) this.logTask();
    this.t = 0;
    this.render();
    this.onSelection?.(this.sel);
  }

  private bind(): void {
    this.q<HTMLSelectElement>("[data-task-select]")?.addEventListener("change", (e) => {
      this.select({ task: (e.target as HTMLSelectElement).value });
    });
    this.q<HTMLElement>("[data-layouts]")?.addEventListener("click", (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>("[data-layout]");
      if (b) this.select({ layout: Number(b.dataset["layout"]) });
    });
    const modes = Array.from(this.root.querySelectorAll<HTMLButtonElement>("[data-mode]"));
    modes.forEach((b, i) => {
      b.addEventListener("click", () => this.select({ mode: b.dataset["mode"] === "sampled" ? "sampled" : "greedy" }));
      b.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        e.preventDefault();
        const next = modes[(i + (e.key === "ArrowRight" ? 1 : modes.length - 1)) % modes.length];
        next?.focus();
        next?.click();
      });
    });
    this.q<HTMLButtonElement>("[data-play]")?.addEventListener("click", () => {
      this.urlFollows = true;
      if (this.timer === null) this.play();
      else this.pause();
    });
    this.q<HTMLButtonElement>("[data-back]")?.addEventListener("click", () => {
      this.urlFollows = true;
      this.go(this.t - 1);
    });
    this.q<HTMLButtonElement>("[data-fwd]")?.addEventListener("click", () => {
      this.urlFollows = true;
      this.go(this.t + 1);
    });
    this.q<HTMLInputElement>("[data-scrub]")?.addEventListener("input", (e) => {
      this.urlFollows = true;
      this.pause();
      this.go(Number((e.target as HTMLInputElement).value));
    });
  }

  go(t: number): void {
    this.t = Math.max(0, Math.min(this.maxLen, Math.round(t)));
    this.render();
  }

  play(): void {
    if (this.t >= this.maxLen) this.t = 0;
    const tick = (): void => {
      if (this.t >= this.maxLen) return this.pause();
      this.go(this.t + 1);
      this.timer = window.setTimeout(tick, STEP_MS);
    };
    this.timer = window.setTimeout(tick, STEP_MS);
    this.playLabel();
  }

  pause(): void {
    if (this.timer !== null) window.clearTimeout(this.timer);
    this.timer = null;
    this.playLabel();
  }

  private playLabel(): void {
    const b = this.q<HTMLButtonElement>("[data-play]");
    if (b) b.textContent = this.timer !== null ? "Pause" : this.t >= this.maxLen && this.t > 0 ? "Replay" : "Play";
  }

  render(): void {
    const lay = this.entry?.layouts[this.sel.layout];
    for (const m of DEMO_METHODS) {
      const panel = this.q<HTMLElement>(`[data-panel="${m}"]`);
      if (!panel) continue;
      const stage = panel.querySelector<HTMLElement>("[data-stage]");
      const status = panel.querySelector<HTMLElement>("[data-status]");
      const outcome = panel.querySelector<HTMLElement>("[data-outcome]");
      const r = this.replays.get(m);
      const label = METHOD_BY_ID.get(m)?.label ?? m;
      if (!r || !stage || !status || !outcome) {
        if (stage) {
          const p = document.createElement("p");
          p.className = "pending";
          p.textContent = `No ${label} run on this task yet.`;
          stage.replaceChildren(p);
        }
        if (status) status.textContent = "";
        if (outcome) outcome.textContent = "";
        continue;
      }
      const env = r.seek(this.t);
      // Markup is built from numbers and fixed vocabulary only (see grid.ts), never from free text.
      stage.innerHTML = gridSvg(env, { method: m, trail: r.trail, title: `${label}, step ${r.step}`, idPrefix: `p-${m}` });
      status.textContent = `Step ${r.step} · ${stateText(env)}`;
      if (r.step >= r.length) {
        const rec = lay?.episodes[m]?.[this.sel.mode];
        const o = outcomeText(r, rec, this.live !== null);
        outcome.textContent = o.text;
        outcome.classList.toggle("is-success", o.success);
      } else {
        outcome.textContent = "";
        outcome.classList.remove("is-success");
      }
    }
    this.renderRoutes();
    const scrub = this.q<HTMLInputElement>("[data-scrub]");
    if (scrub) {
      scrub.value = String(this.t);
      scrub.setAttribute("aria-valuetext", `Step ${this.t} of ${this.maxLen}`);
    }
    const clock = this.q<HTMLElement>("[data-clock]");
    if (clock) clock.textContent = `${this.t} / ${this.maxLen}`;
    this.playLabel();
    this.writeUrl();
  }

  private renderRoutes(): void {
    const colored = this.sel.task === "colored";
    const inUse = new Map<string, PlanEvent | null>();
    for (const m of ROUTE_METHODS) {
      const strip = this.q<HTMLElement>(`[data-route-for="${m}"]`);
      if (!strip) continue;
      const r = this.replays.get(m);
      const trace = this.entry?.traces?.[m];
      const run = strip.querySelector<HTMLElement>("[data-run]");
      if (run) run.textContent = this.entry?.runs[m] ?? "";
      const desc = strip.querySelector<HTMLElement>("[data-desc]");
      const stops = strip.querySelector<HTMLElement>("[data-stops]");
      const meta = strip.querySelector<HTMLElement>("[data-route-meta]");
      if (!r || !desc || !stops || !meta) {
        if (desc) desc.textContent = "–";
        stops?.replaceChildren();
        if (meta) meta.textContent = "No run of this method on this task yet.";
        continue;
      }
      const view = routeAt(r.state, colored, trace);
      inUse.set(m, view.event);
      desc.textContent = view.desc;
      const items: HTMLLIElement[] = [];
      if (!view.plan) {
        const li = document.createElement("li");
        li.className = "stop is-none";
        li.textContent = "No recorded plan for this situation";
        items.push(li);
      } else {
        view.plan.forEach((step, i) => {
          const li = document.createElement("li");
          const state = view.current === -1 || i < view.current ? "is-done" : i === view.current ? "is-now" : "is-next";
          li.className = `stop ${state}`;
          const sr = document.createElement("span");
          sr.className = "vh";
          sr.textContent = state === "is-done" ? "done: " : state === "is-now" ? "current step: " : "to come: ";
          li.append(sr, step);
          if (state === "is-now") li.setAttribute("aria-current", "step");
          items.push(li);
        });
      }
      stops.replaceChildren(...items);
      meta.textContent =
        view.p === null
          ? "The teacher never planned for this situation during training."
          : `${Math.round(view.p * 100)}% of the teacher's samples chose this plan · ${view.options} distinct plan${view.options === 1 ? "" : "s"}${view.memoryVersion ? ` · memory version ${view.memoryVersion}` : ""}`;
      const lessons = strip.querySelector<HTMLElement>("[data-lessons]");
      if (lessons) {
        // The lessons that were in the prompt when this plan was made; with no plan for the
        // situation, the last memory recorded in training.
        const last = trace?.reflections[trace.reflections.length - 1];
        const memory = view.event ? memoryAt(trace, view.memoryVersion) : (last?.memory ?? []);
        const note = strip.querySelector<HTMLElement>("[data-lessons-note]");
        if (note)
          note.textContent = !view.event
            ? "No plan for this situation: the last memory recorded in training."
            : view.memoryVersion
              ? `Memory version ${view.memoryVersion}, the one in the prompt when this plan was made.`
              : "This plan was made before the first lesson was stored.";
        if (memory.length === 0) {
          const li = document.createElement("li");
          li.className = "empty";
          li.textContent = view.event ? "No lessons in memory yet." : "No lessons were recorded for this run.";
          lessons.replaceChildren(li);
        } else
          lessons.replaceChildren(
            ...memory.map((text) => {
              const li = document.createElement("li");
              const span = document.createElement("span");
              span.textContent = text;
              li.append(span);
              return li;
            }),
          );
      }
    }
    this.log?.sync(inUse);
  }

  /** Point the training log at the current task's traces, drawn over the teacher's half of its budget. */
  private logTask(): void {
    if (!this.log) return;
    const option = this.q<HTMLOptionElement>(`[data-task-select] option[value="${CSS.escape(this.sel.task)}"]`);
    const traces = this.entry?.traces;
    let budget = Number(option?.dataset["budget"]);
    if (!Number.isFinite(budget) || budget <= 0) {
      // Without the summary's budget, span the recorded events: they all fall in the first half.
      const steps = Object.values(traces ?? {}).flatMap((t) => [
        ...Object.values(t.plans).flatMap((evs) => evs.map((e) => e.step)),
        ...t.reflections.map((r) => r.step),
      ]);
      budget = 2 * Math.ceil(Math.max(1, ...steps) / 250_000) * 250_000;
    }
    this.log.setTask(traces, budget, ROUTE_METHODS);
  }

  private writeUrl(): void {
    if (!this.urlFollows) return;
    if (this.urlTimer !== null) window.clearTimeout(this.urlTimer);
    this.urlTimer = window.setTimeout(() => {
      const q = new URLSearchParams(location.search);
      q.set("task", this.sel.task);
      q.set("layout", String(this.sel.layout + 1));
      q.set("policy", this.sel.mode);
      q.set("step", String(this.t));
      history.replaceState(history.state, "", `${location.pathname}?${q.toString()}${location.hash}`);
    }, 250);
  }
}
