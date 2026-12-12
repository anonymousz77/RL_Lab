// The training log: every planner call and every reflection of the recorded runs, placed by
// environment step along the teacher's half of training. It follows the replay: the planner
// call whose plan the student's current situation gets is ringed and read out, unless the
// reader has picked another event. Each lane is one slider over its events, so the whole lane
// is the target and arrow keys step event by event.
import { fmtSteps } from "../chart.ts";
import { METHOD_BY_ID } from "../methods.ts";
import { memoryAt } from "./route.ts";
import type { PlanEvent, Reflection, Trace } from "./types.ts";

type Item =
  | { kind: "plan"; method: string; step: number; desc: string; event: PlanEvent }
  | { kind: "reflection"; method: string; step: number; index: number; r: Reflection };

interface Lane {
  id: string;
  method: string;
  label: string;
  items: Item[];
  el: HTMLElement;
  marks: HTMLElement[];
  index: number;
}

const OUTCOME: Record<string, string> = {
  added: "lesson added",
  duplicate: "near-duplicate of a stored lesson, not added",
  evicted: "lesson added, least recently confirmed one evicted",
  rejected: "reply failed validation, nothing stored",
};

const SOURCE: Record<string, string> = {
  fallback: "No sample gave a valid plan, so the fallback plan was used.",
  mixed: "Some samples gave no valid plan and count as the fallback plan.",
};

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

const steps = (n: number): string => n.toLocaleString("en-US");

/** Stack marks that would touch into rows, so dense moments stay readable. */
export function rows(fracs: number[], gap = 0.008, max = 3): number[] {
  const last: number[] = [];
  return fracs.map((f) => {
    for (let r = 0; r < max; r++) {
      if (last[r] === undefined || f - (last[r] ?? 0) >= gap) {
        last[r] = f;
        return r;
      }
    }
    return max - 1;
  });
}

export class TrainingLog {
  private readonly root: HTMLElement;
  private readonly lanesEl: HTMLElement;
  private readonly detail: HTMLElement;
  private readonly follow: HTMLButtonElement;
  private lanes: Lane[] = [];
  private traces: Record<string, Trace> = {};
  private span = 1;
  /** The event the reader picked; null while the log follows the replay. */
  private pinned: { lane: number; index: number } | null = null;
  /** The method whose call the panel reads while following: the last one the reader picked from. */
  private followMethod: string | null = null;
  private inUse = new Map<string, PlanEvent | null>();
  /** What the detail panel shows, so an unchanged panel is not rewritten (it is a live region). */
  private shownKey = "";

  constructor(root: HTMLElement) {
    this.root = root;
    this.lanesEl = root.querySelector<HTMLElement>("[data-log-lanes]") ?? el("div");
    this.detail = root.querySelector<HTMLElement>("[data-log-detail]") ?? el("div");
    this.follow = root.querySelector<HTMLButtonElement>("[data-log-follow]") ?? el("button");
    this.follow.addEventListener("click", () => {
      this.pinned = null;
      this.paint();
    });
  }

  /** Show the traces of one task; ``budget`` is its training length (the teacher's half is drawn). */
  setTask(traces: Record<string, Trace> | undefined, budget: number, methods: readonly string[]): void {
    this.traces = traces ?? {};
    this.pinned = null;
    this.shownKey = "";
    this.span = Math.max(1, budget / 2);
    const lanes: Omit<Lane, "el" | "marks" | "index">[] = [];
    for (const method of methods) {
      const trace = this.traces[method];
      if (!trace) continue;
      const label = METHOD_BY_ID.get(method)?.label ?? method;
      const plans: Item[] = Object.entries(trace.plans)
        .flatMap(([desc, events]) => events.map((event) => ({ kind: "plan" as const, method, step: event.step, desc, event })))
        .sort((a, b) => a.step - b.step);
      if (plans.length) lanes.push({ id: `${method}-plans`, method, label: `${label}: planner calls`, items: plans });
      const refl: Item[] = trace.reflections.map((r, index) => ({ kind: "reflection" as const, method, step: r.step, index, r }));
      if (refl.length) lanes.push({ id: `${method}-reflections`, method, label: `${label}: reflections`, items: refl });
    }
    this.root.hidden = lanes.length === 0;
    this.lanes = lanes.map((l) => this.buildLane(l));
    this.lanesEl.replaceChildren(...this.lanes.map((l) => l.el.parentElement ?? l.el), this.axis());
    this.paint();
  }

  /** The planner call each method's student would get in its current situation. */
  sync(inUse: Map<string, PlanEvent | null>): void {
    this.inUse = inUse;
    this.paint();
  }

  private axis(): HTMLElement {
    const axis = el("div", "log-axis");
    axis.setAttribute("aria-hidden", "true");
    const spacer = el("span", "log-axis-spacer");
    const track = el("div", "log-axis-track");
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      const t = el("span", "log-tick", f === 1 ? `${fmtSteps(this.span)} · teacher off` : f === 0 ? "0" : fmtSteps(f * this.span));
      t.style.left = `${f * 100}%`;
      if (f === 1) t.classList.add("is-end");
      track.append(t);
    }
    axis.append(spacer, track);
    return axis;
  }

  private buildLane(base: Omit<Lane, "el" | "marks" | "index">): Lane {
    const row = el("div", "log-lane");
    row.dataset["line"] = base.method;
    const name = el("span", "log-lane-name", base.label);
    name.id = `log-${base.id}-name`;
    const track = el("div", "log-track");
    track.tabIndex = 0;
    track.setAttribute("role", "slider");
    track.setAttribute("aria-labelledby", name.id);
    track.setAttribute("aria-valuemin", "1");
    track.setAttribute("aria-valuemax", String(base.items.length));
    track.dataset["logLane"] = base.id;
    const fracs = base.items.map((it) => Math.min(1, it.step / this.span));
    // Reflection dots are stacked where they would overlap; plan ticks stay on one row.
    const stack = base.items[0]?.kind === "reflection" ? rows(fracs, 0.012) : fracs.map(() => 0);
    const marks = base.items.map((it, i) => {
      const m = el("span", `log-mark is-${it.kind}`);
      m.style.left = `${(fracs[i] ?? 0) * 100}%`;
      m.dataset["row"] = String(stack[i] ?? 0);
      if (it.kind === "plan" && it.event.source !== "llm") m.classList.add("is-fallback");
      if (it.kind === "reflection" && (it.r.outcome === "duplicate" || it.r.lesson === null))
        m.classList.add("is-duplicate");
      track.append(m);
      return m;
    });
    row.append(name, track);
    const lane: Lane = { ...base, el: track, marks, index: 0 };
    const laneIdx = () => this.lanes.indexOf(lane);
    const pick = (i: number) => {
      lane.index = Math.max(0, Math.min(base.items.length - 1, i));
      this.pinned = { lane: laneIdx(), index: lane.index };
      this.followMethod = base.method;
      this.paint();
    };
    track.addEventListener("keydown", (e) => {
      const page = Math.max(1, Math.round(base.items.length / 10));
      const cur = this.pinned?.lane === laneIdx() ? this.pinned.index : lane.index;
      const next =
        e.key === "ArrowRight" || e.key === "ArrowUp"
          ? cur + 1
          : e.key === "ArrowLeft" || e.key === "ArrowDown"
            ? cur - 1
            : e.key === "PageUp"
              ? cur + page
              : e.key === "PageDown"
                ? cur - page
                : e.key === "Home"
                  ? 0
                  : e.key === "End"
                    ? base.items.length - 1
                    : null;
      if (next === null) return;
      e.preventDefault();
      pick(next);
    });
    track.addEventListener("pointerdown", (e) => {
      const box = track.getBoundingClientRect();
      const f = (e.clientX - box.left) / Math.max(1, box.width);
      let best = 0;
      fracs.forEach((x, i) => {
        if (Math.abs(x - f) < Math.abs((fracs[best] ?? 0) - f)) best = i;
      });
      pick(best);
    });
    return lane;
  }

  private currentIndex(lane: Lane): number {
    const ev = this.inUse.get(lane.method);
    if (!ev) return -1;
    return lane.items.findIndex((it) => it.kind === "plan" && it.event === ev);
  }

  private paint(): void {
    let shown: { lane: Lane; item: Item; following: boolean } | null = null;
    // While following, read the call of the method last picked from, else of the last lane
    // that has one (Reflexion's, whose calls carry the lessons in the prompt).
    const following = this.pinned
      ? null
      : (this.lanes.find((l) => l.method === this.followMethod && this.currentIndex(l) >= 0) ??
        [...this.lanes].reverse().find((l) => this.currentIndex(l) >= 0) ??
        null);
    this.lanes.forEach((lane, li) => {
      const cur = this.currentIndex(lane);
      if (!(this.pinned && this.pinned.lane === li) && cur >= 0) lane.index = cur;
      lane.marks.forEach((m, i) => {
        m.classList.toggle("is-current", i === cur);
        m.classList.toggle("is-selected", i === lane.index && (this.pinned?.lane === li || i === cur));
      });
      const item = lane.items[lane.index];
      if (item) {
        lane.el.setAttribute("aria-valuenow", String(lane.index + 1));
        lane.el.setAttribute("aria-valuetext", this.valueText(item, lane.index, lane.items.length, lane.index === cur));
      }
      if (this.pinned?.lane === li && item) shown = { lane, item, following: false };
      if (lane === following && item) shown = { lane, item, following: true };
    });
    this.follow.hidden = this.pinned === null;
    this.renderDetail(shown);
  }

  private valueText(it: Item, i: number, n: number, current: boolean): string {
    const at = `${i + 1} of ${n}, at step ${steps(it.step)}`;
    if (it.kind === "plan")
      return `Planner call ${at}${current ? ", in use now" : ""}: ${it.desc}`;
    return `Reflection ${at}: ${it.r.lesson ?? OUTCOME["rejected"]}`;
  }

  private renderDetail(shown: { lane: Lane; item: Item; following: boolean } | null): void {
    const key = shown ? `${shown.lane.id}:${shown.lane.index}:${shown.following}` : "none";
    if (key === this.shownKey) return;
    this.shownKey = key;
    if (!shown) {
      this.detail.replaceChildren(
        el("p", "log-empty", "The student's current situation was never planned for; pick an event to read it."),
      );
      return;
    }
    const { lane, item, following } = shown;
    this.detail.dataset["line"] = lane.method;
    const head = el("p", "log-detail-head");
    const parts: HTMLElement[] = [head];
    if (item.kind === "plan") {
      const ev = item.event;
      head.textContent =
        `${lane.label.replace(/: planner calls$/, "")} · planner call at step ${steps(ev.step)}` +
        (ev.memory_version ? ` · memory version ${ev.memory_version}` : "") +
        (following ? " · the plan the student's current situation gets" : "");
      const sit = el("p", "log-situation");
      sit.append(el("span", "board-label", "Situation"), document.createTextNode(" "), el("code", undefined, item.desc));
      const list = el("ol", "log-plans");
      for (const opt of [...ev.plans].sort((a, b) => b.p - a.p)) {
        const li = el("li");
        const share = el("span", "log-share", `${Math.round(opt.p * 100)}%`);
        li.append(share, el("span", "log-plan", opt.plan.join(" → ")));
        list.append(li);
      }
      parts.push(sit, list);
      const note = SOURCE[ev.source];
      if (note) parts.push(el("p", "log-note", note));
      const memory = memoryAt(this.traces[item.method], ev.memory_version);
      if (memory.length) parts.push(el("p", "log-sub", "Lessons in the planner's prompt for this call"), this.lessons(memory));
    } else {
      const r = item.r;
      head.textContent = `Reflection ${item.index + 1} · update ${r.update} · step ${steps(r.step)} · ${OUTCOME[r.outcome] ?? r.outcome}`;
      parts.push(el("p", "log-sub", "Failed episode, as the reflector read it"), el("pre", "log-summary", r.summary));
      parts.push(el("p", "log-sub", "Lesson"), el("p", "log-lesson", r.lesson ?? "None: the reply did not pass validation."));
      parts.push(el("p", "log-sub", `Memory afterwards (version ${r.memory_version})`), this.lessons(r.memory));
    }
    this.detail.replaceChildren(...parts);
  }

  private lessons(memory: string[]): HTMLElement {
    const ol = el("ol", "log-lessons");
    for (const text of memory) ol.append(el("li", undefined, text));
    return ol;
  }
}
