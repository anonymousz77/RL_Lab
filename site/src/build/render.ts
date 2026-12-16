// Static HTML/SVG for every figure and table, rendered at build time from committed results.
// The browser only adds interaction on top; with JavaScript off the page still reads fully.
import {
  ABLATION_CHANGES,
  DEFAULT_SELECTED,
  METHODS,
  METHOD_BY_ID,
  TASKS,
  TASK_BY_ID,
  type MethodLine,
} from "../methods.ts";
import { type CurvePayload, fmtSteps, NARROW, scales, spreadLabels, WIDE } from "../chart.ts";
import type { AblationRow, CostCell, Curve, FinalCell, Interval, Summary } from "./data.ts";
import { finalCell } from "./data.ts";

const ESC: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

export function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ESC[c] ?? c);
}

export function f2(x: number | null | undefined): string {
  return x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(2);
}

function num(x: number | null | undefined, digits: number): string {
  return x === null || x === undefined ? "–" : x.toFixed(digits);
}

export function bullet(id: string): string {
  return `<span class="bullet" data-line="${esc(id)}" aria-hidden="true"></span>`;
}

function methodName(m: MethodLine): string {
  return `${bullet(m.id)}<span>${esc(m.label)}</span>`;
}

/** A point with its 95% interval on a shared 0..1 scale, drawn as a timetable bar. */
function intervalGlyph(c: Interval, id: string): string {
  if (c.iqm === null) return "";
  const x = (v: number | null): string => (100 * Math.min(1, Math.max(0, v ?? 0))).toFixed(1);
  return (
    `<svg class="iv" viewBox="-4 0 108 12" preserveAspectRatio="none" aria-hidden="true" data-line="${esc(id)}">` +
    `<path d="M0 6H100" class="iv-axis"/>` +
    `<path d="M${x(c.lo)} 6H${x(c.hi)}" class="iv-ci"/>` +
    `<path d="M${x(c.iqm)} 1V11" class="iv-pt"/></svg>`
  );
}

function ciText(c: Interval | undefined): string {
  if (!c || c.iqm === null) return `<span class="na">no runs yet</span>`;
  return `<span class="v">${f2(c.iqm)}</span> <span class="ci">[${f2(c.lo)}, ${f2(c.hi)}]</span>`;
}

function methodsPresent(s: Summary): MethodLine[] {
  const ids = new Set(s.methods.map((m) => m.id));
  return METHODS.filter((m) => ids.has(m.id));
}

function tasksPresent(s: Summary): Array<(typeof TASKS)[number]> {
  const ids = new Set(s.envs.map((e) => e.id));
  return TASKS.filter((t) => ids.has(t.id));
}

function tasksCovered(s: Summary, method: string): number {
  return s.final.filter((c) => c.method === method && c.env !== "all").length;
}

// ---------------------------------------------------------------------------------------------
// Arrival table (first viewport)

export function arrivals(s: Summary): string {
  const rows = methodsPresent(s)
    .map((m) => ({ m, c: finalCell(s, m.id, "all") }))
    .filter((r): r is { m: MethodLine; c: FinalCell } => r.c !== undefined)
    .sort((a, b) => (b.c.iqm ?? -1) - (a.c.iqm ?? -1));
  const total = TASKS.length;
  const body = rows
    .map(({ m, c }) => {
      const covered = tasksCovered(s, m.id);
      const partial =
        covered < total ? ` <span class="partial">${covered} of ${total} tasks</span>` : "";
      return (
        `<tr data-line="${m.id}"><th scope="row">${methodName(m)}${partial}</th>` +
        `<td class="r v">${f2(c.iqm)}</td><td class="r ci">${f2(c.lo)}–${f2(c.hi)}</td>` +
        `<td class="glyph">${intervalGlyph(c, m.id)}</td></tr>`
      );
    })
    .join("");
  return (
    `<table class="arrivals"><caption>Final success with the teacher switched off, ` +
    `actions sampled from the policy, all tasks pooled</caption><thead><tr><th scope="col">Method</th>` +
    `<th scope="col" class="r">IQM</th><th scope="col" class="r">95% CI</th>` +
    `<th scope="col" class="glyph"><span class="scale" aria-hidden="true"><span>0</span><span>0.5</span><span>1</span></span>` +
    `<span class="vh">Interval on a 0 to 1 scale</span></th></tr></thead><tbody>${body}</tbody></table>`
  );
}

// ---------------------------------------------------------------------------------------------
// Results tables

function scroller(label: string, inner: string): string {
  return `<div class="scroller" role="region" aria-label="${esc(label)}" tabindex="0">${inner}</div>`;
}

export function finalTable(s: Summary): string {
  const tasks = tasksPresent(s);
  const seeds = s.meta.seeds.length;
  const head =
    `<tr><th scope="col">Method</th>` +
    tasks.map((t) => `<th scope="col" class="r">${esc(t.label)}</th>`).join("") +
    `<th scope="col" class="r">All tasks</th><th scope="col" class="r">All tasks, greedy</th></tr>`;
  const body = methodsPresent(s)
    .map((m) => {
      const cells = tasks
        .map((t) => {
          const c = finalCell(s, m.id, t.id);
          const n = c && c.n !== seeds ? ` <span class="n">n=${c.n}</span>` : "";
          return `<td class="r">${ciText(c)}${n}</td>`;
        })
        .join("");
      const all = finalCell(s, m.id, "all");
      return (
        `<tr data-line="${m.id}"><th scope="row">${methodName(m)}</th>${cells}` +
        `<td class="r strong">${ciText(all)}</td><td class="r">${ciText(all?.greedy)}</td></tr>`
      );
    })
    .join("");
  return scroller(
    "Final success table",
    `<table class="results"><caption>Final success with the teacher off, actions sampled from the policy: ` +
      `interquartile mean over ${seeds} seeds per cell, 256 evaluation episodes per run, ` +
      `[95% stratified bootstrap CI]. “All tasks” pools the tasks with the bootstrap stratified by task; ` +
      `“All tasks, greedy” plays the same episodes with the most likely action instead.</caption>` +
      `<thead>${head}</thead><tbody>${body}</tbody></table>`,
  );
}

export function efficiencyTable(s: Summary, threshold: number): string {
  const tasks = tasksPresent(s);
  const pct = Math.round(threshold * 100);
  const head =
    `<tr><th scope="col">Method</th>` +
    tasks.map((t) => `<th scope="col" class="r">${esc(t.label)}</th>`).join("") +
    `</tr>`;
  const body = methodsPresent(s)
    .map((m) => {
      const cells = tasks
        .map((t) => {
          const c = s.efficiency.find(
            (e) => e.method === m.id && e.env === t.id && Math.abs(e.threshold - threshold) < 1e-9,
          );
          if (!c) return `<td class="r"><span class="na">–</span></td>`;
          const reached = `<span class="ci">${c.reached}/${c.n}</span>`;
          return c.median_steps === null
            ? `<td class="r"><span class="na">not reached</span> ${reached}</td>`
            : `<td class="r"><span class="v">${fmtSteps(c.median_steps)}</span> ${reached}</td>`;
        })
        .join("");
      return `<tr data-line="${m.id}"><th scope="row">${methodName(m)}</th>${cells}</tr>`;
    })
    .join("");
  return scroller(
    `Steps to ${pct} percent success`,
    `<table class="results"><caption>Environment steps until teacher-off evaluation success, actions sampled, first reaches ${pct}%: ` +
      `median over the seeds that reached it (seeds reached / seeds run).</caption>` +
      `<thead>${head}</thead><tbody>${body}</tbody></table>`,
  );
}

function costRow(c: CostCell): string {
  const m = METHOD_BY_ID.get(c.method);
  const t = TASK_BY_ID.get(c.env);
  if (!m || !t) return "";
  return (
    `<tr data-line="${m.id}"><th scope="row">${methodName(m)}</th><td>${esc(t.label)}</td>` +
    `<td class="r">${num(c.llm_calls_per_1k, 3)}</td><td class="r">${num(c.backend_calls_per_1k, 3)}</td>` +
    `<td class="r">${num(c.tokens_per_1k, 1)}</td><td class="r">${c.cache_hit_rate === null ? "–" : `${Math.round(100 * c.cache_hit_rate)}%`}</td>` +
    `<td class="r">${num(c.latency_p50_s, 2)}</td><td class="r">${num(c.latency_p95_s, 2)}</td>` +
    `<td class="r">${num(c.fallbacks, 1)}</td></tr>`
  );
}

export function costTable(s: Summary): string {
  const rows = s.cost
    .filter((c) => c.llm_calls_per_1k !== null)
    .sort(
      (a, b) =>
        METHODS.findIndex((m) => m.id === a.method) - METHODS.findIndex((m) => m.id === b.method) ||
        TASKS.findIndex((t) => t.id === a.env) - TASKS.findIndex((t) => t.id === b.env),
    )
    .map(costRow)
    .join("");
  return scroller(
    "LLM cost table",
    `<table class="results cost"><caption>LLM use per run, mean over seeds. Requests count every planner and reflector ` +
      `query; backend calls are the ones the shared cache could not answer, and only those are billed in tokens. ` +
      `The cache outlives a run, so a run whose situations were all planned before makes no backend calls and has ` +
      `no latency to report (–).</caption>` +
      `<thead><tr><th scope="col">Method</th><th scope="col">Task</th><th scope="col" class="r">Requests / 1k steps</th>` +
      `<th scope="col" class="r">Backend calls / 1k steps</th><th scope="col" class="r">Billed tokens / 1k steps</th>` +
      `<th scope="col" class="r">Cache hits</th><th scope="col" class="r">Latency p50 (s)</th>` +
      `<th scope="col" class="r">Latency p95 (s)</th><th scope="col" class="r">Fallbacks / run</th>` +
      `</tr></thead><tbody>${rows}</tbody></table>`,
  );
}

export function wallClockTable(s: Summary): string {
  const tasks = tasksPresent(s);
  const body = methodsPresent(s)
    .map((m) => {
      const cells = tasks
        .map((t) => {
          const c = s.cost.find((x) => x.method === m.id && x.env === t.id);
          return `<td class="r">${num(c?.wall_min, 1)}</td>`;
        })
        .join("");
      return `<tr data-line="${m.id}"><th scope="row">${methodName(m)}</th>${cells}</tr>`;
    })
    .join("");
  return scroller(
    "Wall-clock table",
    `<table class="results"><caption>Mean wall-clock minutes per run. Runs shared one laptop GPU with up to four ` +
      `other runs and the language model, so these are indicative, not controlled timings.</caption><thead><tr><th scope="col">Method</th>` +
      tasks.map((t) => `<th scope="col" class="r">${esc(t.label)}</th>`).join("") +
      `</tr></thead><tbody>${body}</tbody></table>`,
  );
}

// ---------------------------------------------------------------------------------------------
// Ablations: point and 95% interval per variant, with the unablated reference as a rule.

function ablationName(r: AblationRow): string {
  const m = METHOD_BY_ID.get(r.method);
  return `${m ? m.label : r.method}${r.tag === "reference" ? "" : ` · ${r.tag}`}`;
}

export function ablations(s: Summary): string {
  const order = ["teacher_llm", "teacher_llm_reflexion"];
  const rows = [...s.ablations].sort(
    (a, b) =>
      order.indexOf(a.method) - order.indexOf(b.method) ||
      (a.tag === "reference" ? -1 : b.tag === "reference" ? 1 : a.tag.localeCompare(b.tag)),
  );
  if (rows.length === 0)
    return `<p class="pending">The ablation sweep has not finished; its table appears here when it does.</p>`;
  const W = 720;
  const L = 300;
  const R = 28;
  const rowH = 30;
  const top = 34;
  const H = top + rows.length * rowH + 30;
  const x = (v: number): number => L + v * (W - L - R);
  const parts: string[] = [];
  parts.push(
    `<svg class="dots" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="abl-title abl-desc">`,
    `<title id="abl-title">Ablations on ColoredDoorKey</title>`,
    `<desc id="abl-desc">Final teacher-off success with actions sampled, interquartile mean with 95% interval, per ablation; ` +
      `the vertical rules mark each method's unablated reference. The same numbers are in the table below.</desc>`,
  );
  for (const v of [0, 0.25, 0.5, 0.75, 1])
    parts.push(
      `<path d="M${x(v)} ${top - 8}V${H - 26}" class="c-grid"/>`,
      `<text x="${x(v)}" y="${H - 8}" class="c-tick" text-anchor="middle">${v === 0 || v === 1 ? v.toFixed(0) : v.toFixed(2)}</text>`,
    );
  parts.push(`<text x="${L}" y="16" class="c-axis">Final success, teacher off, sampled</text>`);
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    const ref = rows.find((q) => q.method === r.method && q.tag === "reference");
    if (r.tag === "reference" && r.iqm !== null)
      parts.push(
        `<path d="M${x(r.iqm)} ${top - 8}V${H - 26}" class="c-ref" data-line="${r.method}"/>`,
      );
    parts.push(
      `<text x="${L - 14}" y="${y + 4}" class="c-label${r.tag === "reference" ? " c-strong" : ""}" text-anchor="end">${esc(ablationName(r))}</text>`,
    );
    if (r.iqm !== null && r.lo !== null && r.hi !== null) {
      parts.push(
        `<g data-line="${r.method}"><path d="M${x(r.lo)} ${y}H${x(r.hi)}" class="c-whisker"/>` +
          `<circle cx="${x(r.iqm)}" cy="${y}" r="5" class="c-dot${r.tag === "reference" ? " c-dot-ref" : ""}"/></g>`,
      );
    }
    void ref;
  });
  parts.push("</svg>");
  const body = rows
    .map(
      (r) =>
        `<tr data-line="${r.method}"><th scope="row">${bullet(r.method)}<span>${esc(ablationName(r))}</span></th>` +
        `<td>${esc(ABLATION_CHANGES[r.tag] ?? r.tag)}</td><td class="r">${r.n}</td><td class="r">${ciText(r)}</td>` +
        `<td class="r">${num(r.llm_calls_per_1k, 3)}</td><td class="r">${num(r.backend_calls_per_1k, 3)}</td>` +
        `<td class="r">${num(r.wall_min, 1)}</td></tr>`,
    )
    .join("");
  const table = scroller(
    "Ablation table",
    `<table class="results"><caption>Ablations on ColoredDoorKey: final teacher-off success, actions sampled, IQM [95% CI]. ` +
      `Reference rows are the main-sweep runs of the same method and task.</caption>` +
      `<thead><tr><th scope="col">Variant</th><th scope="col">What changes</th><th scope="col" class="r">Seeds</th>` +
      `<th scope="col" class="r">Final success</th><th scope="col" class="r">Requests / 1k steps</th>` +
      `<th scope="col" class="r">Backend calls / 1k steps</th><th scope="col" class="r">Wall-clock (min)</th></tr></thead>` +
      `<tbody>${body}</tbody></table>`,
  );
  return `<figure class="figure">${parts.join("")}</figure>${table}`;
}

// ---------------------------------------------------------------------------------------------
// Learning curves

export { fmtSteps };

export function curvePayloads(curves: Curve[], budgets: ReadonlyMap<string, number>): CurvePayload[] {
  return TASKS.map((t) => {
    const mine = curves.filter((c) => c.env === t.id);
    // The axis spans the configured training budget, so the distillation band (its first half)
    // and the ticks fall where the schedule put them. The last update can overshoot the budget
    // by under one rollout; those points are clamped to the axis end.
    const last = Math.max(1, ...mine.map((c) => c.steps[c.steps.length - 1] ?? 0));
    const xmax = budgets.get(t.id) ?? Math.round(last / 250_000) * 250_000;
    const series: CurvePayload["series"] = {};
    for (const c of mine)
      series[c.method] = {
        steps: c.steps,
        iqm: c.iqm,
        lo: c.lo,
        hi: c.hi,
        seeds: c.seeds,
      };
    return { task: t.id, xmax, series };
  }).filter((p) => Object.keys(p.series).length > 0);
}

function curveSvg(p: CurvePayload, g: typeof WIDE): string {
  const scale = scales(g, p.xmax);
  const x = (v: number): number => scale.x(Math.min(v, p.xmax));
  const y = scale.y;
  const id = `${p.task}-${g.narrow ? "n" : "w"}`;
  const half = p.xmax / 2;
  const task = TASK_BY_ID.get(p.task);
  const bottom = g.h - g.mb;
  const parts: string[] = [];
  parts.push(
    `<svg class="curves ${g.narrow ? "is-narrow" : "is-wide"}" viewBox="0 0 ${g.w} ${g.h}" role="img" ` +
      `aria-label="Learning curves on ${esc(task?.label ?? p.task)}: teacher-off success with actions sampled against environment steps; values are in the table below">`,
    `<defs><pattern id="hatch-${id}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">` +
      `<path d="M0 0V6" class="c-hatch"/></pattern></defs>`,
  );
  // Training phases (teacher methods): distillation over the first half, teacher off after.
  parts.push(
    `<rect x="${x(0)}" y="${g.mt}" width="${x(half) - x(0)}" height="${bottom - g.mt}" fill="url(#hatch-${id})" class="c-phase"/>`,
    `<path d="M${x(half)} ${g.mt - 22}V${bottom}" class="c-phase-rule"/>`,
    `<text x="${x(0) + 6}" y="${g.mt - 10}" class="c-phase-label">${g.narrow ? "λ 1 → 0" : "Distillation: λ falls 1 → 0"}</text>`,
    `<text x="${x(half) + 6}" y="${g.mt - 10}" class="c-phase-label">Teacher off</text>`,
  );
  // Grid and axes.
  for (const v of [0, 0.25, 0.5, 0.75, 1])
    parts.push(
      `<path d="M${g.ml} ${y(v)}H${g.w - g.mr}" class="${v === 0 ? "c-base" : "c-grid"}"/>`,
      `<text x="${g.ml - 8}" y="${y(v) + 4}" class="c-tick" text-anchor="end">${v === 0 || v === 1 ? v.toFixed(0) : v.toFixed(2)}</text>`,
    );
  const ticks = g.narrow ? [0, half, p.xmax] : [0, p.xmax / 4, half, (3 * p.xmax) / 4, p.xmax];
  for (const v of ticks)
    parts.push(
      `<text x="${x(v)}" y="${bottom + 18}" class="c-tick" text-anchor="middle">${v === 0 ? "0" : fmtSteps(v)}</text>`,
    );
  parts.push(
    `<text x="${g.w - g.mr}" y="${g.h - 4}" class="c-axis" text-anchor="end">Environment steps</text>`,
  );
  // Series: every method present, the default selection struck forward.
  const present = METHODS.filter((m) => p.series[m.id]);
  const drawOrder = [...present].reverse();
  for (const m of drawOrder) {
    const s = p.series[m.id];
    if (!s) continue;
    const line = s.steps.map((st, i) => `${i ? "L" : "M"}${x(st).toFixed(1)} ${y(s.iqm[i] ?? 0).toFixed(1)}`).join("");
    const upper = s.steps.map((st, i) => `${i ? "L" : "M"}${x(st).toFixed(1)} ${y(s.hi[i] ?? 0).toFixed(1)}`).join("");
    const lower = s.steps
      .map((st, i) => `L${x(st).toFixed(1)} ${y(s.lo[i] ?? 0).toFixed(1)}`)
      .reverse()
      .join("");
    const on = DEFAULT_SELECTED.includes(m.id) ? " is-on" : "";
    parts.push(
      `<g class="series${on}" data-series="${m.id}" data-line="${m.id}">` +
        `<path d="${upper}${lower}Z" class="c-band"/><path d="${line}" class="c-line"/></g>`,
    );
  }
  // End labels (wide only): text in ink, a short colour lead-in carries identity.
  if (!g.narrow) {
    const sel = present.filter((m) => DEFAULT_SELECTED.includes(m.id));
    const ends = present.map((m) => {
      const s = p.series[m.id];
      return y(s?.iqm[s.iqm.length - 1] ?? 0);
    });
    const selIdx = present.map((m, i) => (sel.includes(m) ? i : -1)).filter((i) => i >= 0);
    const spread = spreadLabels(
      selIdx.map((i) => ends[i] ?? 0),
      16,
      g.mt + 6,
      bottom - 4,
    );
    present.forEach((m, i) => {
      const s = p.series[m.id];
      if (!s) return;
      const lastX = x(s.steps[s.steps.length - 1] ?? 0);
      const k = selIdx.indexOf(i);
      const ly = k >= 0 ? (spread[k] ?? ends[i] ?? 0) : (ends[i] ?? 0);
      const on = k >= 0 ? " is-on" : "";
      parts.push(
        `<g class="end-label${on}" data-series="${m.id}" data-line="${m.id}" data-y="${(ends[i] ?? 0).toFixed(1)}" transform="translate(${(lastX + 8).toFixed(1)} ${ly.toFixed(1)})">` +
          `<path d="M0 0H12" class="c-lead"/><text x="17" y="4" class="c-end">${esc(m.short)}</text></g>`,
      );
    });
  }
  parts.push(
    `<path d="M0 ${g.mt}V${bottom}" class="c-cross" data-cross transform="translate(-100 0)"/>`,
    `<rect x="${g.ml}" y="${g.mt}" width="${g.w - g.ml - g.mr}" height="${bottom - g.mt}" class="c-hit" data-hit/>`,
    "</svg>",
  );
  return parts.join("");
}

function curveTable(p: CurvePayload): string {
  const present = METHODS.filter((m) => p.series[m.id]);
  const marks = Array.from({ length: 10 }, (_, i) => ((i + 1) * p.xmax) / 10);
  const rows = marks
    .map((target) => {
      const cells = present
        .map((m) => {
          const s = p.series[m.id];
          if (!s) return `<td class="r">–</td>`;
          let best = -1;
          for (let i = 0; i < s.steps.length; i++) if ((s.steps[i] ?? Infinity) <= target) best = i;
          if (best < 0) return `<td class="r">–</td>`;
          return `<td class="r"><span class="v">${f2(s.iqm[best])}</span> <span class="ci">[${f2(s.lo[best])}, ${f2(s.hi[best])}]</span></td>`;
        })
        .join("");
      return `<tr><th scope="row" class="r">${fmtSteps(target)}</th>${cells}</tr>`;
    })
    .join("");
  return (
    `<details class="as-table"><summary>Read these curves as a table</summary>` +
    scroller(
      `Learning curve values for ${TASK_BY_ID.get(p.task)?.label ?? p.task}`,
      `<table class="results"><caption>Teacher-off success, actions sampled, IQM [95% CI] over seeds, at the last evaluation on or before each step count.</caption>` +
        `<thead><tr><th scope="col" class="r">Steps</th>${present.map((m) => `<th scope="col" class="r">${methodName(m)}</th>`).join("")}</tr></thead>` +
        `<tbody>${rows}</tbody></table>`,
    ) +
    `</details>`
  );
}

export function curvesFigure(curves: Curve[], budgets: ReadonlyMap<string, number>): string {
  const payloads = curvePayloads(curves, budgets);
  if (payloads.length === 0) return `<p class="pending">No finished runs yet.</p>`;
  const first = payloads[0]?.task;
  const tabs = payloads
    .map((p) => {
      const t = TASK_BY_ID.get(p.task);
      const sel = p.task === first;
      return `<button type="button" role="tab" id="tab-${p.task}" aria-controls="panel-${p.task}" aria-selected="${sel}" tabindex="${sel ? 0 : -1}" data-task="${p.task}">${esc(t?.short ?? p.task)}</button>`;
    })
    .join("");
  const present = METHODS.filter((m) => payloads.some((p) => p.series[m.id]));
  const legend = present
    .map(
      (m) =>
        `<button type="button" class="chip" data-series="${m.id}" data-line="${m.id}" aria-pressed="${DEFAULT_SELECTED.includes(m.id)}" title="${esc(m.about)}">${bullet(m.id)}${esc(m.label)}</button>`,
    )
    .join("");
  const panels = payloads
    .map((p) => {
      const t = TASK_BY_ID.get(p.task);
      const seeds = Math.max(...Object.values(p.series).map((s) => s.seeds));
      return (
        `<div role="tabpanel" id="panel-${p.task}" aria-labelledby="tab-${p.task}" class="curve-panel" data-task="${p.task}"${p.task === first ? "" : " hidden"}>` +
        `<p class="panel-note">${esc(t?.about ?? "")}. Up to ${seeds} seeds per method; bands are 95% bootstrap intervals of the IQM.</p>` +
        `<div class="plot" tabindex="0" role="group" aria-label="Interactive curves for ${esc(t?.label ?? p.task)}. Arrow keys move the read-out.">` +
        curveSvg(p, WIDE) +
        curveSvg(p, NARROW) +
        `<div class="readout" aria-hidden="true" hidden></div></div>` +
        curveTable(p) +
        `</div>`
      );
    })
    .join("");
  const json = JSON.stringify(payloads).replace(/</g, "\\u003c");
  return (
    `<div class="curves-fig" data-curves>` +
    `<div class="fig-controls"><div role="tablist" aria-label="Task" class="tabs">${tabs}</div>` +
    `<div class="legend" role="group" aria-label="Methods drawn in colour">${legend}</div></div>` +
    `<p class="phase-key"><span class="phase-swatch" aria-hidden="true"></span>Hatched: <a href="#phase-distillation">distillation window</a>, ` +
    `where λ falls from 1 to 0 for the teacher methods. Right of the rule: <a href="#phase-teacher-off">teacher off</a> for every method.</p>` +
    `${panels}<p class="vh" aria-live="polite" data-announce></p>` +
    `<script type="application/json" id="curves-data">${json}</script></div>`
  );
}

// ---------------------------------------------------------------------------------------------
// Method line map: three lines (teacher, student, Reflexion) with interchanges.

interface Station {
  id: string;
  name: string;
  detail: string;
}

export const TEACHER_LINE: Station[] = [
  { id: "obs", name: "Observation", detail: "The student's 3×3 view, accumulated into a map of every cell seen so far." },
  { id: "sym", name: "Symbolic state", detail: "Agent pose, the keys and doors seen with their colours, and what the agent holds." },
  { id: "txt", name: "Situation text", detail: "One line in LLM4Teach's format: “Agent sees <key>, <door>, holds <nothing>.”" },
  { id: "llm", name: "LLM planner", detail: "Qwen2.5 7B samples 4 plans at temperature 0.7; answers are cached per situation." },
  { id: "chk", name: "Plan check", detail: "A grammar admits only go to, pick up, open, drop and explore on objects that exist; bad answers are re-asked." },
  { id: "opt", name: "Option policies", detail: "Each plan step is a scripted skill: shortest path to the object, then the action." },
  { id: "pit", name: "Teacher policy", detail: "π_T mixes the plans' next actions by sample share, softened with ε = 0.01." },
];

export const STUDENT_LINE: Station[] = [
  { id: "env", name: "Environment", detail: "Sparse reward: 1 − 0.9·t/T for opening the door, 0 otherwise." },
  { id: "roll", name: "Rollouts", detail: "16 environments × 128 steps = 2,048 steps per update." },
  { id: "gae", name: "Advantages", detail: "GAE with γ = 0.99 and λ = 0.95." },
  { id: "loss", name: "PPO + distillation", detail: "Clipped PPO loss plus λ(t)·KL(π_T ‖ π_θ); λ falls 1 → 0 over the first half." },
  { id: "pi", name: "Student policy", detail: "π_θ, a small convolutional actor-critic; evaluated with the teacher off." },
];

export const REFLEXION_LINE: Station[] = [
  { id: "fail", name: "Failed episode", detail: "Every 5 updates, the latest episode that timed out or hit lava (at most 60 reflections)." },
  { id: "sum", name: "Summary", detail: "The situations it passed through, the teacher's plan in each, and pick-ups, drops and failed door attempts." },
  { id: "refl", name: "Reflector", detail: "The same LLM writes one lesson of at most 30 words." },
  { id: "mem", name: "Lesson memory", detail: "The 4 most recent distinct lessons (near-duplicates merged), added to the planner prompt." },
];

/** Sets the policy symbols π_T and π_θ written in station details with real subscripts. */
function subscripts(html: string): string {
  return html.replace(/π_(T|θ)/g, "π<sub>$1</sub>");
}

function routeList(line: "teacher" | "student" | "reflexion", title: string, stations: Station[]): string {
  return (
    `<div class="route-list" data-route="${line}"><h3>${esc(title)}</h3><ol>` +
    stations.map((s) => `<li><strong>${esc(s.name)}</strong> <span>${subscripts(esc(s.detail))}</span></li>`).join("") +
    `</ol></div>`
  );
}

export function methodMap(): string {
  const W = 1080;
  const H = 420;
  const yT = 90;
  const yR = 226;
  const yS = 350;
  // Station x positions. The teacher line turns down into "PPO + distillation" (tx[6] = sx[3]);
  // the Reflexion branch leaves Rollouts at 45 degrees and rejoins at the planner (rx[3] = tx[3]).
  const tx = [300, 410, 530, 660, 760, 850, 940] as const;
  const sx = [60, 300, 600, 940, 1010] as const;
  const rx = [480, 550, 610, 660] as const;
  const bend = sx[1] + (yS - yR);
  type Place = "above" | "below" | "below-left" | "right";
  // Label placement per station, chosen so no label meets a line or another label.
  const TEACHER_PLACE: Record<string, Place> = {
    obs: "above",
    sym: "below",
    txt: "above",
    llm: "above",
    chk: "below",
    opt: "above",
    pit: "right",
  };
  const STUDENT_PLACE: Record<string, Place> = {
    env: "below",
    roll: "below",
    gae: "below",
    loss: "below-left",
    pi: "above",
  };
  const REFLEXION_PLACE: Record<string, Place> = { fail: "above", sum: "below", refl: "above", mem: "right" };
  const st: string[] = [];
  const label = (x: number, y: number, text: string, place: Place): string => {
    const [lx, ly, anchor] =
      place === "above"
        ? [x, y - 18, "middle"]
        : place === "below"
          ? [x, y + 30, "middle"]
          : place === "below-left"
            ? [x - 16, y + 30, "end"]
            : [x + 16, y + 5, "start"];
    return `<text x="${lx}" y="${ly}" class="m-label" text-anchor="${anchor}">${esc(text)}</text>`;
  };
  // Lines.
  st.push(
    `<path d="M${tx[0]} ${yT}H${tx[6]}V${yS}" class="m-line" data-route="teacher"/>`,
    `<path d="M${sx[0]} ${yS}H${sx[4]}" class="m-line" data-route="student"/>`,
    `<path d="M${sx[1]} ${yS}L${bend} ${yR}H${rx[3]}V${yT}" class="m-line" data-route="reflexion"/>`,
    `<path d="M${sx[1]} ${yS - 12}V${yT + 12}" class="m-transfer"/>`,
    `<path d="M${sx[4]} ${yS + 34}H${sx[0]}V${yS + 8}" class="m-return"/>`,
    `<text x="${(sx[0] + sx[4]) / 2}" y="${yS + 54}" class="m-note" text-anchor="middle">π<tspan class="m-sub" dy="4">θ</tspan><tspan dy="-4"> acts in the environment again after every update</tspan></text>`,
    `<text x="${sx[1] - 10}" y="${(yT + yS) / 2}" class="m-note" text-anchor="middle" transform="rotate(-90 ${sx[1] - 10} ${(yT + yS) / 2})">teacher reads every observation</text>`,
  );
  // Stations.
  const stop = (x: number, y: number, interchange = false): string =>
    interchange
      ? `<rect x="${x - 11}" y="${y - 11}" width="22" height="22" rx="11" class="m-xchg"/>`
      : `<circle cx="${x}" cy="${y}" r="7" class="m-stop"/>`;
  TEACHER_LINE.forEach((s, i) => {
    const x = tx[i] ?? 0;
    st.push(stop(x, yT, s.id === "obs" || s.id === "llm"), label(x, yT, s.name, TEACHER_PLACE[s.id] ?? "above"));
  });
  STUDENT_LINE.forEach((s, i) => {
    const x = sx[i] ?? 0;
    st.push(stop(x, yS, s.id === "roll" || s.id === "loss"), label(x, yS, s.name, STUDENT_PLACE[s.id] ?? "below"));
  });
  REFLEXION_LINE.forEach((s, i) => {
    const x = rx[i] ?? 0;
    st.push(stop(x, yR), label(x, yR, s.name, REFLEXION_PLACE[s.id] ?? "above"));
  });
  // Line names, set like route boards at each line's origin.
  st.push(
    `<text x="${tx[0] - 24}" y="${yT + 5}" class="m-route" text-anchor="end" data-route="teacher">Teacher line</text>`,
    `<text x="${sx[0]}" y="${yS - 22}" class="m-route" text-anchor="start" data-route="student">Student line (PPO)</text>`,
    `<text x="${rx[3] + 16}" y="${yR + 30}" class="m-route" text-anchor="start" data-route="reflexion">Reflexion line</text>`,
  );
  const svg =
    `<svg class="method-map" viewBox="0 0 ${W} ${H}" aria-hidden="true" focusable="false">${st.join("")}</svg>`;
  return (
    `<figure class="figure map-fig">${svg}<figcaption class="vh">The method as a line map; the station guide below describes every stop.</figcaption></figure>` +
    `<div class="route-lists">` +
    routeList("student", "Student line: PPO", STUDENT_LINE) +
    routeList("teacher", "Teacher line: LLM planner", TEACHER_LINE) +
    routeList("reflexion", "Reflexion line", REFLEXION_LINE) +
    `</div>`
  );
}
