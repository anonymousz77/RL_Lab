// Learning-curve interaction: task tabs, method selection (ghost lines struck forward, no tween),
// a crosshair read-out for pointer and keyboard, and end labels kept apart.
import { type CurvePayload, fmtSteps, NARROW, scales, spreadLabels, WIDE } from "./chart.ts";
import { METHOD_BY_ID, METHODS } from "./methods.ts";

const f2 = (x: number | undefined): string => (x === undefined ? "–" : x.toFixed(2));

export function initCurves(root: HTMLElement): void {
  const raw = root.querySelector<HTMLScriptElement>("#curves-data")?.textContent;
  if (!raw) return;
  const payloads = JSON.parse(raw) as CurvePayload[];
  const byTask = new Map(payloads.map((p) => [p.task, p]));
  const tabs = Array.from(root.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
  const chips = Array.from(root.querySelectorAll<HTMLButtonElement>(".chip"));
  const announce = root.querySelector<HTMLElement>("[data-announce]");
  const selected = new Set(chips.filter((c) => c.getAttribute("aria-pressed") === "true").map((c) => c.dataset["series"] ?? ""));

  function relabel(panel: HTMLElement, p: CurvePayload): void {
    const svg = panel.querySelector<SVGSVGElement>("svg.is-wide");
    if (!svg) return;
    const labels = Array.from(svg.querySelectorAll<SVGGElement>(".end-label"));
    const on = labels.filter((l) => selected.has(l.dataset["series"] ?? ""));
    const ys = on.map((l) => Number(l.dataset["y"]));
    const spread = spreadLabels(ys, 16, WIDE.mt + 6, WIDE.h - WIDE.mb - 4);
    for (const l of labels) {
      const k = on.indexOf(l);
      const s = p.series[l.dataset["series"] ?? ""];
      if (!s) continue;
      const x = scales(WIDE, p.xmax).x(Math.min(p.xmax, s.steps[s.steps.length - 1] ?? 0)) + 8;
      const y = k >= 0 ? (spread[k] ?? 0) : Number(l.dataset["y"]);
      l.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)})`);
      l.classList.toggle("is-on", k >= 0);
    }
  }

  function applySelection(): void {
    for (const g of root.querySelectorAll<SVGGElement>(".series"))
      g.classList.toggle("is-on", selected.has(g.dataset["series"] ?? ""));
    for (const panel of root.querySelectorAll<HTMLElement>(".curve-panel")) {
      const p = byTask.get(panel.dataset["task"] ?? "");
      if (p) relabel(panel, p);
    }
  }

  for (const chip of chips) {
    const id = chip.dataset["series"] ?? "";
    chip.addEventListener("click", () => {
      if (selected.has(id)) selected.delete(id);
      else selected.add(id);
      chip.setAttribute("aria-pressed", String(selected.has(id)));
      applySelection();
    });
    const hot = (on: boolean): void => {
      for (const g of root.querySelectorAll<SVGGElement>(`.series[data-series="${id}"]`)) g.classList.toggle("is-hot", on);
    };
    chip.addEventListener("pointerenter", () => hot(true));
    chip.addEventListener("pointerleave", () => hot(false));
    chip.addEventListener("focus", () => hot(true));
    chip.addEventListener("blur", () => hot(false));
  }

  function selectTab(tab: HTMLButtonElement, focus: boolean): void {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      const panel = root.querySelector<HTMLElement>(`#${t.getAttribute("aria-controls") ?? ""}`);
      if (panel) panel.hidden = !on;
    }
    if (focus) tab.focus();
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => selectTab(tab, false));
    tab.addEventListener("keydown", (e) => {
      const n = tabs.length;
      const next =
        e.key === "ArrowRight" ? tabs[(i + 1) % n] : e.key === "ArrowLeft" ? tabs[(i - 1 + n) % n] : e.key === "Home" ? tabs[0] : e.key === "End" ? tabs[n - 1] : undefined;
      if (next) {
        e.preventDefault();
        selectTab(next, true);
      }
    });
  });

  for (const panel of root.querySelectorAll<HTMLElement>(".curve-panel")) {
    const p = byTask.get(panel.dataset["task"] ?? "");
    const plot = panel.querySelector<HTMLElement>(".plot");
    const readout = panel.querySelector<HTMLElement>(".readout");
    if (!p || !plot || !readout) continue;
    const longest = Object.values(p.series).reduce((a, b) => (b.steps.length > a.steps.length ? b : a));
    const steps = longest.steps;
    let index = -1;

    const visibleSvg = (): SVGSVGElement | null =>
      Array.from(plot.querySelectorAll<SVGSVGElement>("svg.curves")).find((s) => s.getBoundingClientRect().width > 0) ?? null;

    function show(i: number, announceIt: boolean): void {
      index = Math.max(0, Math.min(steps.length - 1, i));
      const svg = visibleSvg();
      if (!svg || !p || !readout || !plot) return;
      const g = svg.classList.contains("is-narrow") ? NARROW : WIDE;
      const step = steps[index] ?? 0;
      const x = scales(g, p.xmax).x(Math.min(p.xmax, step));
      svg.querySelector("[data-cross]")?.setAttribute("transform", `translate(${x.toFixed(1)} 0)`);
      const rows = METHODS.filter((m) => selected.has(m.id) && p.series[m.id])
        .map((m) => {
          const s = p.series[m.id];
          const j = s ? s.steps.indexOf(step) : -1;
          return { m, v: s?.iqm[j], lo: s?.lo[j], hi: s?.hi[j] };
        })
        .filter((r) => r.v !== undefined)
        .sort((a, b) => (b.v ?? 0) - (a.v ?? 0));
      readout.replaceChildren();
      const head = document.createElement("div");
      head.className = "readout-step";
      head.textContent = `${fmtSteps(step)} steps`;
      readout.append(head);
      for (const r of rows) {
        const row = document.createElement("div");
        row.className = "readout-row";
        row.dataset["line"] = r.m.id;
        const b = document.createElement("span");
        b.className = "bullet";
        const name = document.createElement("span");
        name.textContent = r.m.short;
        const val = document.createElement("span");
        const ci = document.createElement("span");
        ci.className = "ci";
        ci.textContent = `[${f2(r.lo)}, ${f2(r.hi)}]`;
        val.append(`${f2(r.v)} `, ci);
        row.append(b, name, val);
        readout.append(row);
      }
      if (rows.length === 0) readout.append("Select a method to read its values.");
      readout.hidden = false;
      const box = svg.getBoundingClientRect();
      const px = (x / g.w) * box.width;
      const wide = readout.offsetWidth;
      const left = px + 16 + wide > box.width ? px - 16 - wide : px + 16;
      readout.style.left = `${Math.max(0, left)}px`;
      if (announceIt && announce)
        announce.textContent = `${fmtSteps(step)} steps: ${rows.map((r) => `${METHOD_BY_ID.get(r.m.id)?.label ?? r.m.id} ${f2(r.v)}, interval ${f2(r.lo)} to ${f2(r.hi)}`).join("; ")}`;
    }
    function hide(): void {
      if (readout) readout.hidden = true;
      for (const c of plot?.querySelectorAll("[data-cross]") ?? []) c.setAttribute("transform", "translate(-100 0)");
    }

    plot.addEventListener("pointermove", (e) => {
      const svg = visibleSvg();
      if (!svg) return;
      const g = svg.classList.contains("is-narrow") ? NARROW : WIDE;
      const box = svg.getBoundingClientRect();
      const vx = ((e.clientX - box.left) / box.width) * g.w;
      if (vx < g.ml || vx > g.w - g.mr) return hide();
      const step = ((vx - g.ml) / (g.w - g.ml - g.mr)) * p.xmax;
      let best = 0;
      for (let i = 1; i < steps.length; i++)
        if (Math.abs((steps[i] ?? 0) - step) < Math.abs((steps[best] ?? 0) - step)) best = i;
      show(best, false);
    });
    plot.addEventListener("pointerleave", hide);
    plot.addEventListener("keydown", (e) => {
      const moves: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, PageUp: 5, PageDown: -5 };
      if (e.key in moves) {
        e.preventDefault();
        show((index < 0 ? steps.length - 1 : index) + (moves[e.key] ?? 0), true);
      } else if (e.key === "Home" || e.key === "End") {
        e.preventDefault();
        show(e.key === "Home" ? 0 : steps.length - 1, true);
      } else if (e.key === "Escape") hide();
    });
    plot.addEventListener("focus", () => show(index < 0 ? steps.length - 1 : index, true));
    plot.addEventListener("blur", hide);
  }
  applySelection();
}
