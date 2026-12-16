// Vite plugin: renders figures, tables and numbers into index.html at build (and dev) time.
//   <!--@name-->        replaced by a rendered block (see BLOCKS)
//   {{kind:arg:arg}}    replaced by a number or fact from the results (see token());
//                       {{n:kind:a:b}} is any number the paper reports
// Unknown markers fail the build, so no placeholder can ship.
import fs from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";
import { demoFigure, loadManifest, ROUTE_METHODS } from "./demo.ts";
import { DEMO_METHODS } from "../methods.ts";
import { finalCell, loadSiteData, resultsDir, type SiteData } from "./data.ts";
import {
  ablations,
  arrivals,
  costTable,
  curvesFigure,
  efficiencyTable,
  esc,
  f2,
  finalTable,
  methodMap,
  wallClockTable,
} from "./render.ts";
import type { DemoManifest } from "../demo/types.ts";

export interface SiteContext {
  data: SiteData;
  manifest: DemoManifest;
  liveMegabytes: number;
  siteUrl: string;
  repoUrl: string;
}

/** Megabytes live mode downloads: the runtime plus one policy per demo panel, for the largest task. */
export function liveMegabytes(root: string, manifest: DemoManifest): number {
  const wasm = path.join(root, "node_modules", "onnxruntime-web", "dist", "ort-wasm-simd-threaded.wasm");
  const runtime = fs.existsSync(wasm) ? fs.statSync(wasm).size : 0;
  const perTask = Object.values(manifest.envs).map((e) =>
    DEMO_METHODS.reduce((sum, method) => {
      const m = e.models[method];
      const f = m ? path.join(root, "public", "data", m.file) : "";
      return sum + (f && fs.existsSync(f) ? fs.statSync(f).size : 0);
    }, 0),
  );
  return (runtime + Math.max(0, ...perTask)) / 1e6;
}

/**
 * Every task the results cover must have its demo: an episode of each demo method on every layout,
 * a policy to run live, and the teachers' traces. Partial exports pass only while sweeps run.
 */
export function demoGaps(manifest: DemoManifest, tasks: readonly string[]): string[] {
  const gaps: string[] = [];
  for (const task of tasks) {
    const env = manifest.envs[task];
    if (!env || env.layouts.length === 0) {
      gaps.push(`${task}: no layouts`);
      continue;
    }
    for (const m of DEMO_METHODS) {
      if (!env.models[m]) gaps.push(`${task}/${m}: no ONNX policy`);
      if (env.layouts.some((l) => !l.episodes[m])) gaps.push(`${task}/${m}: missing episodes`);
    }
    for (const m of ROUTE_METHODS) {
      const trace = env.traces?.[m];
      if (!trace) gaps.push(`${task}/${m}: no teacher trace`);
      // An export without the run's events.jsonl yields a trace with nothing in it.
      else if (
        Object.keys(trace.plans).length === 0 ||
        (m === "teacher_llm_reflexion" && trace.reflections.length === 0)
      )
        gaps.push(`${task}/${m}: empty teacher trace`);
    }
  }
  return gaps;
}

export function loadContext(root: string): SiteContext {
  const manifest = loadManifest(root);
  const data = loadSiteData(root);
  const gaps = demoGaps(manifest, data.summary.envs.map((e) => e.id));
  if (gaps.length && process.env["RL_LAB_ALLOW_PARTIAL"] !== "1")
    throw new Error(`episodes.json is incomplete (set RL_LAB_ALLOW_PARTIAL=1 only while sweeps run): ${gaps.join("; ")}`);
  return {
    data,
    manifest,
    liveMegabytes: liveMegabytes(root, manifest),
    siteUrl: (process.env["SITE_URL"] ?? "https://rllab.vercel.app").replace(/\/$/, ""),
    repoUrl: "https://github.com/anonymousz77/RL_Lab",
  };
}

/** Each task's training budget in environment steps, from the results summary. */
function budgets(c: SiteContext): Map<string, number> {
  return new Map(c.data.summary.envs.map((e) => [e.id, e.total_steps]));
}

const BLOCKS: Record<string, (c: SiteContext) => string> = {
  arrivals: (c) => arrivals(c.data.summary),
  demo: (c) => demoFigure(c.manifest, c.liveMegabytes, budgets(c)),
  "method-map": () => methodMap(),
  curves: (c) => curvesFigure(c.data.curves, budgets(c)),
  "final-table": (c) => finalTable(c.data.summary),
  "efficiency-50": (c) => efficiencyTable(c.data.summary, 0.5),
  "efficiency-80": (c) => efficiencyTable(c.data.summary, 0.8),
  "cost-table": (c) => costTable(c.data.summary),
  "wall-clock": (c) => wallClockTable(c.data.summary),
  ablations: (c) => ablations(c.data.summary),
};

/**
 * A missing result fails the build. While sweeps are still running, RL_LAB_ALLOW_PARTIAL=1 renders
 * "pending" instead, so the page can be developed on partial results; release builds never set it.
 */
function missing(spec: string): string {
  if (process.env["RL_LAB_ALLOW_PARTIAL"] === "1") return "pending";
  throw new Error(`no result for {{${spec}}} (set RL_LAB_ALLOW_PARTIAL=1 only while sweeps run)`);
}

function token(c: SiteContext, spec: string): string {
  const [kind, ...args] = spec.split(":");
  const s = c.data.summary;
  switch (kind) {
    case "final": {
      const cell = finalCell(s, args[0] ?? "", args[1] ?? "");
      if (!cell) return missing(spec);
      return `${f2(cell.iqm)} [${f2(cell.lo)}, ${f2(cell.hi)}]`;
    }
    case "iqm": {
      const cell = finalCell(s, args[0] ?? "", args[1] ?? "");
      if (!cell) return missing(spec);
      return f2(cell.iqm);
    }
    case "meta":
      if (args[0] === "main_runs") return String(s.meta.main_runs);
      if (args[0] === "ablation_runs") return String(s.meta.ablation_runs);
      if (args[0] === "seeds") return String(s.meta.seeds.length);
      if (args[0] === "sha") return esc(s.meta.git_shas.map((x) => x.slice(0, 7)).join(", ") || "unknown");
      break;
    case "n": {
      // The paper's numbers (results/paper/numbers.json), so page and PDF cannot disagree.
      const value = c.data.numbers[args.join(":")];
      if (value === undefined) return missing(spec);
      return esc(value);
    }
    case "site":
      if (args[0] === "url") return c.siteUrl;
      if (args[0] === "repo") return c.repoUrl;
      break;
  }
  throw new Error(`unknown template token {{${spec}}}`);
}

export function renderPage(html: string, c: SiteContext): string {
  const out = html
    .replace(/<!--@([a-z0-9-]+)-->/g, (_, name: string) => {
      const block = BLOCKS[name];
      if (!block) throw new Error(`unknown block <!--@${name}-->`);
      return block(c);
    })
    .replace(/\{\{([a-z_]+(?::[A-Za-z0-9_.-]+)*)\}\}/g, (_, spec: string) => token(c, spec));
  const left = /<!--@|\{\{/.exec(out);
  if (left) throw new Error(`unfilled template marker near: ${out.slice(left.index, left.index + 60)}`);
  return out;
}

export function robotsTxt(siteUrl: string): string {
  return `User-agent: *\nAllow: /\n\nSitemap: ${siteUrl}/sitemap.xml\n`;
}

export function sitemapXml(siteUrl: string): string {
  return (
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n` +
    `  <url><loc>${esc(siteUrl)}/</loc></url>\n` +
    `  <url><loc>${esc(siteUrl)}/rl-lab-report.pdf</loc></url>\n` +
    `</urlset>\n`
  );
}

export function rlLabSite(): Plugin {
  let root = process.cwd();
  return {
    name: "rl-lab-site",
    configResolved(config) {
      root = config.root;
    },
    transformIndexHtml: {
      order: "pre",
      handler(html) {
        return renderPage(html, loadContext(root));
      },
    },
    generateBundle() {
      // robots.txt and sitemap.xml carry the canonical origin, so they are written per build.
      const { siteUrl } = loadContext(root);
      this.emitFile({ type: "asset", fileName: "robots.txt", source: robotsTxt(siteUrl) });
      this.emitFile({ type: "asset", fileName: "sitemap.xml", source: sitemapXml(siteUrl) });
    },
    configureServer(server) {
      const dir = resultsDir(root);
      const watched = [
        path.join(dir, "site", "summary.json"),
        path.join(dir, "site", "curves.json"),
        path.join(dir, "paper", "numbers.json"),
        path.join(root, "public", "data", "episodes.json"),
      ];
      server.watcher.add(watched);
      server.watcher.on("change", (file) => {
        if (watched.includes(path.resolve(file))) server.ws.send({ type: "full-reload" });
      });
    },
  };
}
