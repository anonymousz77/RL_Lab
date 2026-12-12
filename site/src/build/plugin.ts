// Vite plugin: renders figures, tables and numbers into index.html at build (and dev) time.
//   <!--@name-->        replaced by a rendered block (see BLOCKS)
//   {{kind:arg:arg}}    replaced by a number or fact from the results (see token())
// Unknown markers fail the build, so no placeholder can ship.
import fs from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";
import { demoFigure, loadManifest } from "./demo.ts";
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

function liveMegabytes(root: string, manifest: DemoManifest): number {
  const wasm = path.join(root, "node_modules", "onnxruntime-web", "dist", "ort-wasm-simd-threaded.wasm");
  const runtime = fs.existsSync(wasm) ? fs.statSync(wasm).size : 0;
  // A task's live mode loads one model per panel; report the largest task.
  const perTask = Object.values(manifest.envs).map((e) =>
    Object.values(e.models).reduce((sum, m) => {
      const f = path.join(root, "public", "data", m.file);
      return sum + (fs.existsSync(f) ? fs.statSync(f).size : 0);
    }, 0),
  );
  return (runtime + Math.max(0, ...perTask)) / 1e6;
}

export function loadContext(root: string): SiteContext {
  const manifest = loadManifest(root);
  return {
    data: loadSiteData(root),
    manifest,
    liveMegabytes: liveMegabytes(root, manifest),
    siteUrl: (process.env["SITE_URL"] ?? "https://rl-lab.vercel.app").replace(/\/$/, ""),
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
    configureServer(server) {
      const dir = resultsDir(root);
      const watched = [
        path.join(dir, "site", "summary.json"),
        path.join(dir, "site", "curves.json"),
        path.join(root, "public", "data", "episodes.json"),
      ];
      server.watcher.add(watched);
      server.watcher.on("change", (file) => {
        if (watched.includes(path.resolve(file))) server.ws.send({ type: "full-reload" });
      });
    },
  };
}
