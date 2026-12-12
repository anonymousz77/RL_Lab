// Renders the social card (public/og.png, 1200x630) from the report's summary data, in the
// site's own type and colours, and stamps the PNG with where it came from. Run after
// `rl-lab report`: node --experimental-strip-types scripts/og.ts
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { chromium } from "@playwright/test";
import { finalCell, loadSiteData } from "../src/build/data.ts";
import { METHODS } from "../src/methods.ts";

const root = path.resolve(import.meta.dirname, "..");
const out = path.join(root, "public", "og.png");
const { summary } = loadSiteData(root);

const css = fs.readFileSync(path.join(root, "src", "styles", "site.css"), "utf8");
const token = (name: string): string => {
  const m = new RegExp(`${name}:\\s*(#[0-9a-fA-F]{6})`).exec(css);
  if (!m?.[1]) throw new Error(`colour token ${name} not found in site.css`);
  return m[1];
};

const rows = METHODS.map((m) => ({ m, c: finalCell(summary, m.id, "all") }))
  .filter((r): r is { m: (typeof METHODS)[number]; c: NonNullable<typeof r.c> } => r.c !== undefined && r.c.iqm !== null)
  .sort((a, b) => (b.c.iqm ?? 0) - (a.c.iqm ?? 0));
if (rows.length === 0) throw new Error("summary.json has no pooled final-success cells");
// A pooled number over part of the tasks is not the headline; refuse it unless previewing.
const full = summary.envs.length * summary.meta.seeds.length;
const partial = rows.filter(({ c }) => c.n < full).map(({ m, c }) => `${m.id} (${c.n}/${full} runs)`);
if (partial.length > 0 && process.env["RL_LAB_ALLOW_PARTIAL"] !== "1")
  throw new Error(`incomplete pooled cells: ${partial.join(", ")}; set RL_LAB_ALLOW_PARTIAL=1 to preview`);
const fmt = (v: number | null): string => (v === null ? "–" : v.toFixed(2));
const seeds = summary.meta.seeds.length;
const tasks = summary.envs.length;
const shas = summary.meta.git_shas.map((x) => x.slice(0, 7));
const code = shas.length === 1 ? `commit ${shas[0]}` : `commits ${shas.join(", ")}`;

const font = (file: string, family: string, weight: number): string =>
  `@font-face{font-family:"${family}";src:url(/fonts/${file}) format("woff2");font-weight:${weight};}`;
const html = `<!doctype html><html><head><meta charset="utf-8"><style>
${font("barlow-condensed-500-latin.woff2", "Barlow Condensed", 500)}
${font("barlow-condensed-600-latin.woff2", "Barlow Condensed", 600)}
${font("barlow-condensed-700-latin.woff2", "Barlow Condensed", 700)}
${font("source-serif-4-latin.woff2", "Source Serif 4", 400)}
*{box-sizing:border-box;margin:0}
html,body{width:1200px;height:630px;background:${token("--ink")};color:${token("--paper")};}
body{padding:56px 64px 0;font-family:"Barlow Condensed";display:grid;grid-template-columns:1fr 470px;grid-template-rows:auto 1fr auto;column-gap:56px;}
.top{grid-column:1/-1;display:flex;justify-content:space-between;align-items:center;font-size:24px;}
.mark{display:flex;align-items:center;gap:12px;font-weight:700;font-size:30px;}
.ring{width:22px;height:22px;border-radius:50%;border:5px solid ${token("--paper")};}
.meta{color:${token("--grey")};font-weight:500;}
h1{font-weight:600;font-size:76px;line-height:1.0;letter-spacing:-0.01em;align-self:center;}
.board{align-self:center;}
.cap{font-weight:600;font-size:22px;padding-bottom:12px;border-bottom:3px solid ${token("--paper")};}
.row{display:grid;grid-template-columns:22px 1fr auto;align-items:center;gap:14px;padding:11px 0;border-bottom:1px solid ${token("--rule-2")};font-size:26px;}
.dot{width:18px;height:18px;border-radius:50%;border:4px solid currentColor;}
.name{font-weight:600;}
.v{font-weight:700;font-variant-numeric:tabular-nums;}
.ci{color:${token("--grey")};font-weight:500;font-size:20px;margin-left:8px;}
.foot{grid-column:1/-1;margin-top:28px;border-top:3px solid ${token("--paper")};padding:16px 0 22px;font-family:"Source Serif 4";font-size:19px;color:${token("--grey")};display:flex;justify-content:space-between;}
</style></head><body>
<div class="top"><div class="mark"><span class="ring"></span>RL_Lab</div><div class="meta">MiniGrid DoorKey · ${tasks} tasks · ${seeds} seeds per cell</div></div>
<h1>Can a language model teach PPO to open the door?</h1>
<div class="board"><div class="cap">Final success, teacher off, all tasks pooled</div>
${rows
  .map(
    ({ m, c }) =>
      `<div class="row"><span class="dot" style="color:${token(m.color)}"></span><span class="name">${m.label}</span><span class="v">${fmt(c.iqm)}<span class="ci">[${fmt(c.lo)}, ${fmt(c.hi)}]</span></span></div>`,
  )
  .join("")}
</div>
<div class="foot"><span>Interquartile mean over seeds, 95% stratified bootstrap interval</span><span>${summary.meta.main_runs} runs · ${code}</span></div>
</body></html>`;

const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
  await page.route("https://card.local/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/") return route.fulfill({ body: html, contentType: "text/html" });
    const file = path.join(root, "public", url.pathname);
    return route.fulfill({ body: fs.readFileSync(file), contentType: "font/woff2" });
  });
  await page.goto("https://card.local/");
  await page.evaluate(async () => {
    await document.fonts.ready;
  });
  const png = await page.screenshot({ type: "png" });
  fs.writeFileSync(out, withProvenance(png));
} finally {
  await browser.close();
}

/** Inserts tEXt chunks after IHDR: what made the image and from which data. */
function withProvenance(png: Buffer): Buffer {
  let repo = "";
  try {
    repo = execFileSync("git", ["rev-parse", "--short", "HEAD"], { cwd: root }).toString().trim();
  } catch {
    repo = "unknown";
  }
  const text = (key: string, value: string): Buffer => {
    const data = Buffer.from(`${key}\0${value}`, "latin1");
    const head = Buffer.alloc(8);
    head.writeUInt32BE(data.length, 0);
    head.write("tEXt", 4, "latin1");
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(zlib.crc32(Buffer.concat([head.subarray(4), data])) >>> 0, 0);
    return Buffer.concat([head, data, crc]);
  };
  const ihdrEnd = 8 + 8 + 13 + 4; // signature + IHDR header + IHDR data + CRC
  return Buffer.concat([
    png.subarray(0, ihdrEnd),
    text("Software", "RL_Lab site/scripts/og.ts (Playwright Chromium screenshot of an HTML card)"),
    text("Source", `results/site/summary.json; run code ${summary.meta.git_shas.join(", ")}; card script at ${repo}`),
    text("Description", "Pooled final teacher-off success per method, IQM with 95% stratified bootstrap CI."),
    png.subarray(ihdrEnd),
  ]);
}
