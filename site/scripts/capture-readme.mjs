// Captures the README images from the deployed site with Playwright: the first screen of the
// page, and one frame per step of a recorded demo episode (assembled and compressed by
// scripts/readme_media.py; `make readme-media` runs both).
//   node scripts/capture-readme.mjs [base-url] [out-dir]
import { mkdir, rm } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "@playwright/test";

const base = process.argv[2] ?? "https://rllab.vercel.app";
const out = process.argv[3] ?? "test-results/readme-media";
// SimpleDoorKey layout 2 with sampled actions, as in the headline results: both
// teacher-trained students open the door (steps 21 and 17), PPO is still searching.
const DEMO = "?task=simple&layout=2&policy=sampled&step=0";
const LAST_STEP = 24;

await rm(out, { recursive: true, force: true });
await mkdir(join(out, "demo"), { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1440, height: 900 },
  deviceScaleFactor: 1,
  reducedMotion: "reduce",
});

await page.goto(base, { waitUntil: "networkidle" });
await page.evaluate(() => document.fonts.ready);
await page.screenshot({ path: join(out, "site.png") });

await page.goto(`${base}/${DEMO}`, { waitUntil: "networkidle" });
const demo = page.locator("[data-demo]");
await demo.scrollIntoViewIfNeeded();
await page.locator("[data-play]").waitFor({ state: "visible" });
await page.waitForFunction(() => !document.querySelector("[data-play]")?.hasAttribute("disabled"));
await page.evaluate(() => document.fonts.ready);
const clock = page.locator("[data-clock]");
const total = Number((await clock.textContent())?.split("/")[1]?.trim());
if (!Number.isFinite(total) || total < 1) throw new Error(`unexpected demo clock: ${await clock.textContent()}`);
const frames = Math.min(total, LAST_STEP);
const scrub = page.locator("[data-scrub]");
const show = async (step) => {
  await scrub.fill(String(step));
  await scrub.evaluate((el) => el.blur()); // no focus ring in the capture
  await page.waitForFunction(
    (s) => document.querySelector("[data-clock]")?.textContent?.startsWith(`${s} /`),
    step,
  );
};
// Crop: the boards, the controls and both teachers' situation, plan and lessons, in page
// coordinates, tall enough for the longest of those panels over the clip.
const extent = () =>
  page.evaluate(() => {
    const demo = document.querySelector("[data-demo]").getBoundingClientRect();
    const routes = [...document.querySelectorAll("[data-route-for]")].map((el) => el.getBoundingClientRect().bottom);
    return { x: demo.x, top: demo.y + window.scrollY, bottom: Math.max(...routes) + window.scrollY, width: demo.width };
  });
let clip = null;
for (let step = 0; step <= frames; step++) {
  await show(step);
  const e = await extent();
  clip = { x: e.x, y: e.top, width: e.width, height: Math.max(clip?.height ?? 0, e.bottom - e.top + 16) };
}
for (let step = 0; step <= frames; step++) {
  await show(step);
  await page.screenshot({ path: join(out, "demo", `${String(step).padStart(3, "0")}.png`), fullPage: true, clip });
}
await browser.close();
console.log(`captured ${base}: first screen and ${frames + 1} demo frames (episode of ${total} steps) -> ${out}`);
