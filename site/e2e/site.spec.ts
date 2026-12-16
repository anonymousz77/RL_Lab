// End-to-end checks of the built site at 375, 768 and 1440 px: structure, accessibility,
// the demo (recorded and live), the curves, the 404 page, and full-page screenshots.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

// Full-page screenshots for review; test-results/ is Playwright's own git-ignored output folder.
const SHOTS = "test-results/screenshots";

async function noConsoleErrors(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  return errors;
}

test("article renders with every section, a data table and no console errors", async ({ page }) => {
  const errors = await noConsoleErrors(page);
  const res = await page.goto("/");
  expect(res?.status()).toBe(200);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(/teach PPO to open the door/);
  for (const id of ["findings", "demo", "method", "results", "ablations", "limits", "reproduce"])
    await expect(page.locator(`#${id}`)).toBeAttached();
  await expect(page.locator("table.arrivals tbody tr").first()).toBeVisible();
  // Each finding states its claim, the numbers it rests on and the committed file they come from.
  const findings = page.locator(".finding");
  await expect(findings).toHaveCount(6);
  for (const f of await findings.all()) {
    await expect(f.locator(".finding-figure dd").first()).toHaveText(/\d/);
    await expect(f.locator("a.evidence")).toHaveAttribute("href", /^https:\/\/github\.com\/[^/]+\/RL_Lab\/(blob|tree)\/main\/results\//);
  }
  await expect(page.locator("body")).not.toContainText("{{");
  expect(errors).toEqual([]);
});

test("every in-page link points at an element that exists", async ({ page }) => {
  await page.goto("/");
  const hashes = await page.$$eval("a[href^='#'], a[href^='/#']", (as) =>
    as.map((a) => (a.getAttribute("href") ?? "").split("#")[1] ?? "").filter(Boolean),
  );
  expect(hashes.length).toBeGreaterThan(5);
  for (const h of new Set(hashes)) await expect(page.locator(`[id="${h}"]`), h).toHaveCount(1);
});

test("no automatically detectable accessibility violations", async ({ page }) => {
  await page.goto("/");
  await page.locator("[data-demo]").scrollIntoViewIfNeeded();
  await expect(page.locator("[data-play]")).toBeEnabled();
  // Analyse from the top of the page: at any other scroll position the sticky header lies over
  // whatever content is passing under it, which axe reports as an obscured target.
  await page.evaluate(() => window.scrollTo(0, 0));
  const results = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
  expect(results.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(" | ")}`)).toEqual([]);
});

test("demo plays, scrubs, and restores its position from the URL", async ({ page }) => {
  await page.goto("/");
  const demo = page.locator("[data-demo]");
  await demo.scrollIntoViewIfNeeded();
  const play = page.locator("[data-play]");
  await expect(play).toBeEnabled();
  // Merely passing the demo leaves the address alone, so a reload or shared link keeps its anchor.
  await page.waitForTimeout(400);
  expect(new URL(page.url()).search).toBe("");
  const clock = page.locator("[data-clock]");
  await play.click();
  await expect(clock).not.toHaveText(/^0 \//, { timeout: 5_000 });
  await play.click();
  await page.locator("[data-fwd]").click();
  const scrub = page.locator("[data-scrub]");
  await scrub.fill("5");
  await expect(clock).toHaveText(/^5 \//);
  await expect(page).toHaveURL(/step=5/);
  await page.locator("[data-layouts] button").nth(2).click();
  await expect(page).toHaveURL(/layout=3/);
  await scrub.fill("4");
  await expect(page).toHaveURL(/step=4/);
  await page.reload();
  await expect(page.locator("[data-clock]")).toHaveText(/^4 \//);
  await expect(page.locator("[data-layouts] button").nth(2)).toHaveAttribute("aria-pressed", "true");
  // The route strip names the situation the LLM-taught student is in.
  await expect(page.locator('[data-route-for="teacher_llm"] [data-desc]')).toHaveText(/^Agent sees .*, holds .*\.$/);
});

test("training log follows the agent, can be read event by event, and lets go", async ({ page }) => {
  await page.goto("/?task=simple&layout=1&policy=greedy&step=0");
  const log = page.locator("[data-log]");
  await expect(page.locator("[data-play]")).toBeEnabled();
  const lanes = log.locator('[role="slider"]');
  await expect(lanes).toHaveCount(3);
  await expect(log.locator(".log-lane-name")).toHaveText([
    /LLM teacher: planner calls/,
    /Reflexion: planner calls/,
    /Reflexion: reflections/,
  ]);
  const detail = log.locator("[data-log-detail]");
  const follow = log.locator("[data-log-follow]");
  await expect(follow).toBeHidden();
  // Following: the panel reads the call whose plan the student's situation gets, which is the
  // situation the route strip names.
  const situation = await page.locator('[data-route-for="teacher_llm_reflexion"] [data-desc]').textContent();
  await expect(log.locator(".log-mark.is-current").first()).toBeVisible();
  await expect(detail).toContainText("the plan the student's current situation gets");
  await expect(detail.locator(".log-situation code")).toHaveText(situation ?? "");
  // Reading: the arrow keys step through one lane's events and pin the panel.
  const reflections = lanes.nth(2);
  await reflections.focus();
  await page.keyboard.press("Home");
  await expect(reflections).toHaveAttribute("aria-valuenow", "1");
  await expect(detail).toContainText(/^Reflection 1 · update \d+/);
  await expect(detail.locator(".log-lesson")).not.toBeEmpty();
  await page.keyboard.press("ArrowRight");
  await expect(reflections).toHaveAttribute("aria-valuenow", "2");
  await expect(detail).toContainText(/^Reflection 2 /);
  await expect(follow).toBeVisible();
  // Moving the replay does not take the panel back while it is pinned.
  await page.locator("[data-fwd]").click();
  await expect(detail).toContainText(/^Reflection 2 /);
  await follow.click();
  await expect(follow).toBeHidden();
  await expect(detail).toContainText("the plan the student's current situation gets");
});

test("the notice board lists the lessons that were in the prompt for the plan in use", async ({ page }) => {
  await page.goto("/?task=simple&layout=1&policy=greedy&step=0");
  await expect(page.locator("[data-play]")).toBeEnabled();
  const strip = page.locator('[data-route-for="teacher_llm_reflexion"]');
  const note = strip.locator("[data-lessons-note]");
  await expect(note).toHaveText(/Memory version \d+|before the first lesson|No plan for this situation/);
  const text = (await note.textContent()) ?? "";
  const version = /Memory version (\d+)/.exec(text)?.[1];
  if (version) {
    // The log's panel for the same call lists the same lessons.
    await expect(page.locator("[data-log-detail]")).toContainText(`memory version ${version}`);
    const board = await strip.locator("[data-lessons] li").allTextContents();
    await expect(page.locator("[data-log-detail] .log-lessons li")).toHaveText(board);
  }
});

test("responses carry the production security headers", async ({ request }) => {
  const res = await request.get("/");
  const csp = res.headers()["content-security-policy"] ?? "";
  expect(csp).toContain("default-src 'self'");
  expect(csp).toContain("script-src 'self' 'wasm-unsafe-eval'");
  expect(csp).toContain("frame-ancestors 'none'");
  expect(res.headers()["x-content-type-options"]).toBe("nosniff");
  expect(res.headers()["strict-transport-security"]).toContain("max-age=");
});

test("live mode runs the ONNX policies and matches the recorded greedy episodes", async ({ page }) => {
  test.setTimeout(120_000);
  // Runs under the production CSP: a blocked script, worker or wasm compile fails this test.
  const errors = await noConsoleErrors(page);
  await page.goto("/?task=simple&layout=1&policy=greedy&step=0");
  await expect(page.locator("[data-live]")).toBeEnabled();
  await page.locator("[data-live]").click();
  const status = page.locator("[data-live-status]");
  await expect(status).toContainText("Live:", { timeout: 90_000 });
  await expect(status).not.toContainText("differs");
  await expect(status).toContainText(/of \d+/);
  expect(errors).toEqual([]);
});

test("curves: method toggles, task tabs and the keyboard read-out", async ({ page }) => {
  await page.goto("/#results");
  const chip = page.locator('.chip[data-series="teacher_oracle"]');
  if ((await chip.count()) > 0) {
    await chip.click();
    await expect(chip).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator('.curve-panel:not([hidden]) .series[data-series="teacher_oracle"]').first()).toHaveClass(/is-on/);
  }
  const tabs = page.getByRole("tab");
  if ((await tabs.count()) > 1) {
    await tabs.first().focus();
    await page.keyboard.press("ArrowRight");
    await expect(tabs.nth(1)).toHaveAttribute("aria-selected", "true");
  }
  const plot = page.locator(".curve-panel:not([hidden]) .plot");
  await plot.focus();
  await page.keyboard.press("ArrowLeft");
  await expect(plot.locator(".readout")).toBeVisible();
  await expect(page.locator("[data-announce]")).toContainText("steps:");
});

test("unknown addresses get the custom 404 page with a 404 status", async ({ page }) => {
  const res = await page.goto("/no-such-stop");
  expect(res?.status()).toBe(404);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("This stop is not served.");
  await expect(page.locator("body")).toContainText("/no-such-stop");
  const results = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze();
  expect(results.violations).toEqual([]);
});

test("the first view is set in the web fonts", async ({ page }) => {
  await page.goto("/");
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("DOM.enable");
  await cdp.send("CSS.enable");
  const { root } = await cdp.send("DOM.getDocument");
  // The faces that actually drew each element's text (full names, e.g. "Barlow Condensed SemiBold").
  // Descendants count too, so the answer's figures (in the frame face) are allowed beside its prose.
  const setIn = async (selector: string, ...families: string[]): Promise<void> => {
    const { nodeId } = await cdp.send("DOM.querySelector", { nodeId: root.nodeId, selector });
    const { fonts } = await cdp.send("CSS.getPlatformFontsForNode", { nodeId });
    const names = fonts.map((f) => f.familyName);
    expect(names.some((n) => n.startsWith(families[0]!)), `${selector}: ${names.join(", ")}`).toBe(true);
    for (const n of names) expect(families.some((f) => n.startsWith(f)), `${selector}: ${n}`).toBe(true);
  };
  await setIn("h1", "Barlow Condensed");
  await setIn(".wordmark", "Barlow Condensed");
  await setIn(".sections", "Barlow Condensed");
  await setIn("p.answer", "Source Serif 4", "Barlow Condensed");
  await setIn(".provenance code", "Overpass Mono");
});

test("the page does not move when its web fonts arrive late", async ({ page }) => {
  await page.addInitScript(() => {
    const w = window as unknown as { shifted: number };
    w.shifted = 0;
    new PerformanceObserver((list) => {
      for (const e of list.getEntries() as (PerformanceEntry & { value: number; hadRecentInput: boolean })[])
        if (!e.hadRecentInput) w.shifted += e.value;
    }).observe({ type: "layout-shift", buffered: true });
  });
  // A slow connection: the page is laid out in the local fallback faces, then the web fonts swap in.
  await page.route("**/fonts/*.woff2", async (route) => {
    await new Promise((r) => setTimeout(r, 1200));
    await route.continue();
  });
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(400);
  const shifted = await page.evaluate(() => (window as unknown as { shifted: number }).shifted);
  // 0.1 is the edge of a "good" CLS; the swap alone should spend only a small part of it.
  expect(shifted).toBeLessThan(0.02);
});

test("a malformed address is refused without taking the server down", async ({ request }) => {
  for (const bad of ["/%", "/%E0%A4%A"]) expect((await request.get(bad)).status(), bad).toBe(400);
  expect((await request.get("/")).status()).toBe(200);
});

test("full-page screenshots", async ({ page }, info) => {
  await page.goto("/");
  await page.locator("[data-demo]").scrollIntoViewIfNeeded();
  await expect(page.locator("[data-play]")).toBeEnabled();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: `${SHOTS}/${info.project.name}-full.png`, fullPage: true });
  await page.screenshot({ path: `${SHOTS}/${info.project.name}-fold.png` });
  await page.goto("/no-such-stop");
  await page.screenshot({ path: `${SHOTS}/${info.project.name}-404.png` });
});

// Nothing may make a page wider than the viewport: a horizontal scrollbar on a phone means
// some element (a long run id, a table outside its scroller) does not wrap.
for (const path of ["/", "/no-such-stop"]) {
  test(`no horizontal overflow on ${path}`, async ({ page }) => {
    await page.goto(path);
    await page.evaluate(() => document.fonts.ready);
    if (path === "/") {
      // The demo fills in its run labels and boards once its data has loaded.
      await page.locator("[data-demo]").scrollIntoViewIfNeeded();
      await expect(page.locator("[data-play]")).toBeEnabled();
    }
    const { scroll, client, wide } = await page.evaluate(() => {
      const root = document.documentElement;
      const wide = [...document.querySelectorAll("body *")]
        .filter((el) => el.getBoundingClientRect().right > root.clientWidth + 0.5)
        .filter((el) => !el.closest(".scroller"))
        .slice(0, 5)
        .map((el) => `${el.tagName.toLowerCase()}.${[...el.classList].join(".")}`);
      return { scroll: root.scrollWidth, client: root.clientWidth, wide };
    });
    expect(scroll, `wider than the viewport: ${wide.join(", ")}`).toBeLessThanOrEqual(client);
  });
}
