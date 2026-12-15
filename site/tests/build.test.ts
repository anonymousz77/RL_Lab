// The page template: every number token must resolve, from the same file the paper reads, or the
// build fails rather than ship a placeholder.
import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderPage, robotsTxt, sitemapXml, type SiteContext } from "../src/build/plugin.ts";

const root = path.resolve(import.meta.dirname, "..");

function context(numbers: Record<string, string>): SiteContext {
  return {
    data: { numbers, summary: { meta: {}, envs: [] } },
    manifest: { envs: {} },
    liveMegabytes: 0,
    siteUrl: "https://example.test",
    repoUrl: "https://github.com/example/repo",
  } as unknown as SiteContext;
}

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("renderPage number tokens", () => {
  it("fills {{n:…}} from the paper's numbers, escaped", () => {
    const c = context({ "poi:teacher_llm:ppo": "0.98 [0.94, 1.00]", "note:x": "<0.01 & up" });
    expect(renderPage("<p>{{n:poi:teacher_llm:ppo}} / {{n:note:x}}</p>", c)).toBe(
      "<p>0.98 [0.94, 1.00] / &lt;0.01 &amp; up</p>",
    );
  });

  it("accepts the characters task and variant ids use", () => {
    const c = context({ "abliqm:teacher_llm-qwen-1.5b:12-14": "0.34" });
    expect(renderPage("{{n:abliqm:teacher_llm-qwen-1.5b:12-14}}", c)).toBe("0.34");
  });

  it("fails the build on a number the paper does not report", () => {
    vi.stubEnv("RL_LAB_ALLOW_PARTIAL", "");
    expect(() => renderPage("{{n:poi:nobody:ppo}}", context({}))).toThrow(/no result for \{\{n:poi:nobody:ppo\}\}/);
  });

  it("renders 'pending' only when partial results are allowed", () => {
    vi.stubEnv("RL_LAB_ALLOW_PARTIAL", "1");
    expect(renderPage("{{n:poi:nobody:ppo}}", context({}))).toBe("pending");
  });

  it("rejects unknown token kinds and unfilled markers", () => {
    expect(() => renderPage("{{nope:x}}", context({}))).toThrow(/unknown template token/);
    expect(() => renderPage("{{ n:x }}", context({}))).toThrow(/unfilled template marker/);
  });

  it("fills site links", () => {
    expect(renderPage("{{site:url}} {{site:repo}}", context({}))).toBe(
      "https://example.test https://github.com/example/repo",
    );
  });
});

describe("index.html against the committed results", () => {
  it("uses only numbers the paper reports", () => {
    const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
    const numbers = JSON.parse(
      fs.readFileSync(path.join(root, "..", "results", "paper", "numbers.json"), "utf8"),
    ) as Record<string, string>;
    const used = [...html.matchAll(/\{\{n:([A-Za-z0-9_.:-]+)\}\}/g)].map((m) => m[1] ?? "");
    expect(used.length).toBeGreaterThan(20);
    expect(used.filter((k) => !(k in numbers))).toEqual([]);
  });
});

describe("crawler files", () => {
  it("point at the canonical origin", () => {
    expect(robotsTxt("https://example.test")).toContain("Sitemap: https://example.test/sitemap.xml");
    const xml = sitemapXml("https://example.test");
    expect(xml).toContain("<loc>https://example.test/</loc>");
    expect(xml).toContain("<loc>https://example.test/rl-lab-report.pdf</loc>");
  });
});
