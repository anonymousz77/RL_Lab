// Build-time checks: every number token in the page resolves from the file the paper reads (or the
// build fails rather than ship a placeholder), the crawler files, the demo export's completeness and
// download size, and the status lines live mode and the 404 page show.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { shownAddress } from "../src/address.ts";
import { demoGaps, liveMegabytes, renderPage, robotsTxt, sitemapXml, type SiteContext } from "../src/build/plugin.ts";
import { greedyStatus } from "../src/demo/live.ts";
import type { DemoManifest, EnvDemo } from "../src/demo/types.ts";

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

function envDemo(models: string[], traces: EnvDemo["traces"]): EnvDemo {
  const episode = { greedy: { actions: [0] }, sampled: { actions: [0] } };
  return {
    runs: {},
    models: Object.fromEntries(models.map((m) => [m, { file: `models/simple-${m}.onnx` }])),
    layouts: [{ episodes: Object.fromEntries(models.map((m) => [m, episode])) }],
    traces,
  } as unknown as EnvDemo;
}

describe("live-mode download size", () => {
  it("counts only the policies live mode loads", () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "rl-lab-site-"));
    const models = path.join(root, "public", "data", "models");
    fs.mkdirSync(models, { recursive: true });
    const sizes: Record<string, number> = {
      ppo: 1e6,
      teacher_llm: 2e6,
      teacher_llm_reflexion: 3e6,
      teacher_oracle: 4e6,
    };
    for (const [m, n] of Object.entries(sizes))
      fs.writeFileSync(path.join(models, `simple-${m}.onnx`), Buffer.alloc(n));
    const manifest = { envs: { simple: envDemo(Object.keys(sizes), undefined) } } as DemoManifest;
    expect(liveMegabytes(root, manifest)).toBeCloseTo(6, 6);
    fs.rmSync(root, { recursive: true, force: true });
  });
});

const asTraces = (t: Record<string, unknown>): EnvDemo["traces"] => t as unknown as EnvDemo["traces"];

describe("demoGaps", () => {
  const trace = { plans: { "Agent sees <key>": [] }, reflections: [{}] };
  const demo = ["ppo", "teacher_llm", "teacher_llm_reflexion"];

  it("accepts a complete export", () => {
    const manifest = {
      envs: { simple: envDemo(demo, asTraces({ teacher_llm: trace, teacher_llm_reflexion: trace })) },
    } as DemoManifest;
    expect(demoGaps(manifest, ["simple"])).toEqual([]);
  });

  it("flags teacher traces with no recorded planner calls or reflections", () => {
    const empty = { plans: {}, reflections: [] };
    const manifest = {
      envs: {
        simple: envDemo(demo, asTraces({ teacher_llm: empty, teacher_llm_reflexion: { ...trace, reflections: [] } })),
      },
    } as DemoManifest;
    expect(demoGaps(manifest, ["simple"])).toEqual([
      "simple/teacher_llm: empty teacher trace",
      "simple/teacher_llm_reflexion: empty teacher trace",
    ]);
  });
});

describe("greedyStatus", () => {
  it("claims a match only when every policy matches its recorded episode", () => {
    expect(greedyStatus([{ name: "PPO", length: 12, diff: -1 }, { name: "LLM", length: 9, diff: -1 }])).toBe(
      "the policies are acting in this browser. Actions match the recorded Python episodes: PPO 12 of 12, LLM 9 of 9.",
    );
  });

  it("says where a policy diverges instead", () => {
    expect(greedyStatus([{ name: "PPO", length: 12, diff: -1 }, { name: "LLM", length: 9, diff: 4 }])).toBe(
      "the policies are acting in this browser. Not every action matches the recorded Python episodes: " +
        "PPO 12 of 12, LLM differs from step 5.",
    );
  });
});

describe("shownAddress", () => {
  it("decodes the requested address for the 404 page", () => {
    expect(shownAddress("/caf%C3%A9", "?q=1")).toBe("/café?q=1");
  });

  it("shows an address it cannot decode as it was requested", () => {
    expect(shownAddress("/stop%E0%A4%A", "")).toBe("/stop%E0%A4%A");
  });
});
