// Replays episodes recorded from the Python environments (rl_lab.export.episodes.parity_fixtures)
// through the TypeScript port and requires identical observations, rewards and end flags.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { DoorKeyEnv, type Layout } from "../src/env/doorkey.ts";
import { currentStep, describe as describeState, extract, parseStep } from "../src/env/symbolic.ts";

interface FixtureStep {
  a: number;
  obs: string;
  r: number;
  term: boolean;
  trunc: boolean;
  desc: string;
  plan: string[];
  current: number;
}
interface FixtureEpisode {
  policy: "random" | "oracle";
  layout: Layout;
  obs0: string;
  steps: FixtureStep[];
}
type Fixtures = Record<string, { gym_id: string; episodes: FixtureEpisode[] }>;

const fixtures = JSON.parse(
  readFileSync(new URL("./fixtures/parity.json", import.meta.url), "utf8"),
) as Fixtures;

function bytes(b64: string): Uint8Array {
  return new Uint8Array(Buffer.from(b64, "base64"));
}

function firstMismatch(a: Uint8Array, b: Uint8Array, height: number): string | null {
  if (a.length !== b.length) return `length ${a.length} != ${b.length}`;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      const c = i % 4;
      const y = Math.floor(i / 4) % height;
      const x = Math.floor(i / 4 / height);
      return `cell (${x},${y}) channel ${c}: ts=${a[i]} py=${b[i]}`;
    }
  }
  return null;
}

describe("DoorKey TypeScript port matches the Python environments", () => {
  it("covers every variant with random and oracle episodes", () => {
    expect(Object.keys(fixtures).sort()).toEqual(["12-14", "8x8", "colored", "lava", "simple"]);
    for (const { episodes } of Object.values(fixtures)) {
      const policies = new Set(episodes.map((e) => e.policy));
      expect(policies).toEqual(new Set(["random", "oracle"]));
      const successes = episodes.filter((e) => (e.steps.at(-1)?.r ?? 0) > 0);
      expect(successes.length).toBeGreaterThan(0);
    }
  });

  for (const [name, { episodes }] of Object.entries(fixtures)) {
    describe(name, () => {
      episodes.forEach((ep, idx) => {
        it(`episode ${idx} (${ep.policy}, ${ep.steps.length} steps)`, () => {
          const env = new DoorKeyEnv(ep.layout);
          const h = ep.layout.height;
          expect(firstMismatch(env.observation(), bytes(ep.obs0), h)).toBeNull();
          ep.steps.forEach((s, t) => {
            const out = env.step(s.a);
            const where = `step ${t} action ${s.a}`;
            expect(firstMismatch(out.obs, bytes(s.obs), h), where).toBeNull();
            expect(out.reward, where).toBeCloseTo(s.r, 12);
            expect(out.terminated, where).toBe(s.term);
            expect(out.truncated, where).toBe(s.trunc);
            const state = extract(out.obs, ep.layout.width, h);
            expect(describeState(state, name === "colored"), where).toBe(s.desc);
            expect(currentStep(s.plan.map(parseStep), state), where).toBe(s.current);
          });
        });
      });
    });
  }
});
