// The demo's data plumbing: which lessons belong to a plan, how the training log stacks its
// marks, and what the manifest check accepts.
import { describe, expect, it } from "vitest";
import { rows } from "../src/demo/log.ts";
import { latestPlan, memoryAt } from "../src/demo/route.ts";
import { assertManifest, type Reflection, type Trace } from "../src/demo/types.ts";

function reflection(step: number, version: number, memory: string[], outcome = "added", lesson: string | null = "x"): Reflection {
  return { update: step / 2048, step, summary: "Outcome: timed out", lesson, outcome, memory, memory_version: version };
}

const trace: Trace = {
  plans: {
    "a key is visible": [
      { memory_version: 0, plans: [{ plan: ["go to the key"], p: 1 }], step: 100, source: "llm" },
      { memory_version: 2, plans: [{ plan: ["pick up the key"], p: 0.75 }], step: 30_000, source: "llm" },
      { memory_version: 1, plans: [{ plan: ["explore"], p: 1 }], step: 20_000, source: "fallback" },
    ],
  },
  reflections: [
    reflection(10_240, 1, ["Pick up the key first."]),
    reflection(20_480, 1, ["Pick up the key first."], "duplicate"),
    reflection(30_720, 2, ["Pick up the key first.", "Open the door once holding the key."]),
    reflection(40_960, 2, ["Pick up the key first.", "Open the door once holding the key."], "rejected", null),
  ],
};

describe("memoryAt", () => {
  it("is empty before the first lesson and without a trace", () => {
    expect(memoryAt(trace, 0)).toEqual([]);
    expect(memoryAt(trace, null)).toEqual([]);
    expect(memoryAt(undefined, 2)).toEqual([]);
  });

  it("returns the memory the version names, not the last one recorded", () => {
    expect(memoryAt(trace, 1)).toEqual(["Pick up the key first."]);
    expect(memoryAt(trace, 2)).toHaveLength(2);
  });

  it("falls back to the last memory at or below a version no reflection recorded", () => {
    const sparse: Trace = { plans: {}, reflections: [trace.reflections[0] as Reflection, trace.reflections[2] as Reflection] };
    expect(memoryAt({ ...sparse, reflections: [trace.reflections[0] as Reflection] }, 3)).toEqual(["Pick up the key first."]);
    expect(memoryAt(sparse, 5)).toHaveLength(2);
  });
});

describe("latestPlan", () => {
  it("takes the call made with the newest memory, whatever the recording order", () => {
    expect(latestPlan(trace, "a key is visible")?.step).toBe(30_000);
    expect(latestPlan(trace, "a door is visible")).toBeNull();
  });
});

describe("rows", () => {
  it("keeps sparse marks on the first row and stacks marks that would touch", () => {
    expect(rows([0, 0.1, 0.5])).toEqual([0, 0, 0]);
    expect(rows([0, 0.001, 0.002, 0.003, 0.2])).toEqual([0, 1, 2, 2, 0]);
  });
});

describe("assertManifest", () => {
  const manifest = (traces: unknown) => ({
    envs: {
      simple: {
        runs: {},
        models: {},
        layouts: [],
        traces,
      },
    },
  });

  it("accepts recorded traces, including a reflection whose reply was rejected", () => {
    expect(() => assertManifest(manifest({ teacher_llm_reflexion: trace }))).not.toThrow();
  });

  it("rejects a plan step that is not text", () => {
    const bad = structuredClone(trace) as unknown as { plans: Record<string, { plans: { plan: unknown[] }[] }[]> };
    (bad.plans["a key is visible"] ?? [])[0]?.plans[0]?.plan.push(7);
    expect(() => assertManifest(manifest({ teacher_llm: bad }))).toThrow(/teacher_llm\.plans/);
  });

  it("rejects a reflection with a fractional step or a non-text lesson", () => {
    const frac = structuredClone(trace);
    (frac.reflections[0] as Reflection).step = 1.5;
    expect(() => assertManifest(manifest({ teacher_llm_reflexion: frac }))).toThrow(/reflections\[0\]/);
    const nonText = structuredClone(trace) as unknown as { reflections: { lesson: unknown }[] };
    (nonText.reflections[1] as { lesson: unknown }).lesson = { html: "<b>" };
    expect(() => assertManifest(manifest({ teacher_llm_reflexion: nonText }))).toThrow(/reflections\[1\]/);
  });
});
