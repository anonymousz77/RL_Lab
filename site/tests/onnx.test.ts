// The exported ONNX policies, run by ONNX Runtime's WebAssembly build on the TypeScript DoorKey
// port, must reproduce every recorded greedy episode (PyTorch policy on the Python environment)
// action for action: the same check live mode makes in the browser, over every task, layout
// and method in the export.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import * as ort from "onnxruntime-web/wasm";
import { describe, expect, it } from "vitest";
import { rollout } from "../src/demo/live.ts";
import { assertManifest } from "../src/demo/types.ts";

const DATA = resolve(import.meta.dirname, "../public/data");
const manifest: unknown = JSON.parse(readFileSync(resolve(DATA, "episodes.json"), "utf-8"));
assertManifest(manifest);
ort.env.wasm.numThreads = 1;

const cases = Object.entries(manifest.envs).flatMap(([task, env]) =>
  Object.entries(env.models).map(([method, model]) => ({ task, method, model, layouts: env.layouts })),
);

describe("ONNX policies on the TypeScript environment", () => {
  it("cover every method with recorded episodes", () => {
    expect(cases.length).toBeGreaterThan(0);
    for (const [task, env] of Object.entries(manifest.envs))
      for (const lay of env.layouts)
        for (const method of Object.keys(lay.episodes)) expect(env.models[method], `${task}/${method}`).toBeDefined();
  });

  it.each(cases)("$task / $method replays every recorded greedy episode", async ({ method, model, layouts }) => {
    const session = await ort.InferenceSession.create(readFileSync(resolve(DATA, model.file)), {
      executionProviders: ["wasm"],
    });
    try {
      for (const [i, lay] of layouts.entries()) {
        const recorded = lay.episodes[method]?.greedy.actions;
        if (!recorded) continue;
        const live = await rollout(ort, session, lay.layout, true, () => 0);
        expect(live, `layout ${i + 1} (seed ${lay.seed})`).toEqual(recorded);
      }
    } finally {
      await session.release();
    }
  });
});
