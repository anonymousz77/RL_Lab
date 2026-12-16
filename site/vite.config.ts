import { resolve } from "node:path";
import { defineConfig } from "vitest/config";
import { rlLabSite } from "./src/build/plugin.ts";

export default defineConfig({
  appType: "mpa",
  plugins: [rlLabSite()],
  build: {
    target: "es2022",
    rolldownOptions: {
      input: {
        main: resolve(import.meta.dirname, "index.html"),
        notFound: resolve(import.meta.dirname, "404.html"),
      },
    },
  },
  // onnxruntime-web finds its .wasm through import.meta.url; pre-bundling would break that in dev.
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  server: { port: 4110, strictPort: true },
  preview: { port: 4111, strictPort: true },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
    testTimeout: 120_000,
  },
});
