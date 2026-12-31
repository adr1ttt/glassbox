import { defineConfig } from "vitest/config";

export default defineConfig({
  // relative asset paths so the build works from a GitHub Pages subpath
  base: "./",
  worker: { format: "es" },
  test: {
    include: ["test/**/*.test.ts"],
    testTimeout: 30000,
  },
});
