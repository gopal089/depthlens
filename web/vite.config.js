import { defineConfig } from "vite";

// These two headers let the browser use several processor cores for the WASM engine.
// GitHub Pages cannot send them, so there WASM runs on one core; WebGPU is not affected.
const headers = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  base: "./", // relative links, so the built site works at / and at /depthlens/
  worker: { format: "es" },
  server: { headers },
  preview: { headers },
});
