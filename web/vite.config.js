import { defineConfig } from "vite";

// These two headers let the browser use several processor cores for the WASM engine.
// Render sends the same ones in production (see render.yaml).
const headers = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  worker: { format: "es" },
  server: { headers },
  preview: { headers },
});
