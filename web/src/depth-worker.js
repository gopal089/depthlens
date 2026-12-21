// Runs Depth Anything V2 Small in a Web Worker (a background thread), so the page
// stays smooth while the model works. Everything here happens on the visitor's device.
import { AutoModelForDepthEstimation, AutoProcessor, env, RawImage } from "@huggingface/transformers";

const MODEL_ID = "onnx-community/depth-anything-v2-small";
env.allowLocalModels = false; // always fetch the model from Hugging Face

let loaded = null; // { engine, model, processor }
let forceWasm = false; // set by the page after WebGPU has failed, or by ?engine=wasm

/** WebGPU needs a real graphics adapter, not only the API. */
async function findWebGPU() {
  if (forceWasm) return null;
  try {
    return (await navigator.gpu?.requestAdapter()) ?? null;
  } catch {
    return null;
  }
}

async function load(engine) {
  let dtype = "q8"; // WASM: 8-bit weights, 27 MB
  if (engine === "webgpu") {
    const adapter = await findWebGPU();
    dtype = adapter?.features.has("shader-f16") ? "fp16" : "fp32"; // 50 MB or 99 MB
  }
  const progress_callback = (event) => {
    if (event.status === "progress" && event.file.endsWith(".onnx")) {
      postMessage({ type: "progress", loaded: event.loaded, total: event.total });
    }
  };
  const [processor, model] = await Promise.all([
    AutoProcessor.from_pretrained(MODEL_ID),
    AutoModelForDepthEstimation.from_pretrained(MODEL_ID, { device: engine, dtype, progress_callback }),
  ]);
  loaded = { engine, model, processor };
}

async function predict(image) {
  const { model, processor } = loaded;
  const { predicted_depth: output } = await model(await processor(image));
  const [height, width] = output.dims.slice(-2);
  const depth = Float32Array.from(output.data);

  // A real photo never has the same depth everywhere. The visionOS simulator's GPU
  // once returned all zeros, so the same check protects this page.
  let lo = Infinity;
  let hi = -Infinity;
  for (const d of depth) {
    if (!Number.isFinite(d)) throw new Error("The model returned invalid depth values");
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  if (!(hi > lo)) throw new Error("The model returned the same depth everywhere");
  return { depth, width, height };
}

async function estimate({ pixels, width, height }) {
  const image = new RawImage(new Uint8ClampedArray(pixels), width, height, 4).rgb();
  if (!loaded) await load((await findWebGPU()) ? "webgpu" : "wasm");
  postMessage({ type: "running", engine: loaded.engine });
  const start = performance.now();
  const result = await predict(image);
  return { ...result, engine: loaded.engine, ms: performance.now() - start };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "check") {
      forceWasm = data.forceWasm;
      postMessage({ type: "engine", engine: (await findWebGPU()) ? "webgpu" : "wasm" });
    } else {
      const result = await estimate(data);
      postMessage({ type: "result", ...result }, [result.depth.buffer]);
    }
  } catch (error) {
    console.error(error);
    postMessage({ type: "error", message: String(error?.message ?? error) });
  }
};
