// Page logic: shows the sample straight away, then handles uploads and the controls.
import "@fontsource/barlow/latin-400.css";
import "@fontsource/barlow/latin-500.css";
import "@fontsource/barlow/latin-600.css";
import "./style.css";
import { buildBackdrop } from "./backdrop.js";
import { paintDepth } from "./colormap.js";
import { buildMesh, normalizeDepth, resizeDepth, STRIDE } from "./depth-mesh.js";
import { Viewer } from "./viewer.js";

const BASE = import.meta.env.BASE_URL; // the site may live in a folder, such as /depthlens/ on GitHub Pages
const SAMPLE = { photo: `${BASE}sample/home_office.png`, depth: `${BASE}sample/home_office_depth_554x554.f32`, width: 554, height: 554 };
const MAX_GRID_SIDE = 640; // depth map size for uploads: at most 320 x 320 points
const MAX_TEXTURE_SIDE = 2048; // photo detail on the mesh
const ENGINES = { webgpu: "WebGPU (graphics chip)", wasm: "WASM (processor)" };

const $ = (id) => document.getElementById(id);
const ui = {
  strength: $("strength"), depthToggle: $("depth-toggle"), download: $("download"), upload: $("upload"),
  file: $("file"), status: $("status"), statusText: $("status-text"), progress: $("progress"),
  engine: $("engine"), sample: $("sample"), stage: $("stage"),
};

let viewer;
let current = { name: "home_office" };
let busy = false;
let engine = null; // "webgpu" or "wasm"

// ---- Small helpers ------------------------------------------------------------------

function setStatus(text, { progress = null, error = false } = {}) {
  ui.status.hidden = !text;
  ui.status.classList.toggle("error", error);
  ui.statusText.textContent = text ?? "";
  ui.progress.hidden = progress === null;
  if (progress === "waiting") ui.progress.removeAttribute("value"); // moving bar
  else if (progress !== null) ui.progress.value = progress;
}

function setBusy(on) {
  busy = on;
  for (const button of [ui.upload, ui.sample, ui.download, ui.depthToggle, ui.strength]) button.disabled = on;
}

function drawToCanvas(image, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff"; // behind transparent PNGs
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas;
}

/** Build the 3D scene from a photo and its depth, and let it swell out of the page. */
function showScene(photo, depth, width, height) {
  const mesh = buildMesh(depth, width, height);
  const front = { data: mesh, photo, depthMap: paintDepth(normalizeDepth(depth), width, height) };
  viewer.setMesh(front, makeBackdrop(photo, depth, width, height), { strength: viewer.calm ? 1 : 0 });
  ui.strength.value = 1;
  setDepthView(false);
  viewer.reveal(1);
  return mesh;
}

/** The blurred layer that shows through where the camera never saw anything. */
function makeBackdrop(photo, depth, width, height) {
  const small = document.createElement("canvas");
  small.width = Math.ceil(width / STRIDE);
  small.height = Math.ceil(height / STRIDE);
  const ctx = small.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(photo, 0, 0, small.width, small.height);
  const { mesh, colours, cols, rows } = buildBackdrop(depth, width, height, ctx.getImageData(0, 0, small.width, small.height).data);
  ctx.putImageData(new ImageData(colours, cols, rows), 0, 0);
  return { data: mesh, photo: small, depthMap: paintDepth(mesh.nearness, cols, rows) };
}

function setDepthView(on) {
  viewer.showDepth(on);
  ui.depthToggle.setAttribute("aria-pressed", on);
  ui.depthToggle.textContent = on ? "Show photo" : "Show depth map";
}

function describeEngine() {
  if (engine) ui.engine.textContent = `Runs on ${ENGINES[engine]}.`;
}

// ---- The sample: precomputed depth, no model needed ----------------------------------

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
}

async function showSample() {
  const [photo, depth] = await Promise.all([
    fetchOk(SAMPLE.photo).then((r) => r.blob()).then((b) => createImageBitmap(b)),
    fetchOk(SAMPLE.depth).then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)),
  ]);
  const mesh = showScene(drawToCanvas(photo, MAX_TEXTURE_SIDE), depth, SAMPLE.width, SAMPLE.height);
  current = { name: "home_office" };
  ui.sample.hidden = true;
  describeEngine();
  document.documentElement.dataset.ready = `${mesh.vertexCount},${mesh.triangleCount},${mesh.cutTriangles}`;
}

// ---- Your own photo: the model runs in a background worker ----------------------------

let worker;
let finishEstimate = null; // { resolve, reject } while a photo is being processed

function startWorker(forceWasm) {
  worker?.terminate();
  worker = new Worker(new URL("./depth-worker.js", import.meta.url), { type: "module" });
  worker.onmessage = onWorkerMessage;
  worker.onerror = (event) => finishEstimate?.reject(new Error(event.message || "The model could not start"));
  worker.postMessage({ type: "check", forceWasm });
}

function onWorkerMessage({ data }) {
  switch (data.type) {
    case "engine":
      engine = data.engine;
      if (!busy) describeEngine();
      break;
    case "progress": {
      const mb = (bytes) => Math.round(bytes / 1e6);
      if (data.loaded >= data.total) setStatus("Preparing the model…", { progress: "waiting" });
      else setStatus(`Downloading the depth model: ${mb(data.loaded)} of ${mb(data.total)} MB. This happens once.`, { progress: data.loaded / data.total });
      break;
    }
    case "running":
      setStatus("Estimating depth…", { progress: "waiting" });
      break;
    case "result":
      finishEstimate?.resolve(data);
      break;
    case "error":
      finishEstimate?.reject(new Error(data.message));
      break;
  }
}

function askWorker(canvas) {
  const { width, height } = canvas;
  const pixels = canvas.getContext("2d").getImageData(0, 0, width, height).data.buffer;
  return new Promise((resolve, reject) => {
    finishEstimate = { resolve, reject };
    worker.postMessage({ type: "estimate", pixels, width, height }, [pixels]);
  });
}

async function estimateDepth(canvas) {
  try {
    return await askWorker(canvas);
  } catch (error) {
    if (engine !== "webgpu") throw error;
    // A failed WebGPU start leaves the AI engine unusable, so WASM needs a new worker.
    console.warn("WebGPU failed, trying WASM instead:", error);
    setStatus("WebGPU did not work here. Switching to WASM…", { progress: "waiting" });
    startWorker(true);
    return askWorker(canvas);
  }
}

// Adding ?engine=wasm to the address forces the slower engine, for testing.
startWorker(new URLSearchParams(location.search).get("engine") === "wasm");

async function openPhoto(file) {
  if (busy || !file) return;
  setBusy(true);
  try {
    let bitmap;
    try {
      bitmap = await createImageBitmap(file); // also applies the phone's rotation tag
    } catch {
      setStatus("This browser cannot open that file. Try a JPG or PNG photo.", { error: true });
      return;
    }
    if (Math.min(bitmap.width, bitmap.height) < 32) {
      setStatus("That picture is too small. Try one at least 32 pixels wide and tall.", { error: true });
      return;
    }
    const photo = drawToCanvas(bitmap, MAX_TEXTURE_SIDE);
    const grid = drawToCanvas(bitmap, MAX_GRID_SIDE);
    bitmap.close();

    setStatus("Getting the depth model ready…", { progress: "waiting" });
    const result = await estimateDepth(grid);
    const depth = resizeDepth(result.depth, result.width, result.height, grid.width, grid.height);
    showScene(photo, depth, grid.width, grid.height);
    current = { name: file.name.replace(/\.[^.]+$/, "") || "photo" };
    ui.sample.hidden = false;
    ui.engine.textContent = `Ran on ${ENGINES[result.engine]} in ${(result.ms / 1000).toFixed(1)} seconds.`;
    setStatus(null);
  } catch (error) {
    console.error(error);
    setStatus("The depth model could not run. Check your connection and try again, or use a recent version of Chrome, Edge or Safari.", { error: true });
  } finally {
    finishEstimate = null;
    setBusy(false);
  }
}

// ---- Controls -----------------------------------------------------------------------

ui.upload.addEventListener("click", () => ui.file.click());
ui.file.addEventListener("change", () => {
  openPhoto(ui.file.files[0]);
  ui.file.value = ""; // so the same photo can be chosen again
});
ui.stage.addEventListener("dragover", (e) => e.preventDefault());
ui.stage.addEventListener("drop", (e) => {
  e.preventDefault();
  openPhoto(e.dataTransfer.files[0]);
});
ui.strength.addEventListener("input", () => {
  viewer.stopMotion();
  viewer.applyStrength(Number(ui.strength.value));
});
ui.depthToggle.addEventListener("click", () => setDepthView(ui.depthToggle.getAttribute("aria-pressed") !== "true"));
ui.sample.addEventListener("click", () => {
  setStatus(null);
  showSample().catch(sampleFailed);
});
ui.download.addEventListener("click", async () => {
  ui.download.disabled = true;
  try {
    viewer.stopMotion();
    const { makeGlb } = await import("./export-glb.js");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await makeGlb(viewer));
    link.download = `${current.name}-depthlens.glb`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  } catch (error) {
    console.error(error);
    setStatus("The 3D model could not be saved. Try again.", { error: true });
  } finally {
    ui.download.disabled = false;
  }
});
$("how").addEventListener("click", () => $("how-dialog").showModal());

function sampleFailed(error) {
  console.error(error);
  setStatus("The sample scene did not load. Reload the page to try again.", { error: true });
}

try {
  viewer = new Viewer($("scene"));
  viewer.onTurned = (turned) => $("gap-note").classList.toggle("shown", turned);
  showSample().catch(sampleFailed);
} catch (error) {
  console.error(error);
  setBusy(true);
  setStatus("This browser cannot draw 3D (WebGL is off). Try a recent version of Chrome, Edge, Firefox or Safari.", { error: true });
}
