# DepthLens

> Turn a single 2D photo into a 3D scene you can look around in a visionOS volume.

## Why I built this

I wanted a project that brings together two things I had never worked on: AI and 3D. I was also curious about Apple Vision Pro. How does a headset show a scene you can look around in, and could one ordinary photo be enough to make one?

DepthLens was my way to find out. I built it step by step to learn the whole path from a photo to a 3D scene: how a depth model guesses distance from a single image, how depth turns into 3D points, how points become a mesh, and how to run the same model on Apple chips (Core ML) and inside a web browser.

## How it works

```mermaid
flowchart LR
    A[Photo<br/>samples/home_office.png] --> B[Depth Anything V2 Small<br/>relative depth map]
    B --> C[Pinhole back-projection<br/>60° field of view, distances 1–5]
    C --> D[Point cloud<br/>.ply]
    C --> E[Textured grid mesh<br/>cut at big depth jumps]
    E --> F[.usdz]
    F --> G[visionOS app<br/>volume, drag to rotate]

    B -. Core ML path .-> H[convert_coreml.py<br/>.mlpackage, float16 / int8]
    H -. validate + benchmark .-> I[validate_coreml.py<br/>benchmark_coreml.py]
    H -. int8 model bundled in the app .-> J[In the app: Core ML depth<br/>→ Swift mesh → RealityKit]
    J --> G
```

1. **Depth** (`src/depth.py`): Depth Anything V2 Small (Hugging Face
   `depth-anything/Depth-Anything-V2-Small-hf`) estimates a *relative* depth value
   for every pixel (bigger = nearer).
2. **Point cloud** (`src/pointcloud.py`): relative depth is mapped to distances from
   1 to 5 (blended in inverse distance), then each pixel is placed in 3D with a
   pinhole camera model with an assumed 60° horizontal field of view.
3. **Mesh** (`src/mesh.py`): every 2nd pixel (stride 2) becomes a vertex; each 2×2
   square becomes two triangles; triangles whose corners differ in depth by more
   than 15 % are cut, so separate objects are not joined by stretched "rubber
   sheets". The photo is the texture, shown unlit. Exported as `.usdz`.
4. **Core ML** (`src/convert_coreml.py` etc.): the depth model converted to a
   Core ML `.mlpackage`, checked against PyTorch and benchmarked on the Mac.
5. **visionOS app** (`DepthLens/`): makes the 3D scene by itself. It runs the
   bundled int8 Core ML model on the bundled photo (`DepthEstimator.swift`), builds
   the mesh in Swift with the same maths and constants as Python
   (`DepthMesh.swift`, off the main thread), and shows it in a volumetric window with
   the photo as an unlit texture (`GeneratedScene.swift`). A switch at the bottom
   shows the Python-made `.usdz` instead, for comparison. Drag to rotate.

## Demo

**visionOS app.** The app runs the depth model on a bundled photo, builds the mesh in
Swift and shows it in a volume. Recorded in the visionOS 27.3 *simulator*, not on a
real Vision Pro.

[![The DepthLens visionOS app in the simulator: a room made from one photo turns left and right](docs/demo/visionos-simulator.gif)](docs/demo/visionos-simulator.mp4)

[Watch the 30-second video](docs/demo/visionos-simulator.mp4) (real time, from launch)

**Web demo: [gopal089.github.io/depthlens](https://gopal089.github.io/depthlens/)**

The same pipeline in a browser (`web/`): rotate the sample scene straight away, or try
your own photo, which never leaves your device.

## Results

All numbers are for `samples/home_office.png` (554×554) on an Apple M5 Mac
(macOS 27.2.1), from `outputs/benchmark.md` and the files in `outputs/`.

| What | Result | Conditions |
|------|--------|------------|
| PyTorch depth inference | 0.054 s | `src/depth.py`: torch 2.16, mps (Mac GPU), float32, model input 518×518, one timed run after one warm-up run |
| PyTorch depth inference | 53.5 ms median | `src/benchmark_coreml.py --pytorch-only`: torch 2.16, mps, float32, 518×518, 5 warm-up + 50 timed runs |
| Point cloud | 306,916 points | one point per pixel (554 × 554) |
| Mesh vertices | 76,402 | stride 2 (277 × 277 grid), unused vertices removed |
| Mesh triangles | 149,177 | of 152,352 grid triangles |
| Triangles cut | 3,175 (2.08 %) | `MAX_DEPTH_JUMP = 0.15` |
| `.usdz` size | 2.8 MB (2,797,640 bytes) | mesh + photo texture |
| Core ML vs PyTorch, float16 | Pearson r 0.99999, mean abs. diff 0.0012 | both depth maps scaled to 0..1; Core ML on `ALL` compute units |
| Core ML vs PyTorch, int8 weights | Pearson r 0.99994, mean abs. diff 0.0016 | same |
| Core ML float16 | 49.6 MB, 45.8 ms median | Neural Engine (`CPU_AND_NE`), coremltools 9.0 Python `predict()`, 5 warm-up + 50 timed runs |
| Core ML int8 weights | 25.1 MB, 44.7 ms median | same |

The Core ML and PyTorch Mac timings above were measured the same way (same input
size, warm-up, 50 runs), so they can be compared with each other. They are **not**
comparable with the simulator timings below.

### Part B: the pipeline inside the visionOS app

**Swift mesh vs Python mesh, same input.** Both were given the *same* 554×554 depth
map (`outputs/home_office_depth.npy`, exported by `src/export_depth_raw.py`); the
Swift test `DepthMeshTests` compares the results.

| Same 554×554 depth map | Vertices | Triangles | Triangles cut |
|---|---|---|---|
| Python (`src/mesh.py`) | 76,402 | 149,177 | 3,175 of 152,352 (2.08 %) |
| Swift (`DepthMesh.swift`) | 76,402 | 149,177 | 3,175 of 152,352 (2.08 %) |

Identical counts; the first and last triangles are the same, and the 3D points agree
to within 0.00001.

**The app's own result (shown separately, not comparable 1:1).** In the app, Core ML
returns a 518×518 depth map (the model's fixed input size), not 554×554. With stride
2 that is a 259×259 grid instead of 277×277, so there are fewer vertices. The depth
values also differ slightly (min/max/mean within 0.5–0.7 % of Python for the same
model), because Core ML shrinks the photo to 518×518 with a different resize filter
than Python's PIL.

| App, 518×518 depth map | Vertices | Triangles | Triangles cut |
|---|---|---|---|
| visionOS app | 66,900 | 130,049 | 3,079 of 133,128 (2.31 %) |

**Simulator timings: simulator-only, Debug build.** Measured in the visionOS 27.3
simulator on an Apple M5 Mac. Core ML runs on the Mac's CPU there (`.cpuOnly`, see
Limitations). These are **not** headset timings and **not** comparable with the Mac
benchmarks above.

| Step (simulator-only, Debug build) | Time |
|---|---|
| Core ML depth, median of 5 runs after the first | 552 ms |
| Core ML depth, first run on launch (incl. the `.all` attempt, model reload and `.cpuOnly` retry) | 1,506 ms |
| Mesh build in Swift (off the main thread) | 97–138 ms |

### How small can the depth model get?

I compared six Core ML versions of the depth model, from 16 bits down to 4 bits per
weight, on one Apple M5 Mac with 9 photos.

- **8 bits works.** Both 8-bit versions are half the size (25 MB instead of 50 MB) and give
  almost the same depth as the original model.
- **Fewer bits did not work.** The 6-bit version and both 4-bit versions failed the accuracy
  limit.
- **Recommended: the 8-bit palette version.** It is almost exactly the same size as int8, the
  version in the app today. It is about 6% faster on the Neural Engine setting, but needs 7 MB
  more memory. The app still uses int8.

Speed and memory were measured in Python on the Mac, not inside the app or on a Vision Pro.

[Read the full report](docs/compression-study.md), with the chart, all the numbers and the limits.

## Limitations

- **Relative depth.** The model says what is nearer or farther, not how many
  metres away it is. The "1 to 5" distances are a made-up range, so the 3D units
  are made up too.
- **Assumed camera.** The 60° field of view and a centred optical axis are
  guesses; the real camera of the photo is unknown.
- **No hidden surfaces.** One photo shows only the front of things; anything behind
  an object is missing (holes where triangles were cut).
- **Simulator only.** The app has only been run in the visionOS 27.3 simulator,
  never on a real Vision Pro.
- **Core ML GPU path in the simulator returns zeros.** In the visionOS 27.3
  simulator, Core ML with `.all` or `.cpuAndGPU` returned a depth map of all zeros.
  The app asks for `.all`; when the output is flat (all one value) it automatically
  retries once with `.cpuOnly`, logs it, and shows it in the on-screen caption. So in
  the simulator the app effectively runs CPU-only. On a headset the same code asks
  for `.all` (which may use the Neural Engine); **whether that works there is
  untested.**
- **Simulator timings are not comparable.** The in-app timings (about 0.55 s per
  depth map, Debug build) run on the Mac's CPU through the simulator. They cannot be
  compared with the PyTorch GPU (mps) or Core ML Neural Engine timings measured on
  the Mac, nor with a headset.
- **Square input.** The Core ML model takes a fixed 518×518 image; non-square
  photos are stretched.

## How to run

### 1. Python pipeline (main `.venv`)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/depth.py        # -> outputs/home_office_depth.npy (+ previews, benchmark row)
.venv/bin/python src/pointcloud.py   # -> outputs/home_office.ply (+ previews)
.venv/bin/python src/mesh.py         # -> outputs/home_office.usdz (+ preview)
```

### 2. Core ML conversion (separate `.venv-coreml`)

The conversion uses its own environment because coremltools 9.0 is tested with
torch 2.7.0 while the main pipeline uses torch 2.16 (details in
`requirements-coreml.txt`).

```bash
python3.12 -m venv .venv-coreml
.venv-coreml/bin/pip install -r requirements-coreml.txt
.venv-coreml/bin/python src/convert_coreml.py --int8   # -> models/*.mlpackage (float16 + int8 weights)
.venv-coreml/bin/python src/validate_coreml.py         # Core ML vs PyTorch -> outputs/coreml_vs_pytorch.png
.venv-coreml/bin/python src/benchmark_coreml.py        # timings -> outputs/benchmark.md
.venv/bin/python src/benchmark_coreml.py --pytorch-only  # PyTorch mps with the main torch, for comparison
```

`models/` is git-ignored, so re-run the conversion after cloning.

### 3. visionOS app (Xcode 27.3, visionOS 27.3 simulator)

The app makes its scene from `DepthLens/DepthLens/Resources/home_office.png` with the
bundled model `DepthLens/DepthLens/CoreML/DepthAnythingV2Small.mlpackage` (the int8
model from step 2, about 25 MB, committed). The switch at the bottom shows
"Generated (Core ML)" or "Prebuilt .usdz". The prebuilt one is
`DepthLens/DepthLens/Resources/home_office.usdz`; after re-running `src/mesh.py`,
copy the new file there:

```bash
cp outputs/home_office.usdz DepthLens/DepthLens/Resources/home_office.usdz
```

Then open `DepthLens/DepthLens.xcodeproj` in Xcode, choose the **Apple Vision Pro**
simulator and press Run, or build from the command line:

```bash
xcodebuild -project DepthLens/DepthLens.xcodeproj -scheme DepthLens -destination 'platform=visionOS Simulator,name=Apple Vision Pro,OS=27.3' build
```

Run the Swift tests (mesh parity with Python, Core ML fallback):

```bash
xcodebuild test -project DepthLens/DepthLens.xcodeproj -scheme DepthLens -destination 'platform=visionOS Simulator,name=Apple Vision Pro,OS=27.3'
```

The parity test reads fixtures made by `src/export_depth_raw.py`; re-run it after
changing the Python mesh code:

```bash
.venv/bin/python src/export_depth_raw.py
```

Debug builds can print the depth and mesh numbers to the console when launched with
`-selfCheck` (add it in Xcode under Scheme → Run → Arguments, or after installing):

```bash
xcrun simctl launch --console-pty booted com.gopal.DepthLens -selfCheck
```

### 4. Web demo (Node 22.12 or newer)

```bash
cd web
npm ci
npm run dev    # then open the address it prints
npm test       # checks the JavaScript mesh against Python
```

The page opens with `samples/home_office.png` and its precomputed depth, so no model is
needed for the first view. For your own photo it downloads
[Depth Anything V2 Small (ONNX)](https://huggingface.co/onnx-community/depth-anything-v2-small)
once and runs it with Transformers.js: on WebGPU when the browser has it (50 or 99 MB),
otherwise on WASM (27 MB, 8-bit weights, slower and with rougher edges).

`web/src/depth-mesh.js` uses the same constants as Python. From the same depth map both
give 76,402 vertices, 149,177 triangles and 3,175 cut.

Every push to `main` that changes `web/` is tested, built and published to GitHub Pages by
`.github/workflows/pages.yml` (static files only). `render.yaml` is an unused alternative
for hosting it on Render.

## Tech stack

- **Python 3.12**: PyTorch 2.16 (mps), Hugging Face transformers 5.27.1, NumPy,
  Pillow, Matplotlib, usd-core 26.11 (Pixar OpenUSD, writes the `.usdz`)
- **Model**: Depth Anything V2 Small (about 24.8 M parameters)
- **Core ML conversion**: coremltools 9.0 with torch 2.7.0 and NumPy 2.3.5 in a
  separate environment
- **Web demo**: plain JavaScript, three.js, Transformers.js (WebGPU / WASM), Vite
- **App**: Swift, SwiftUI, RealityKit, visionOS 27.3, Xcode 27.3

## What I'd do next

- Test on a real Vision Pro: check that `.all` (Neural Engine) gives correct depth
  there, and measure it.
- Let the user pick their own photo in the visionOS app, and handle non-square photos without
  stretching.
- Try a metric-depth model so distances are in real metres.
- Fill holes behind objects (for example with image inpainting).
- Validate on more photos than one.

## Results and lessons

**What worked well**

- **Same result in three languages.** Python, Swift and JavaScript build exactly the same mesh from the same depth map: 76,402 vertices, 149,177 triangles, 3,175 cut. Tests check this.
- **A smaller model with almost no loss.** Converting the model to Core ML with int8 weights halved its size (49.6 MB to 25.1 MB) while staying almost identical to PyTorch (Pearson r 0.99994), at 44.7 ms per photo on the Neural Engine.
- **AI in the browser.** The web demo runs the same model on the visitor's own device, and its depth matches Python closely (correlation 0.9997 on WebGPU).

**What didn't work, or is still limited**

- **One photo can't see behind things.** Turning the scene opens gaps behind objects. The web demo limits how far you can turn and fills gaps with a blurred guess, but that fill is invented, not real data.
- **Simulator problems.** In the visionOS simulator, Core ML on the GPU returned all zeros, so the app falls back to the CPU there. It has not been tested on a real headset.
- **Depth is only relative.** The model knows what is nearer or farther, not real distances, so flat walls can come out slightly curved.

**What I learned**

- **Check with numbers, not just by eye.** Matching vertex and triangle counts across languages caught mistakes a screenshot would hide. For example, saving the depth map as 16-bit instead of 32-bit changed the mesh by 2 triangles.
- **Small geometry details matter.** Putting a triangle's corners in the wrong order made the mesh face inwards, so it looked inside-out until I fixed the order.
- **Shrinking a model can be almost free.** Storing weights as int8 instead of float16 cut the size in half with almost no change in output.
- **Plan for hardware that fails.** Not every browser has WebGPU. When WebGPU failed to start, it also broke the fallback in the same background worker; starting a fresh worker fixed it.
- **Be honest about limits.** The demo labels simulator footage as simulator footage and explains the gaps, so nobody mistakes a limit for a bug.

## License

- **Code:** MIT, see [`LICENSE`](LICENSE).
- **Model:** [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)
  by the Depth Anything team, licensed under
  [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). This also covers the
  converted Core ML copy in this repository.
