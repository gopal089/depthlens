# DepthLens

> Turn a single 2D photo into a 3D scene you can look around in a visionOS volume.

## Why I built this

> **TODO (Gopal, please rewrite in your own words):** what problem or curiosity led
> you here, and what you wanted to learn.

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
    H -. in progress, branch part-b-coreml-app .-> G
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
4. **visionOS app** (`DepthLens/`): shows the `.usdz` in a volumetric window; drag
   to rotate.
5. **Core ML** (`src/convert_coreml.py` etc.): the depth model converted to a
   Core ML `.mlpackage`, checked against PyTorch and benchmarked on the Mac.
   Running it *inside* the app is work in progress on the branch
   `part-b-coreml-app` (see Limitations).

## Demo

> **TODO (Gopal):** add your screen recording / video link here.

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
comparable with the simulator timings mentioned under Limitations.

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
- **Core ML in the simulator (branch `part-b-coreml-app`).** In the simulator, Core
  ML with GPU compute units (`.all`, `.cpuAndGPU`) returned all zeros, so the app
  uses CPU-only there. The headset path (`.all`, which may use the Neural Engine) is
  untested.
- **Simulator timings are not comparable.** Core ML CPU-only timings in the
  simulator (about 0.55 s per depth map) run on the Mac's CPU through the simulator.
  They cannot be compared with the PyTorch GPU (mps) timing above, nor with a
  headset.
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

The app shows `DepthLens/DepthLens/Resources/home_office.usdz`. After re-running
`src/mesh.py`, copy the new file there:

```bash
cp outputs/home_office.usdz DepthLens/DepthLens/Resources/home_office.usdz
```

Then open `DepthLens/DepthLens.xcodeproj` in Xcode, choose the **Apple Vision Pro**
simulator and press Run, or build from the command line:

```bash
xcodebuild -project DepthLens/DepthLens.xcodeproj -scheme DepthLens -destination 'platform=visionOS Simulator,name=Apple Vision Pro,OS=27.3' build
```

## Tech stack

- **Python 3.12**: PyTorch 2.16 (mps), Hugging Face transformers 5.27.1, NumPy,
  Pillow, Matplotlib, usd-core 26.11 (Pixar OpenUSD, writes the `.usdz`)
- **Model**: Depth Anything V2 Small (about 24.8 M parameters)
- **Core ML conversion**: coremltools 9.0 with torch 2.7.0 and NumPy 2.3.5 in a
  separate environment
- **App**: Swift, SwiftUI, RealityKit, visionOS 27.3, Xcode 27.3

## What I'd do next

- Finish running the Core ML model inside the app and building the mesh in Swift
  (branch `part-b-coreml-app`), so any photo can be turned into 3D on the device.
- Test on a real Vision Pro and measure the Neural Engine path there.
- Let the user pick their own photo, and handle non-square photos without
  stretching.
- Try a metric-depth model so distances are in real metres.
- Fill holes behind objects (for example with image inpainting).
- Validate on more photos than one.

## Results and lessons

> **TODO (Gopal):** what worked well, what didn't, and what you learned.
