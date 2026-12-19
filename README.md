# DepthLens

> Turn any 2D photo into a 3D scene you can step into on Apple Vision Pro.

## Why I built this

_TODO: What problem or curiosity led you here? What did you want to learn?_

## How it works

_TODO: Describe the pipeline step by step, for example:_

1. Take a normal 2D photo.
2. Estimate how far away each pixel is (a "depth map") with an AI model.
3. Turn the photo + depth map into a 3D mesh.
4. View the 3D scene in a visionOS app.

## Demo

_TODO: Add a screenshot, GIF or video link here._

## Tech stack

- **Python 3.12** for the depth pipeline
- _TODO: PyTorch, Hugging Face transformers, depth model name_
- _TODO: Swift / SwiftUI / RealityKit for the visionOS app_

## Convert the depth model to Core ML (Step 6, Part A)

The conversion uses its own environment, `.venv-coreml`, because coremltools 9.0 is
tested with torch 2.7.0 while the main pipeline uses torch 2.16 (details in
`requirements-coreml.txt`).

```bash
python3.12 -m venv .venv-coreml
.venv-coreml/bin/pip install -r requirements-coreml.txt
.venv-coreml/bin/python src/convert_coreml.py --int8   # -> models/*.mlpackage (float16 + int8 weights)
.venv-coreml/bin/python src/validate_coreml.py         # Core ML vs PyTorch -> outputs/coreml_vs_pytorch.png
.venv-coreml/bin/python src/benchmark_coreml.py        # timings -> outputs/benchmark.md
.venv/bin/python src/benchmark_coreml.py --pytorch-only  # PyTorch mps with the main torch, for comparison
```

The Core ML model takes a 518x518 RGB image (normalisation is built in) and returns
relative depth of shape (1, 518, 518). `models/` is git-ignored (float16: 49.6 MB,
int8 weights: 25.1 MB), so re-run the conversion after cloning.

Measured on an Apple M5 (macOS 27.2, median of 50 runs, model call only):

| Model | Hardware | Median |
|-------|----------|--------|
| Core ML float16 | Neural Engine (`CPU_AND_NE`) | 45.8 ms |
| Core ML int8 weights | Neural Engine (`CPU_AND_NE`) | 44.7 ms |
| PyTorch 2.16, float32 | GPU (`mps`) | 53.5 ms |

Core ML matches PyTorch closely on `home_office.png` (Pearson r 0.99999 for float16,
0.99994 for int8, after scaling both depth maps to 0..1).

## Results

_TODO: Before/after images, what worked well, what didn't, and what you learned._
