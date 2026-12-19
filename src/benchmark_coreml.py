"""Step 6 (Part A): time Core ML inference per compute unit, next to PyTorch on mps.

Run it in the conversion environment, after src/convert_coreml.py:
    .venv-coreml/bin/python src/benchmark_coreml.py
    .venv-coreml/bin/python src/benchmark_coreml.py --model models/DepthAnythingV2Small.mlpackage \
                                                    --model models/DepthAnythingV2Small_int8.mlpackage
To time PyTorch with the main pipeline's torch (the main .venv has no coremltools):
    .venv/bin/python src/benchmark_coreml.py --pytorch-only

Each run appends one section with a table to outputs/benchmark.md.

What is timed: ONLY the model call (Core ML predict(), or the PyTorch forward pass
plus waiting for the GPU to finish). Loading the photo, resizing it and loading the
model happen before the timer starts. Every setting gets WARMUP untimed runs first
(the first runs pay one-time costs: compiling for the chip, allocating memory), then
RUNS timed runs; we report the median (robust to a few unlucky runs) plus min/max.
"""

import argparse
import platform
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = PROJECT_ROOT / "samples" / "home_office.png"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "DepthAnythingV2Small.mlpackage"
BENCH_FILE = PROJECT_ROOT / "outputs" / "benchmark.md"
INPUT_SIZE = 518
WARMUP = 5
RUNS = 50

# Which chips Core ML may use. The CPU is always allowed as a fallback.
COMPUTE_UNIT_NAMES = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]


def time_runs(run_once) -> list[float]:
    """Call run_once() WARMUP times untimed, then RUNS times timed. Returns ms."""
    for _ in range(WARMUP):
        run_once()
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        run_once()
        times.append((time.perf_counter() - start) * 1000)
    return times


def bench_coreml(model_path: Path, image: Image.Image) -> list[dict]:
    import coremltools as ct  # imported here so --pytorch-only works without it

    resized = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)  # outside the timer
    weights = "int8 weights" if "int8" in model_path.name else "float16"
    rows = []
    for name in COMPUTE_UNIT_NAMES:
        start = time.perf_counter()
        mlmodel = ct.models.MLModel(str(model_path), compute_units=getattr(ct.ComputeUnit, name))
        load_s = time.perf_counter() - start
        times = time_runs(lambda: mlmodel.predict({"image": resized}))
        rows.append(row(f"Core ML ({model_path.name})", weights, name, times, load_s))
        print_row(rows[-1])
    return rows


def bench_pytorch(image: Image.Image) -> list[dict]:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    if not torch.backends.mps.is_available():
        print("mps not available: skipping PyTorch")
        return []
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    pixels = processor(images=image, return_tensors="pt")["pixel_values"].to("mps")
    start = time.perf_counter()
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to("mps").eval()
    load_s = time.perf_counter() - start

    def run_once():
        with torch.no_grad():
            model(pixel_values=pixels)
        torch.mps.synchronize()  # GPU work runs in the background: wait for it

    times = time_runs(run_once)
    shape = "x".join(map(str, pixels.shape[-2:]))
    result = row(f"PyTorch {torch.__version__} (input {shape})", "float32", "mps", times, load_s)
    print_row(result)
    return [result]


def row(engine, precision, units, times, load_s) -> dict:
    return {
        "engine": engine,
        "precision": precision,
        "units": units,
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "load": load_s,
    }


def print_row(r: dict) -> None:
    print(f"{r['engine']:<52} {r['units']:<12} median {r['median']:7.2f} ms "
          f"(min {r['min']:.2f}, max {r['max']:.2f}), load {r['load']:.2f} s")


def chip_name() -> str:
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.machine()


def append_section(rows: list[dict], image_path: Path, image: Image.Image) -> None:
    """Append one section (conditions + table) to outputs/benchmark.md."""
    has_coreml = any(r["engine"].startswith("Core ML") for r in rows)
    has_pytorch = any(r["engine"].startswith("PyTorch") for r in rows)
    title = " vs ".join(n for n, has in (("Core ML", has_coreml), ("PyTorch", has_pytorch)) if has)

    fastest = min(rows, key=lambda r: r["median"])
    lines = [
        "",
        f"## {title}: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- Machine: {chip_name()}, macOS {platform.mac_ver()[0]}",
        f"- Image: {image_path.name} ({image.size[0]}x{image.size[1]}), model input "
        f"{INPUT_SIZE}x{INPUT_SIZE}, batch 1",
        f"- Timing: {WARMUP} untimed warm-up runs, then {RUNS} timed runs; "
        "model call only (no image loading/resizing, no model loading)",
    ]
    if has_coreml:
        import coremltools as ct

        lines.append(
            f"- Core ML: coremltools {ct.__version__} Python `predict()` (includes a small "
            "Python-to-Core ML conversion overhead); ML Program, deployment target iOS26/visionOS26"
        )
    if has_pytorch:
        lines.append("- PyTorch: forward pass on mps + `torch.mps.synchronize()`")
    lines += [
        "- Load (s): time to create the model object"
        + (" (Core ML: includes compiling for the chip)" if has_coreml else ""),
        "",
        "| Engine | Precision | Compute units | Median (ms) | Min (ms) | Max (ms) | Load (s) |",
        "|--------|-----------|---------------|-------------|----------|----------|----------|",
    ]
    for r in rows:
        name = f"**{r['units']}**" if r is fastest else r["units"]
        lines.append(f"| {r['engine']} | {r['precision']} | {name} | {r['median']:.2f} "
                     f"| {r['min']:.2f} | {r['max']:.2f} | {r['load']:.2f} |")
    lines.append("")
    BENCH_FILE.parent.mkdir(exist_ok=True)
    with BENCH_FILE.open("a") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Appended a table to {BENCH_FILE.relative_to(PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Core ML compute units vs PyTorch mps.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--model", type=Path, action="append",
                        help="an .mlpackage to time (repeatable; default: the float16 model)")
    parser.add_argument("--pytorch-only", action="store_true", help="time only PyTorch on mps")
    parser.add_argument("--no-pytorch", action="store_true", help="time only Core ML")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    np.random.seed(0)

    rows = []
    if not args.pytorch_only:
        for model_path in args.model or [DEFAULT_MODEL]:
            if not model_path.exists():
                raise SystemExit(f"{model_path} not found. Run src/convert_coreml.py first.")
            rows += bench_coreml(model_path, image)
    if not args.no_pytorch:
        rows += bench_pytorch(image)

    if rows:
        append_section(rows, args.image, image)


if __name__ == "__main__":
    main()
