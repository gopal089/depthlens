"""Step 1 of DepthLens: estimate a depth map from a single photo.

Usage:
    .venv/bin/python src/depth.py                      # first image in samples/
    .venv/bin/python src/depth.py samples/my_photo.jpg # a specific image

Outputs (in outputs/):
    <name>_depth.npy        raw depth values (float32), used by Step 2
    <name>_depth_gray.png   grayscale preview (bright = near)
    <name>_depth_color.png  colored preview with matplotlib "inferno"
    benchmark.md            one row appended per run (inference time, device)
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def find_default_image() -> Path:
    """Return the first image in samples/ (alphabetical order)."""
    images = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise SystemExit(f"No images found in {SAMPLES_DIR}. Add a .png or .jpg file.")
    return images[0]


def pick_device() -> str:
    """Use the Mac GPU (Metal Performance Shaders) when available, else the CPU."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def wait_for_device(device: str) -> None:
    """GPU work runs in the background; wait until it is really finished."""
    if device == "mps":
        torch.mps.synchronize()


def normalize_to_uint8(depth: np.ndarray) -> np.ndarray:
    """Stretch depth values to 0..255 so they can be saved as an 8-bit image."""
    d_min, d_max = depth.min(), depth.max()
    scaled = (depth - d_min) / (d_max - d_min + 1e-8)  # now 0.0 .. 1.0
    return (scaled * 255).astype(np.uint8)


def append_benchmark(image_path: Path, size: tuple[int, int], device: str, seconds: float) -> None:
    """Add one row to outputs/benchmark.md, creating the table header if needed."""
    bench_file = OUTPUTS_DIR / "benchmark.md"
    if not bench_file.exists():
        bench_file.write_text(
            "# DepthLens benchmark\n\n"
            "| Date | Image | Size (WxH) | Model | Device | Inference (s) |\n"
            "|------|-------|------------|-------|--------|---------------|\n"
        )
    width, height = size
    row = (
        f"| {datetime.now():%Y-%m-%d %H:%M} | {image_path.name} | {width}x{height} "
        f"| {MODEL_ID.split('/')[-1]} | {device} | {seconds:.3f} |\n"
    )
    with bench_file.open("a") as f:
        f.write(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate a depth map from one photo.")
    parser.add_argument("image", nargs="?", type=Path, help="path to the photo (default: first image in samples/)")
    args = parser.parse_args()

    image_path = args.image or find_default_image()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # 1. Load the photo. convert("RGB") drops any transparency channel.
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    # 2. Load the model and its matching preprocessor (downloads once, then cached).
    device = pick_device()
    print(f"Loading {MODEL_ID} on {device} ...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device).eval()

    # 3. Preprocess: resize + normalize the photo into a tensor the model expects.
    inputs = processor(images=image, return_tensors="pt").to(device)

    # 4. Run the model. One untimed warm-up run absorbs one-time GPU setup,
    #    then we time a second run. no_grad() skips training bookkeeping.
    with torch.no_grad():
        model(**inputs)
        wait_for_device(device)

        start = time.perf_counter()
        outputs = model(**inputs)
        wait_for_device(device)
        seconds = time.perf_counter() - start

    # 5. Resize the prediction back to the original photo size (bicubic = smooth).
    predicted = outputs.predicted_depth  # shape: (1, model_height, model_width)
    resized = torch.nn.functional.interpolate(
        predicted.unsqueeze(1),  # interpolate wants (batch, channels, H, W)
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    )
    depth = resized.squeeze().cpu().numpy().astype(np.float32)  # shape: (height, width)

    # 6. Save the raw depth values and two preview images.
    stem = image_path.stem
    npy_path = OUTPUTS_DIR / f"{stem}_depth.npy"
    gray_path = OUTPUTS_DIR / f"{stem}_depth_gray.png"
    color_path = OUTPUTS_DIR / f"{stem}_depth_color.png"

    np.save(npy_path, depth)

    depth_u8 = normalize_to_uint8(depth)
    Image.fromarray(depth_u8, mode="L").save(gray_path)

    inferno = matplotlib.colormaps["inferno"]
    colored = inferno(depth_u8 / 255.0)[:, :, :3]  # RGBA in 0..1 -> keep RGB
    Image.fromarray((colored * 255).astype(np.uint8)).save(color_path)

    # 7. Report and log the timing.
    append_benchmark(image_path, (width, height), device, seconds)
    print(f"Inference time: {seconds:.3f} s on device '{device}'")
    print(f"Depth range: min={depth.min():.3f}, max={depth.max():.3f} (shape {depth.shape})")
    for path in (npy_path, gray_path, color_path):
        print(f"Saved {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
