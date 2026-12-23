"""Compression study, step 3: how close is each Core ML version to the original PyTorch model?

Run it in the conversion environment, after src/study_make_versions.py:
    .venv-coreml/bin/python src/study_accuracy.py

Photos: samples/home_office.png plus every photo in samples/study/ (git-ignored). In the
results the study photos are called "photo 1", "photo 2", ... in file-name order.

Reference: the Hugging Face model in float32 on the CPU. The photo is turned upright, resized
once to 518x518, and PyTorch and Core ML get those SAME pixels, so differences in resizing do
not count as compression error. (Photos that are not square are squeezed for both.)

Both depth maps are scaled to 0..1 first, as in src/validate_coreml.py, because the model
gives relative depth. Then, per version, compute setting and photo:
    r       Pearson correlation: 1 = the maps rise and fall together perfectly
    mean    average difference per pixel (0.005 = 0.5 % of the depth range)
    p99     the worst 1 % of pixels differ by at least this much

Output (git-ignored): outputs/study/accuracy.json and the depth maps in outputs/study/depth/.
This does NOT measure speed or memory: several models run at the same time.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from study_check_versions import COMPUTE_UNIT_NAMES, INPUT_SIZE, MODELS, PROJECT_ROOT

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
SAMPLE = PROJECT_ROOT / "samples" / "home_office.png"
STUDY_PHOTOS = PROJECT_ROOT / "samples" / "study"
OUT_DIR = PROJECT_ROOT / "outputs" / "study"
DEPTH_DIR = OUT_DIR / "depth"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".heic", ".webp"}
PARALLEL = 3  # models checked at the same time (more would fill 16 GB of memory)

# The limits, fixed before any accuracy was measured. Every photo has to meet both.
MIN_PEARSON = 0.999
MAX_MEAN_DIFF = 0.005


def find_photos() -> dict[str, Path]:
    extra = sorted(p for p in STUDY_PHOTOS.glob("*") if p.suffix.lower() in IMAGE_TYPES)
    return {"home_office": SAMPLE} | {f"photo {i}": p for i, p in enumerate(extra, 1)}


def load_photo(path: Path) -> Image.Image:
    upright = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return upright.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)


def depth_file(version: str, units: str, photo: str) -> Path:
    return DEPTH_DIR / f"{version}__{units}__{photo.replace(' ', '')}.npy"


def run_pytorch() -> None:
    """The reference: the unchanged original model, fed the same pixels as Core ML."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std).view(1, 3, 1, 1)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
    for photo, path in find_photos().items():
        pixels = torch.from_numpy(np.array(load_photo(path), dtype=np.float32))
        pixels = pixels.permute(2, 0, 1)[None] / 255.0
        with torch.no_grad():
            depth = model(pixel_values=(pixels - mean) / std).predicted_depth
        np.save(depth_file("pytorch", "CPU", photo), depth[0].numpy())


def run_coreml(version: str) -> None:
    """One version on all compute settings and all photos."""
    import coremltools as ct

    photos = {name: load_photo(path) for name, path in find_photos().items()}
    with tempfile.TemporaryDirectory() as tmp:
        # coremltools rewrites Manifest.json when it opens a model, so use a copy.
        copy = Path(tmp) / MODELS[version].name
        shutil.copytree(MODELS[version], copy)
        for units in COMPUTE_UNIT_NAMES:
            model = ct.models.MLModel(str(copy), compute_units=getattr(ct.ComputeUnit, units))
            for photo, image in photos.items():
                depth = np.asarray(model.predict({"image": image})["depth"], dtype=np.float32)
                np.save(depth_file(version, units, photo), depth[0])


def to_unit_range(depth: np.ndarray) -> np.ndarray:
    depth = depth.astype(np.float64)
    return (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict:
    a, b = to_unit_range(reference), to_unit_range(candidate)
    diff = np.abs(a - b)
    r, mean = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), float(diff.mean())
    return {"r": r, "mean": mean, "p99": float(np.percentile(diff, 99)),
            "pass": bool(r >= MIN_PEARSON and mean <= MAX_MEAN_DIFF)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Accuracy of each version against PyTorch.")
    parser.add_argument("--worker", help=argparse.SUPPRESS)  # "pytorch" or a version name
    args = parser.parse_args()
    if args.worker:
        run_pytorch() if args.worker == "pytorch" else run_coreml(args.worker)
        return

    missing = [name for name, path in MODELS.items() if not path.exists()]
    if missing:
        raise SystemExit(f"Missing versions: {missing}. Run src/study_make_versions.py first.")
    shutil.rmtree(DEPTH_DIR, ignore_errors=True)  # never mix with maps from an older run
    DEPTH_DIR.mkdir(parents=True)

    # Each version runs in its own process, so a crash in one cannot stop the others.
    def work(name: str) -> tuple[str, subprocess.CompletedProcess]:
        return name, subprocess.run([sys.executable, __file__, "--worker", name],
                                    capture_output=True, text=True)

    with ThreadPoolExecutor(PARALLEL) as pool:
        runs = dict(pool.map(work, ["pytorch", *MODELS]))
    for name, run in runs.items():
        if run.returncode:
            print(f"{name} FAILED (exit code {run.returncode})\n{run.stderr}")
    if runs["pytorch"].returncode:
        raise SystemExit("No reference, so nothing to compare.")

    photos = find_photos()
    note = "one photo only" if len(photos) == 1 else f"{len(photos)} photos"
    print(f"Accuracy against PyTorch, {note}. "
          f"Limits on every photo: r >= {MIN_PEARSON}, mean difference <= {MAX_MEAN_DIFF}")
    results = []
    for version in MODELS:
        for units in COMPUTE_UNIT_NAMES:
            print(f"\n{version}, {units}")
            for photo in photos:
                file = depth_file(version, units, photo)
                if not file.exists():
                    print(f"  {photo:<12} no output")
                    results.append({"version": version, "units": units, "photo": photo,
                                    "pass": False, "error": "no output"})
                    continue
                m = compare(np.load(depth_file("pytorch", "CPU", photo)), np.load(file))
                results.append({"version": version, "units": units, "photo": photo, **m})
                print(f"  {photo:<12} r {m['r']:.5f}   mean {m['mean']:.4f}   "
                      f"p99 {m['p99']:.4f}   {'pass' if m['pass'] else 'FAIL'}")

    print("\nPhotos that pass, per version and compute setting")
    print(f"{'':<10}" + "".join(f"{u:>13}" for u in COMPUTE_UNIT_NAMES) + "   overall")
    for version in MODELS:
        rows = [r for r in results if r["version"] == version]
        cells = [sum(r["pass"] for r in rows if r["units"] == u) for u in COMPUTE_UNIT_NAMES]
        print(f"{version:<10}" + "".join(f"{f'{c}/{len(photos)}':>13}" for c in cells)
              + f"   {'PASS' if all(r['pass'] for r in rows) else 'FAIL'}")
    (OUT_DIR / "accuracy.json").write_text(json.dumps(
        {"photos": list(photos), "min_pearson": MIN_PEARSON, "max_mean_diff": MAX_MEAN_DIFF,
         "results": results}, indent=1))


if __name__ == "__main__":
    main()
