"""Step 6 (Part A): check that the Core ML model matches the original PyTorch model.

Run it in the conversion environment, after src/convert_coreml.py:
    .venv-coreml/bin/python src/validate_coreml.py
    .venv-coreml/bin/python src/validate_coreml.py --model models/DepthAnythingV2Small_int8.mlpackage

Reference: the Hugging Face model in float32 on the CPU, with the Hugging Face
preprocessor (the same path as src/depth.py). Candidate: the .mlpackage, given a
plain 518x518 RGB image (so this also checks the normalisation inside the model).

Output: outputs/coreml_vs_pytorch.png (or ..._int8.png): photo | PyTorch | Core ML | difference
"""

import argparse
from pathlib import Path

import coremltools as ct
import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = PROJECT_ROOT / "samples" / "home_office.png"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "DepthAnythingV2Small.mlpackage"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
INPUT_SIZE = 518

# Pass rule. Pearson r close to 1 = the maps rise and fall together; MAE is the
# average per-pixel gap after scaling both maps to 0..1 (0.02 = 2 %).
MIN_PEARSON = 0.99
MAX_MAE = 0.02

COMPUTE_UNITS = {
    "ALL": ct.ComputeUnit.ALL,
    "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
    "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
}


def pytorch_depth(image: Image.Image) -> np.ndarray:
    """The reference answer: original model, float32, CPU, Hugging Face preprocessing."""
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).eval()
    inputs = processor(images=image, return_tensors="pt")
    print(f"PyTorch input tensor: {tuple(inputs['pixel_values'].shape)}")
    with torch.no_grad():
        depth = model(**inputs).predicted_depth  # (1, H, W)
    return depth[0].numpy().astype(np.float32)


def coreml_depth(image: Image.Image, model_path: Path, compute_units: str) -> np.ndarray:
    """The candidate: the .mlpackage, fed a plain RGB image resized to 518x518."""
    mlmodel = ct.models.MLModel(str(model_path), compute_units=COMPUTE_UNITS[compute_units])
    resized = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    depth = mlmodel.predict({"image": resized})["depth"]  # (1, 518, 518), float16
    return np.asarray(depth[0], dtype=np.float32)


def to_unit_range(depth: np.ndarray) -> np.ndarray:
    """Min-max scale to 0..1.

    Depth Anything gives RELATIVE depth: the numbers only say "nearer / farther",
    with no fixed unit or offset. Scaling both maps to 0..1 removes any overall
    scale/shift difference, so we compare the shape of the depth, not its units.
    """
    return (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)


def match_size(depth: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a depth map (bilinear) when the two models' outputs differ in size.

    For a square photo both are 518x518 and nothing happens. For other aspect ratios
    the Hugging Face preprocessor keeps the aspect ratio but our Core ML model takes
    a fixed square, so the outputs must be brought to the same grid to compare.
    """
    if depth.shape == shape:
        return depth
    tensor = torch.from_numpy(depth)[None, None]
    resized = torch.nn.functional.interpolate(tensor, size=shape, mode="bilinear", align_corners=False)
    return resized[0, 0].numpy()


def save_figure(image, ref, cand, diff, r, mae, out_path: Path, label: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    panels = [
        (np.asarray(image), "Photo", None),
        (ref, "PyTorch (float32, CPU)", "inferno"),
        (cand, f"Core ML ({label})", "inferno"),
        (diff, "|difference| (0 to 0.1)", "magma"),
    ]
    for ax, (data, title, cmap) in zip(axes, panels):
        if cmap == "magma":
            shown = ax.imshow(data, cmap=cmap, vmin=0, vmax=0.1)
            fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Depth after scaling to 0..1    Pearson r = {r:.5f}    mean |diff| = {mae:.4f}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Core ML and PyTorch depth maps.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--compute-units", choices=COMPUTE_UNITS, default="ALL")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"{args.model} not found. Run src/convert_coreml.py first.")
    image = Image.open(args.image).convert("RGB")
    print(f"Image: {args.image.name} {image.size[0]}x{image.size[1]}")

    ref_raw = pytorch_depth(image)
    cand_raw = match_size(coreml_depth(image, args.model, args.compute_units), ref_raw.shape)

    ref, cand = to_unit_range(ref_raw), to_unit_range(cand_raw)
    diff = np.abs(ref - cand)
    r = float(np.corrcoef(ref.ravel(), cand.ravel())[0, 1])
    mae = float(diff.mean())

    print(f"Raw depth range  PyTorch: {ref_raw.min():.3f} .. {ref_raw.max():.3f}")
    print(f"Raw depth range  Core ML: {cand_raw.min():.3f} .. {cand_raw.max():.3f}")
    print(f"Pearson r              : {r:.5f}   (need >= {MIN_PEARSON})")
    print(f"Mean |difference|      : {mae:.4f}    (need <= {MAX_MAE})")
    print(f"99th percentile |diff| : {np.percentile(diff, 99):.4f}")
    print(f"Max |difference|       : {diff.max():.4f}")

    trustworthy = r >= MIN_PEARSON and mae <= MAX_MAE
    print("Verdict: " + ("TRUSTWORTHY: Core ML matches PyTorch." if trustworthy
                         else "NOT trustworthy: the outputs differ too much."))

    suffix = "_int8" if "int8" in args.model.name else ""
    label = ("int8 weights" if suffix else "float16") + f", {args.compute_units}"
    out_path = OUTPUTS_DIR / f"coreml_vs_pytorch{suffix}.png"
    OUTPUTS_DIR.mkdir(exist_ok=True)
    save_figure(image, ref, cand, diff, r, mae, out_path, label)
    print(f"Saved {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
