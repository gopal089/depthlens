"""Compression study, step 2: make smaller versions of the float16 Core ML model.

Run it in the conversion environment, after src/convert_coreml.py:
    .venv-coreml/bin/python src/study_make_versions.py
    .venv-coreml/bin/python src/study_make_versions.py --only palette4

Every version starts from models/DepthAnythingV2Small.mlpackage (float16), never from
an already compressed one, so rounding errors do not add up. Results go to
models/study/ (git-ignored). The app's model is not touched.

Two ways to store a weight in fewer bits:
    palette   Each weight table gets a short list of shared values (8 bits: 256 values,
              6 bits: 64, 4 bits: 16) and every weight stores only a position in that
              list. The values are picked by k-means, so they sit where most weights are.
    linear    Evenly spaced steps, like the existing int8 model. With 4 bits there are
              only 16 steps, so each block of 32 weights gets its own step size.
coremltools has no 6-bit linear mode. Using palettes for 8, 6 and 4 bits means that only
the number of bits changes between those three.
"""

import argparse
import shutil
import tempfile
import traceback
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "models" / "DepthAnythingV2Small.mlpackage"
STUDY_DIR = PROJECT_ROOT / "models" / "study"

# coremltools' built-in k-means handles tables of 10,000 weights or more; smaller ones
# need scikit-learn, which is not installed. The few smaller tables stay float16.
PALETTE_MIN_WEIGHTS = 10_000
BLOCK_SIZE = 32


def palette(bits: int) -> cto.OptimizationConfig:
    # One list of shared values per weight table ("per_tensor").
    return cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(
        mode="kmeans", nbits=bits, granularity="per_tensor",
        weight_threshold=PALETTE_MIN_WEIGHTS))


def linear4() -> cto.OptimizationConfig:
    return cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int4", granularity="per_block",
        block_size=BLOCK_SIZE))


# name -> (compression function, its settings, description saved inside the model)
VERSIONS = {
    "palette8": (cto.palettize_weights, palette(8), "8-bit palette (k-means, per-tensor)"),
    "palette6": (cto.palettize_weights, palette(6), "6-bit palette (k-means, per-tensor)"),
    "palette4": (cto.palettize_weights, palette(4), "4-bit palette (k-means, per-tensor)"),
    "linear4": (cto.linear_quantize_weights, linear4(),
                f"int4 (linear, per-block of {BLOCK_SIZE})"),
}


def version_path(name: str) -> Path:
    return STUDY_DIR / f"DepthAnythingV2Small_{name}.mlpackage"


def folder_size_mb(path: Path) -> float:
    """An .mlpackage is a folder; add up the sizes of all files inside it."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def make_version(name: str, source: Path) -> Path:
    compress, config, description = VERSIONS[name]
    # skip_model_load: only the stored weights are needed here, no compiling for the chip.
    original = ct.models.MLModel(str(source), skip_model_load=True)
    compressed = compress(original, config=config)
    compressed.user_defined_metadata["weights"] = description
    path = version_path(name)
    if path.exists():
        shutil.rmtree(path)
    compressed.save(str(path))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Make compressed versions for the study.")
    parser.add_argument("--only", choices=VERSIONS, action="append",
                        help="make just this version (repeatable; default: all)")
    args = parser.parse_args()
    if not SOURCE.exists():
        raise SystemExit(f"{SOURCE} not found. Run src/convert_coreml.py first.")

    STUDY_DIR.mkdir(exist_ok=True)
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        # coremltools rewrites Manifest.json when it opens a model, so work on a copy.
        source = Path(tmp) / SOURCE.name
        shutil.copytree(SOURCE, source)
        print(f"Source: {SOURCE.name} ({folder_size_mb(SOURCE):.1f} MB)")
        for name in args.only or VERSIONS:
            print(f"--- {name}", flush=True)
            try:
                path = make_version(name, source)
                print(f"Saved {path.relative_to(PROJECT_ROOT)} ({folder_size_mb(path):.2f} MB)")
            except Exception:  # one failure must not stop the other versions
                traceback.print_exc()
                failed.append(name)
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")


if __name__ == "__main__":
    main()
