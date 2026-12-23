"""Compression study: why did the smaller versions fail?

Run it in the conversion environment, after src/study_accuracy.py:
    .venv-coreml/bin/python src/study_why.py

It answers three questions:
1. How much did rounding change the stored weights?
2. Is the rounding to blame, or the way Core ML runs a compressed model? Every version is
   "unpacked": its rounded weights are written back as ordinary float16 numbers, so Core ML
   runs a normal model. If the depth error stays the same, the rounding is to blame.
3. Is one weight table to blame? The palette versions are made again with the model's first
   layer left unrounded, and with ONLY the first layer rounded. The first layer turns every
   14x14-pixel square of the photo into numbers for the rest of the model.

Depth errors are measured against PyTorch, as in src/study_accuracy.py.

Output (git-ignored): outputs/study/why.json
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np

from study_accuracy import OUT_DIR, PARALLEL, compare, depth_file, find_photos, load_photo
from study_check_versions import MODELS
from study_make_versions import palette

FIRST_LAYER = "model_backbone_embeddings_patch_embeddings_projection_weight_to_fp16"
UNITS = ["CPU_ONLY", "CPU_AND_NE"]
COMPRESSED = [name for name in MODELS if name != "float16"]
LAYER_TESTS = [(bits, which) for bits in (6, 4) for which in ("all but the first", "only the first")]


def open_copy(version: str, folder: Path) -> ct.models.MLModel:
    """Open a copy (coremltools rewrites Manifest.json), without preparing it for the chip."""
    copy = folder / MODELS[version].name
    shutil.copytree(MODELS[version], copy)
    return ct.models.MLModel(str(copy), skip_model_load=True)


def read_weights(model: ct.models.MLModel) -> dict[str, np.ndarray]:
    """All large weight tables, under the names they have in the float16 model."""
    tables = cto.get_weights_metadata(model, weight_threshold=2048)
    return {name.removesuffix("_palettized").removesuffix("_quantized"):
            np.asarray(table.val, dtype=np.float64) for name, table in tables.items()}


def weight_change(original: dict, rounded: dict) -> float:
    """Size of all rounding errors together, compared with the size of all weights."""
    if original.keys() != rounded.keys():
        raise SystemExit("The weight tables of the two models do not match.")
    error = sum(((rounded[name] - original[name]) ** 2).sum() for name in original)
    return float(np.sqrt(error / sum((table**2).sum() for table in original.values())))


def summary(results: list[dict]) -> dict:
    """One line for all photos together."""
    return {"largest_mean": max(r["mean"] for r in results),
            "lowest_r": min(r["r"] for r in results),
            "average_r": float(np.mean([r["r"] for r in results])),
            "photos_passed": sum(r["pass"] for r in results)}


def depth_error(model: ct.models.MLModel, units: str, folder: Path) -> dict:
    """Run an unpacked model on every photo and compare it with PyTorch."""
    path = folder / "unpacked.mlpackage"
    if not path.exists():
        model.save(str(path))
    loaded = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
    results = []
    for photo, file in find_photos().items():
        depth = np.asarray(loaded.predict({"image": load_photo(file)})["depth"], dtype=np.float32)
        results.append(compare(np.load(depth_file("pytorch", "CPU", photo)), depth[0]))
    return summary(results)


def test_version(version: str) -> dict:
    """Questions 1 and 2 for one version. Runs in its own process."""
    with tempfile.TemporaryDirectory() as tmp:
        unpacked = cto.decompress_weights(open_copy(version, Path(tmp)))
        change = weight_change(read_weights(open_copy("float16", Path(tmp) / "original")),
                               read_weights(unpacked))
        return {"weight_change": change,
                "unpacked": {units: depth_error(unpacked, units, Path(tmp)) for units in UNITS}}


def test_first_layer(bits: int, which: str) -> dict:
    """Question 3 for one palette size. Runs in its own process."""
    rounding = palette(bits).global_config
    if which == "only the first":
        config = cto.OptimizationConfig(op_name_configs={FIRST_LAYER: rounding})
    else:
        config = cto.OptimizationConfig(global_config=rounding, op_name_configs={FIRST_LAYER: None})
    with tempfile.TemporaryDirectory() as tmp:
        rounded = cto.palettize_weights(open_copy("float16", Path(tmp)), config=config)
        return depth_error(cto.decompress_weights(rounded), "CPU_ONLY", Path(tmp))


def run_child(*arguments: str) -> dict:
    run = subprocess.run([sys.executable, __file__, *arguments], capture_output=True, text=True)
    line = next((l for l in run.stdout.splitlines() if l.startswith("RESULT ")), None)
    if run.returncode or line is None:
        raise SystemExit(f"FAILED {arguments}\n{run.stderr[-3000:]}")
    return json.loads(line.removeprefix("RESULT "))


def main() -> None:
    parser = argparse.ArgumentParser(description="Find out why the smaller versions failed.")
    parser.add_argument("--version", help=argparse.SUPPRESS)
    parser.add_argument("--first-layer", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.version:  # child process
        print("RESULT " + json.dumps(test_version(args.version)))
        return
    if args.first_layer:  # child process
        print("RESULT " + json.dumps(test_first_layer(int(args.first_layer[0]), args.first_layer[1])))
        return

    with ThreadPoolExecutor(PARALLEL) as pool:
        versions = pool.map(lambda v: run_child("--version", v), COMPRESSED)
        layers = pool.map(lambda t: run_child("--first-layer", str(t[0]), t[1]), LAYER_TESTS)
        versions = dict(zip(COMPRESSED, versions))
        layers = dict(zip(LAYER_TESTS, layers))

    # The errors of the compressed versions themselves were measured by study_accuracy.py.
    accuracy = json.loads((OUT_DIR / "accuracy.json").read_text())["results"]
    for version in COMPRESSED:
        versions[version]["compressed"] = {
            units: summary([r for r in accuracy if r["version"] == version and r["units"] == units])
            for units in UNITS}

    print("1. How much rounding changed the weights")
    for version, result in versions.items():
        print(f"   {version:<10}{result['weight_change']:>7.1%}")
    for key, title in (("largest_mean", "Largest mean difference"), ("average_r", "Average correlation")):
        print(f"\n2. {title}, compressed -> unpacked")
        print(f"   {'':<10}" + "".join(f"{units:>24}" for units in UNITS))
        for version, result in versions.items():
            print(f"   {version:<10}" + "".join(
                f"{result['compressed'][units][key]:>14.4f} ->{result['unpacked'][units][key]:>7.4f}"
                for units in UNITS))
    print("\n3. Which layer is to blame? Largest mean difference, unpacked, CPU_ONLY")
    for bits in (6, 4):
        everything = versions[f"palette{bits}"]["unpacked"]["CPU_ONLY"]
        for which, r in [("all layers rounded", everything),
                         *((f"{w} layer rounded", layers[b, w]) for b, w in LAYER_TESTS if b == bits)]:
            print(f"   {bits}-bit palette, {which:<32}{r['largest_mean']:.4f}   "
                  f"lowest correlation {r['lowest_r']:.4f}   photos passed {r['photos_passed']}")
    (OUT_DIR / "why.json").write_text(json.dumps(
        {"versions": versions, "first_layer": {f"{b}/{w}": r for (b, w), r in layers.items()}}, indent=1))


if __name__ == "__main__":
    main()
