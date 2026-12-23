"""Compression study, step 2: does every version load and give a non-flat depth map?

Run it after src/study_make_versions.py:
    .venv-coreml/bin/python src/study_check_versions.py
    .venv-coreml/bin/python src/study_check_versions.py --only palette4

For each version and each Core ML compute setting: load the model, run it once on one
photo and check the depth map. "Flat" means that every pixel has the same value (for
example all zeros), which is how the GPU setting failed in the visionOS simulator.

This only shows that a version loads and runs. It does NOT measure accuracy or speed: a
depth map can be "not flat" and still be nonsense, so look at the saved maps too.
Every check runs in its own process, so a crash in one cannot stop the others.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_IMAGE = PROJECT_ROOT / "samples" / "home_office.png"
INPUT_SIZE = 518
COMPUTE_UNIT_NAMES = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]
# The two older models are checked too, as a comparison that is known to work.
MODELS = {
    "float16": MODELS_DIR / "DepthAnythingV2Small.mlpackage",
    "int8": MODELS_DIR / "DepthAnythingV2Small_int8.mlpackage",
    **{name: MODELS_DIR / "study" / f"DepthAnythingV2Small_{name}.mlpackage"
       for name in ("palette8", "palette6", "palette4", "linear4")},
}


def check_one(model_path: str, units: str, image_path: str, save_to: str | None) -> dict:
    """Runs in its own process: one model, one compute setting, one photo."""
    import coremltools as ct
    from PIL import Image

    image = Image.open(image_path).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    model = ct.models.MLModel(model_path, compute_units=getattr(ct.ComputeUnit, units))
    depth = np.asarray(model.predict({"image": image})["depth"], dtype=np.float32)
    if save_to:
        np.save(save_to, depth[0])
    return {
        "shape": list(depth.shape),
        "finite": bool(np.isfinite(depth).all()),
        "min": float(depth.min()),
        "max": float(depth.max()),
        "different_values": int(np.unique(depth).size),
    }


def weight_tables(model_path: Path) -> str:
    """Count how the weight tables are stored, to prove the compression really happened."""
    from coremltools.proto import Model_pb2

    spec = Model_pb2.Model()
    spec.ParseFromString((model_path / "Data/com.apple.CoreML/model.mlmodel").read_bytes())
    function = spec.mlProgram.functions["main"]
    counts = Counter()
    for op in function.block_specializations[function.opset].operations:
        size = int(np.prod([d.constant.size for d in op.outputs[0].type.tensorType.dimensions]))
        if op.type.startswith("constexpr"):
            counts[op.type.removeprefix("constexpr_")] += 1
        elif op.type == "const" and size > 2048 and op.outputs[0].name.endswith("_to_fp16"):
            counts["left as float16"] += 1
    return ", ".join(f"{n} {kind}" for kind, n in counts.items())


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that each version loads and works.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--only", choices=MODELS, action="append",
                        help="check just this version (repeatable; default: all)")
    parser.add_argument("--save-depth", type=Path, help="folder for the depth maps (.npy)")
    parser.add_argument("--one", nargs=2, metavar=("MODEL", "UNITS"), help=argparse.SUPPRESS)
    parser.add_argument("--save-to", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.one:  # child process
        print("RESULT " + json.dumps(check_one(*args.one, str(args.image), args.save_to)))
        return

    if args.save_depth:
        args.save_depth.mkdir(parents=True, exist_ok=True)
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name in args.only or MODELS:
            original = MODELS[name]
            if not original.exists():
                print(f"{name}: MISSING ({original.relative_to(PROJECT_ROOT)})")
                problems += 1
                continue
            size = sum(f.stat().st_size for f in original.rglob("*") if f.is_file()) / 1e6
            print(f"\n{name}: {size:.2f} MB; weight tables: {weight_tables(original)}")
            # coremltools rewrites Manifest.json when it opens a model, so use a copy.
            copy = Path(tmp) / original.name
            shutil.copytree(original, copy)
            for units in COMPUTE_UNIT_NAMES:
                command = [sys.executable, __file__, "--one", str(copy), units,
                           "--image", str(args.image)]
                if args.save_depth:
                    command += ["--save-to", str(args.save_depth / f"{name}_{units}.npy")]
                run = subprocess.run(command, capture_output=True, text=True)
                line = next((l for l in run.stdout.splitlines() if l.startswith("RESULT ")), None)
                if run.returncode or line is None:
                    problems += 1
                    print(f"  {units:<12} FAILED (exit code {run.returncode})\n{run.stderr}")
                    continue
                r = json.loads(line.removeprefix("RESULT "))
                ok = r["finite"] and r["max"] - r["min"] > 1e-3
                problems += not ok
                print(f"  {units:<12} {'not flat' if ok else 'FLAT OR INVALID':<16}"
                      f"depth {r['min']:.3f} to {r['max']:.3f}, "
                      f"{r['different_values']} different values, shape {r['shape']}")
                if run.stderr.strip():
                    print("    messages: " + run.stderr.strip()[-600:])
            shutil.rmtree(copy)
    print(f"\n{'Every version loaded and none was flat.' if not problems else f'{problems} problem(s).'}")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
