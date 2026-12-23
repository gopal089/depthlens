"""Compression study, step 5: size on disk and peak memory of each version.

Run it in the conversion environment, after src/study_make_versions.py:
    .venv-coreml/bin/python src/study_memory.py

Every measurement is a fresh process that loads ONE version on ONE compute setting and runs
it 15 times. The models are compiled beforehand. macOS keeps three separate counts, and no
single one tells the whole story, so all three are recorded:
    app      memory of the process itself, GPU buffers included ("physical footprint").
             The peak, minus what Python already used just before the model was loaded.
    neural   memory of the Neural Engine. macOS does NOT include it in the footprint.
    file     the part of the model file that is mapped into memory. macOS can drop these
             pages at any time and read them again, so it does not count them as used.
    total    app + neural + file. The three peaks need not happen at the same moment, so
             this is an upper estimate.

"First" is the very first load of a freshly compiled model, when Core ML also prepares it for
the chip and saves the result. "Later" is every load after that. Each round compiles all models
again and tests them in a new random order.

Output (git-ignored): outputs/study/memory.json
"""

import argparse
import ctypes
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from study_check_versions import COMPUTE_UNIT_NAMES, DEFAULT_IMAGE, INPUT_SIZE, MODELS, PROJECT_ROOT
from study_speed import compile_all

OUT_DIR = PROJECT_ROOT / "outputs" / "study"
PREDICTIONS = 15
ROUNDS = 3

# Positions of the counters we need in macOS's `struct rusage_info_v6` (sys/resource.h):
# a 16-byte id, followed by 64-bit numbers. These are positions among those numbers.
RUSAGE_INFO_V6 = 6
COUNTERS = {"app": 7, "app_peak": 28, "neural_peak": 45}


def read_counters() -> dict[str, float]:
    """This process's memory counters, in MB, straight from the macOS kernel."""
    buffer = (ctypes.c_uint64 * 128)()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V6, ctypes.byref(buffer)) != 0:
        raise OSError("proc_pid_rusage failed")
    return {name: buffer[2 + position] / 1e6 for name, position in COUNTERS.items()}


def mapped_file_mb() -> float:
    """Memory now holding mapped files, as reported by macOS's `footprint` tool."""
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        subprocess.run(["footprint", "-j", f.name, str(os.getpid())], check=True, capture_output=True)
        report = json.load(open(f.name))
    category = report["processes"][0]["categories"].get("mapped file", {})
    return category.get("clean", 0) * report["bytes per unit"] / 1e6


def measure_one(compiled: str, units: str) -> dict:
    """Runs in its own process."""
    import coremltools as ct
    from PIL import Image

    image = Image.open(DEFAULT_IMAGE).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    file_before, before = mapped_file_mb(), read_counters()
    start = time.perf_counter()
    model = ct.models.CompiledMLModel(compiled, compute_units=getattr(ct.ComputeUnit, units))
    load_s = time.perf_counter() - start
    for _ in range(PREDICTIONS):
        model.predict({"image": image})
    after, file_after = read_counters(), mapped_file_mb()
    result = {"app": after["app_peak"] - before["app"], "neural": after["neural_peak"],
              "file": max(0.0, file_after - file_before)}
    return {**result, "total": sum(result.values()), "load_s": load_s,
            "python_before": before["app"], "python_peak_before": before["app_peak"]}


def run_child(compiled: Path, units: str) -> dict:
    run = subprocess.run([sys.executable, __file__, "--one", str(compiled), units],
                         capture_output=True, text=True)
    line = next((l for l in run.stdout.splitlines() if l.startswith("RESULT ")), None)
    if run.returncode or line is None:
        return {"error": run.stderr.strip() or f"exit code {run.returncode}"}
    return json.loads(line.removeprefix("RESULT "))


def folder_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def report(sizes: dict, tests: list[dict]) -> None:
    print(f"\nSize on disk (MB)\n{'':<10}{'.mlpackage':>12}{'compiled':>10}")
    for version, s in sizes.items():
        print(f"{version:<10}{s['mlpackage']:>12.2f}{s['compiled']:>10.2f}")

    groups = defaultdict(list)
    for t in tests:
        if "error" not in t:
            groups[t["load"], t["version"], t["units"]].append(t)
    for load in ("later", "first"):
        print(f"\nPeak memory added by the model, {load} load: median of the rounds (MB)")
        print(f"{'':<10}{'setting':<13}{'app':>7}{'neural':>8}{'file':>7}{'total':>8}   total in each round")
        for version in MODELS:
            for units in COMPUTE_UNIT_NAMES:
                rows = groups[load, version, units]
                if not rows:
                    continue
                mid = {k: statistics.median(r[k] for r in rows) for k in ("app", "neural", "file", "total")}
                print(f"{version:<10}{units:<13}{mid['app']:>7.0f}{mid['neural']:>8.0f}{mid['file']:>7.0f}"
                      f"{mid['total']:>8.0f}   " + ", ".join(f"{r['total']:.0f}" for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Size and peak memory of each version.")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--seed", type=int, default=0, help="for the random test order")
    parser.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:  # child process
        print("RESULT " + json.dumps(measure_one(*args.one)))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng, tests, sizes = random.Random(args.seed), [], {}
    for round_no in range(1, args.rounds + 1):
        with tempfile.TemporaryDirectory() as tmp:
            compiled = compile_all(Path(tmp))
            sizes = {v: {"mlpackage": folder_size_mb(MODELS[v]), "compiled": folder_size_mb(p)}
                     for v, p in compiled.items()}
            order = [(v, u) for v in MODELS for u in COMPUTE_UNIT_NAMES]
            rng.shuffle(order)
            for version, units in order:
                for load in ("first", "later"):
                    result = run_child(compiled[version], units)
                    if "error" in result:
                        print(f"FAILED {version} {units} ({load} load): {result['error']}")
                    tests.append({"round": round_no, "version": version, "units": units,
                                  "load": load, **result})
        print(f"round {round_no} done", flush=True)
        (OUT_DIR / "memory.json").write_text(json.dumps({"sizes": sizes, "tests": tests}, indent=1))
    report(sizes, tests)


if __name__ == "__main__":
    main()
