"""Compression study, step 6: does every version work without the internet?

Run it in the conversion environment, after src/study_accuracy.py:
    .venv-coreml/bin/python src/study_offline.py

Each version and compute setting runs in its own process with all network access blocked by
macOS's own sandbox (`sandbox-exec`). That process
    1. tries to reach the internet, which has to FAIL (otherwise the test proves nothing),
    2. opens a fresh copy of the .mlpackage, so Core ML has to compile it and prepare it for
       the chip while offline,
    3. makes a depth map, which has to be identical to the one from step 3 (made online).
The same internet check is also done once without the block, where it has to succeed.

The block covers this process and anything it starts. It does not cover macOS's own
background services, which do part of the work for the Neural Engine.
"""

import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from study_accuracy import SAMPLE, depth_file, load_photo
from study_check_versions import COMPUTE_UNIT_NAMES, MODELS, PROJECT_ROOT

OUT_FILE = PROJECT_ROOT / "outputs" / "study" / "offline.json"
NO_NETWORK = "(version 1)(allow default)(deny network*)"
PARALLEL = 3


def internet_error() -> str | None:
    """None when the internet can be reached, otherwise the reason why not."""
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=5).close()  # by address
        socket.create_connection(("example.com", 443), timeout=5).close()  # by name
        return None
    except OSError as error:
        return f"{type(error).__name__}: {error}"


def run_one(version: str, units: str) -> dict:
    """Runs in its own process, inside the network block."""
    blocked = internet_error()
    if blocked is None:
        return {"error": "the network was NOT blocked"}

    import coremltools as ct

    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / MODELS[version].name
        shutil.copytree(MODELS[version], copy)
        start = time.perf_counter()
        model = ct.models.MLModel(str(copy), compute_units=getattr(ct.ComputeUnit, units))
        load_s = time.perf_counter() - start
        depth = np.asarray(model.predict({"image": load_photo(SAMPLE)})["depth"], dtype=np.float32)[0]
    online = np.load(depth_file(version, units, "home_office"))
    return {"internet": blocked, "load_s": load_s, "identical": bool(np.array_equal(depth, online)),
            "largest_difference": float(np.abs(depth - online).max())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run every version with the network blocked.")
    parser.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:  # child process
        print("RESULT " + json.dumps(run_one(*args.one)))
        return

    if error := internet_error():
        raise SystemExit(f"This Mac is offline ({error}), so the block cannot be shown to work.")
    print("Without the block: internet reachable")

    def work(test: tuple[str, str]) -> dict:
        run = subprocess.run(["sandbox-exec", "-p", NO_NETWORK, sys.executable, __file__, "--one", *test],
                             capture_output=True, text=True)
        line = next((l for l in run.stdout.splitlines() if l.startswith("RESULT ")), None)
        if run.returncode or line is None:
            return {"error": run.stderr.strip() or f"exit code {run.returncode}"}
        return json.loads(line.removeprefix("RESULT "))

    tests = [(v, u) for v in MODELS for u in COMPUTE_UNIT_NAMES]
    with ThreadPoolExecutor(PARALLEL) as pool:
        results = list(pool.map(work, tests))
    problems = 0
    for (version, units), r in zip(tests, results):
        ok = "error" not in r and r["identical"]
        problems += not ok
        detail = r.get("error") or (f"internet blocked, loaded in {r['load_s']:.1f} s, "
                                    f"largest difference from online {r['largest_difference']:.4f}")
        print(f"{version:<10}{units:<13}{'works offline' if ok else 'PROBLEM':<15}{detail}")
    print("Reason given for the blocked internet:", {r.get("internet") for r in results})
    OUT_FILE.write_text(json.dumps(
        [{"version": v, "units": u, **r} for (v, u), r in zip(tests, results)], indent=1))
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
