"""Compression study, step 4: how fast is each version on each Core ML compute setting?

Run it in the conversion environment, after src/study_make_versions.py, with the Mac
plugged in, the simulator closed and no heavy apps running:
    .venv-coreml/bin/python src/study_speed.py --plan   # which chip Core ML plans to use
    .venv-coreml/bin/python src/study_speed.py          # the timing itself (takes a while)

What is timed: ONLY the predict() call, as in src/benchmark_coreml.py. Every test runs
alone in a fresh process: load the model, 5 untimed warm-up runs, then 50 timed runs. One
round tests every version on every setting once, in a new random order, so that a busy or
warm moment does not always hit the same version. The models are compiled beforehand.

Reported per version and setting:
    median   the middle one of the per-round medians
    spread   (slowest round median - fastest round median) / median
Speed rule, fixed before measuring: at most 5 % slower than float16 on CPU_AND_NE.

Output (git-ignored): outputs/study/speed.json and outputs/study/compute_plan.json.
"""

import argparse
import json
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from study_check_versions import COMPUTE_UNIT_NAMES, DEFAULT_IMAGE, INPUT_SIZE, MODELS, PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "outputs" / "study"
WARMUP = 5
RUNS = 50
ROUNDS = 5
RULE_UNITS = "CPU_AND_NE"
MAX_SLOWDOWN = 1.05
QUIET_CPU = 100  # wait while other programs together use more than this (% of one core)
QUIET_WAIT_S = 45  # ... but never longer than this per test


def compile_all(folder: Path) -> dict[str, Path]:
    """Compile every version once, from a copy (coremltools rewrites Manifest.json)."""
    import coremltools as ct

    compiled = {}
    for name, original in MODELS.items():
        copy = folder / original.name
        shutil.copytree(original, copy)
        compiled[name] = Path(ct.models.utils.compile_model(str(copy), str(folder / f"{name}.mlmodelc")))
        shutil.rmtree(copy)
    return compiled


def time_one(compiled: str, units: str) -> dict:
    """Runs in its own process: one version on one compute setting."""
    import coremltools as ct
    from PIL import Image

    image = Image.open(DEFAULT_IMAGE).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    start = time.perf_counter()
    model = ct.models.CompiledMLModel(compiled, compute_units=getattr(ct.ComputeUnit, units))
    load_s = time.perf_counter() - start
    for _ in range(WARMUP):
        model.predict({"image": image})
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        model.predict({"image": image})
        times.append((time.perf_counter() - start) * 1000)
    return {"load_s": load_s, "times_ms": times}


def plan_one(compiled: str, units: str) -> dict:
    """Ask Core ML which chip it prefers for each operation, and its share of the cost."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(compiled, compute_units=getattr(ct.ComputeUnit, units))
    ops, cost, kinds = Counter(), defaultdict(float), defaultdict(Counter)
    no_plan = Counter()
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:  # stored weights and other constants: nothing to run
            no_plan[op.operator_name] += 1
            continue
        chip = type(usage.preferred_compute_device).__name__
        chip = chip.removeprefix("ML").removesuffix("ComputeDevice")
        ops[chip] += 1
        kinds[chip][op.operator_name.split(".")[-1]] += 1
        estimate = plan.get_estimated_cost_for_mlprogram_operation(op)
        cost[chip] += estimate.weight if estimate else 0.0
    return {"operations": dict(ops), "cost_share": dict(cost),
            "kinds": {c: dict(k) for c, k in kinds.items()}, "no_plan": dict(no_plan)}


def run_child(mode: str, compiled: Path, units: str) -> dict:
    run = subprocess.run([sys.executable, __file__, mode, str(compiled), units],
                         capture_output=True, text=True)
    line = next((l for l in run.stdout.splitlines() if l.startswith("RESULT ")), None)
    if run.returncode or line is None:
        return {"error": run.stderr.strip() or f"exit code {run.returncode}"}
    return json.loads(line.removeprefix("RESULT "))


def output_of(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout


def not_ready() -> str | None:
    """The two conditions that would spoil the timing."""
    if "AC Power" not in output_of("pmset", "-g", "batt"):
        return "the Mac is not plugged in"
    if "(Booted)" in output_of("xcrun", "simctl", "list", "devices", "booted"):
        return "a simulator is running"
    return None


def other_cpu() -> float:
    """CPU use of all programs over about one second, in % of one core."""
    sample = output_of("top", "-l", "2", "-n", "0", "-s", "1")
    idle = [l for l in sample.splitlines() if l.startswith("CPU usage")][-1]
    cores = int(output_of("sysctl", "-n", "hw.ncpu"))
    return (100 - float(idle.split(",")[-1].split("%")[0])) * cores


def wait_until_quiet() -> float:
    deadline = time.monotonic() + QUIET_WAIT_S
    busy = other_cpu()
    while busy > QUIET_CPU and time.monotonic() < deadline:
        time.sleep(1)
        busy = other_cpu()
    return busy


def report_plan(compiled: dict[str, Path]) -> None:
    results = {}
    for version, path in compiled.items():
        print(f"\n{version}")
        for units in COMPUTE_UNIT_NAMES:
            r = results[f"{version}/{units}"] = run_child("--plan-one", path, units)
            if "error" in r:
                print(f"  {units:<12} FAILED: {r['error']}")
                continue
            print(f"  {units:<12} " + ", ".join(
                f"{chip} {n} operations ({r['cost_share'][chip]:.0%} of the estimated cost)"
                for chip, n in sorted(r["operations"].items())))
    (OUT_DIR / "compute_plan.json").write_text(json.dumps(results, indent=1))


def report_speed(tests: list[dict]) -> None:
    rows = defaultdict(list)
    for t in tests:
        if "error" not in t:
            rows[t["version"], t["units"]].append(t)
    middle = {k: statistics.median(t["median_ms"] for t in v) for k, v in rows.items()}
    print(f"\n{'':<10}{'setting':<13}{'median':>9}{'fastest':>9}{'slowest':>9}{'spread':>8}  rounds")
    for (version, units), v in sorted(
            rows.items(), key=lambda i: (list(MODELS).index(i[0][0]), COMPUTE_UNIT_NAMES.index(i[0][1]))):
        medians = [t["median_ms"] for t in v]
        spread = (max(medians) - min(medians)) / middle[version, units]
        print(f"{version:<10}{units:<13}{middle[version, units]:>9.2f}{min(medians):>9.2f}"
              f"{max(medians):>9.2f}{spread:>8.1%}  {len(v)}")
    print(f"\nSpeed rule on {RULE_UNITS}: at most {MAX_SLOWDOWN - 1:.0%} slower than float16")
    base = {t["round"]: t["median_ms"] for t in rows["float16", RULE_UNITS]}
    for version in MODELS:
        ratio = middle[version, RULE_UNITS] / middle["float16", RULE_UNITS]
        each = [t["median_ms"] / base[t["round"]] for t in rows[version, RULE_UNITS]]
        print(f"  {version:<10}{ratio - 1:+7.1%} (per round {min(each) - 1:+.1%} to {max(each) - 1:+.1%})"
              f"   {'pass' if ratio <= MAX_SLOWDOWN else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Speed of each version per compute setting.")
    parser.add_argument("--plan", action="store_true", help="only record the planned chips")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--seed", type=int, default=0, help="for the random test order")
    parser.add_argument("--time-one", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--plan-one", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.time_one or args.plan_one:  # child process
        result = time_one(*args.time_one) if args.time_one else plan_one(*args.plan_one)
        print("RESULT " + json.dumps(result))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        compiled = compile_all(Path(tmp))
        if args.plan:
            report_plan(compiled)
            return

        if problem := not_ready():
            raise SystemExit(f"Not started: {problem}.")
        rng = random.Random(args.seed)
        tests, started = [], time.monotonic()
        for round_no in range(1, args.rounds + 1):
            order = [(v, u) for v in MODELS for u in COMPUTE_UNIT_NAMES]
            rng.shuffle(order)
            for version, units in order:
                if problem := not_ready():
                    raise SystemExit(f"Stopped in round {round_no}: {problem}.")
                busy = wait_until_quiet()
                result = run_child("--time-one", compiled[version], units)
                test = {"round": round_no, "version": version, "units": units,
                        "other_cpu_before": round(busy), **result}
                if "error" not in result:
                    test["median_ms"] = statistics.median(result["times_ms"])
                else:
                    print(f"FAILED {version} {units}: {result['error']}")
                tests.append(test)
            print(f"round {round_no} done after {time.monotonic() - started:.0f} s", flush=True)
            # Saved after every round, so a stopped run still leaves its results.
            (OUT_DIR / "speed.json").write_text(json.dumps(
                {"warmup": WARMUP, "runs": RUNS, "seed": args.seed, "tests": tests}, indent=1))
    report_speed(tests)


if __name__ == "__main__":
    main()
