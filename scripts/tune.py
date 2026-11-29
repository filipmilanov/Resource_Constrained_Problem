"""Manual parameter tuning (task 10).
One-factor-at-a-time: every experiment varies one parameter, all others are fixed to the values in
TUNED (the defaults of the code, overwritten by what earlier experiments selected). Tuning only uses
instances/train; `final` compares default and tuned settings on instances/test.
"""

import csv
import sys
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

from rckst.core import RCKSTFileManager, RCKSTTaskConfig, RCKSTTaskOptions
from rckst.neighborhoods import ExtensionNeighborhood, ShiftNeighborhood, SwapNeighborhood
from rckst.tasks import GRASPTask, GVNSTask

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "assets" / "instances" / "train"
TEST = ROOT / "assets" / "instances" / "test"
OUT = ROOT / "docs" / "results" / "tuning"

# GRASP uses seed, seed+1, ..., seed+graspIterations-1 internally, so the seeds are far apart
SEEDS = [0, 1000, 2000]

# one instance of every (size, m) type up to n=500, the first file in name order
TRAIN_TYPES = ["n100_k30_m2", "n100_k30_m3", "n200_k60_m2", "n200_k60_m3", "n500_k150_m2", "n500_k150_m3"]
TEST_TYPES = ["n50_k15_m2", "n50_k15_m3", "n100_k30_m2", "n100_k30_m3", "n200_k60_m2", "n200_k60_m3", "n500_k150_m2", "n500_k150_m3"]

DEFAULT = {
    "neighborhoods": "shift extension swap",
    "construction": {"alpha": 0.9, "temperature": 1.0, "rootRetries": 50},
    "vnd": {"mode": "first_improvement"},
    "grasp": {"graspIterations": 10},
    "gvns": {"gvnsIterations": 20, "maxShake": 3},
}

# selected values; filled in after each experiment (see problem/task10.md)
TUNED = {
    "neighborhoods": "shift extension swap",
    "construction": {"alpha": 0.7, "temperature": 0.003, "rootRetries": 50},
    "vnd": {"mode": "first_improvement"},
    "grasp": {"graspIterations": 20},
    "gvns": {"gvnsIterations": 20, "maxShake": 20, "alpha": 0.99},
}

# experiment name -> (task, group of the varied parameter, parameter, values)
EXPERIMENTS = {
    "grasp_temperature": ("grasp", "construction", "temperature", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]),
    "grasp_alpha": ("grasp", "construction", "alpha", [0.5, 0.7, 0.9, 0.97, 0.99]),
    "grasp_rootRetries": ("grasp", "construction", "rootRetries", [1, 5, 20, 50]),
    "vnd_mode": ("grasp", "vnd", "mode", ["first_improvement", "best_improvement"]),
    "vnd_order": ("grasp", None, "neighborhoods", ["shift extension swap", "shift swap extension", "extension swap", "swap extension shift"]),
    "grasp_iterations": ("grasp", "grasp", "graspIterations", [5, 10, 20, 40]),
    # gvns starts from the deterministic construction, so it gets its own alpha (overrides the construction alpha)
    "gvns_alpha": ("gvns", "gvns", "alpha", [0.5, 0.7, 0.9, 0.97, 0.99]),
    "gvns_maxShake": ("gvns", "gvns", "maxShake", [1, 3, 5, 10, 20, 40]),
    "gvns_iterations": ("gvns", "gvns", "gvnsIterations", [10, 20, 50, 100]),
}

TASKS = {"grasp": GRASPTask, "gvns": GVNSTask}
NEIGHBORHOODS = {"shift": ShiftNeighborhood, "extension": ExtensionNeighborhood, "swap": SwapNeighborhood}
FIELDS = ["experiment", "value", "instance", "seed", "weight", "feasible", "seconds"]


def instances(folder: Path, types: list[str], perType: int) -> list[Path]:
    paths = []
    for t in types:
        size = t.split("_")[0][1:]
        paths += sorted((folder / size).glob(f"{t}_s*.txt"))[:perType]
    return paths


def params_for(settings: dict, task: str) -> dict:
    params = {**settings["construction"], **settings["vnd"]}
    if task in ("grasp", "gvns"):
        params |= settings[task]
    return params


def run(job: tuple) -> dict:
    experiment, value, task, path, seed, params, neighborhoods = job
    instance = RCKSTFileManager.load_instance(Path(path))
    config = RCKSTTaskConfig(instance, RCKSTTaskOptions(seed=seed, params=dict(params)), [NEIGHBORHOODS[n]() for n in neighborhoods.split()])
    start = perf_counter()
    solution = TASKS[task]().solve(config)
    seconds = round(perf_counter() - start, 3)
    return {"experiment": experiment, "value": value, "instance": instance.name, "seed": seed, "weight": solution.total_weight, "feasible": solution.feasible, "seconds": seconds}


def run_jobs(jobs: list[tuple], file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with Pool() as pool, file.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(run, jobs), 1):
            writer.writerow(row)
            f.flush()
            print(f"\r{file.stem}: {i}/{len(jobs)}", end="", flush=True)
    print()


def sweep(name: str) -> None:
    task, group, param, values = EXPERIMENTS[name]
    jobs = []
    for value in values:
        settings = {k: (dict(v) if isinstance(v, dict) else v) for k, v in TUNED.items()}
        if group is None:
            settings[param] = value
        else:
            settings[group][param] = value
        for path in instances(TRAIN, TRAIN_TYPES, 1):
            for seed in SEEDS:
                jobs.append((name, str(value), task, str(path), seed, params_for(settings, task), settings["neighborhoods"]))
    run_jobs(jobs, OUT / f"{name}.csv")


def final() -> None:
    jobs = []
    for label, settings in (("default", DEFAULT), ("tuned", TUNED)):
        for task in ("grasp", "gvns"):
            for path in instances(TEST, TEST_TYPES, 2):
                for seed in SEEDS:
                    jobs.append(("final", f"{task}/{label}", task, str(path), seed, params_for(settings, task), settings["neighborhoods"]))
    run_jobs(jobs, OUT / "final.csv")


def load(files: list[Path]) -> list[dict]:
    rows = []
    for file in files:
        with file.open() as f:
            for row in csv.DictReader(f):
                row["weight"], row["seconds"], row["feasible"] = float(row["weight"]), float(row["seconds"]), row["feasible"] == "True"
                rows.append(row)
    return rows


def summary(names: list[str]) -> None:
    # best known = best feasible weight found for an instance in any tuning run
    allRows = load(sorted(OUT.glob("*.csv")))
    best: dict[str, float] = {}
    for row in allRows:
        if row["feasible"]:
            best[row["instance"]] = min(best.get(row["instance"], float("inf")), row["weight"])

    for name in names:
        rows = [row for row in allRows if row["experiment"] == name]
        if not rows:
            continue
        print(f"\n### {name}\n")
        print("| value | feasible | mean gap % | max gap % | mean seconds |")
        print("|---|---|---|---|---|")
        for value in dict.fromkeys(row["value"] for row in rows):
            group = [row for row in rows if row["value"] == value]
            feasible = [row for row in group if row["feasible"]]
            gaps = [100 * (row["weight"] - best[row["instance"]]) / best[row["instance"]] for row in feasible]
            meanGap = f"{sum(gaps) / len(gaps):.2f}" if gaps else "-"
            maxGap = f"{max(gaps):.2f}" if gaps else "-"
            seconds = sum(row["seconds"] for row in group) / len(group)
            print(f"| {value} | {len(feasible)}/{len(group)} | {meanGap} | {maxGap} | {seconds:.2f} |")


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if name == "final":
        final()
        summary(["final"])
    elif name == "summary":
        summary([*EXPERIMENTS, "final"])
    elif name in EXPERIMENTS:
        sweep(name)
        summary([name])
    else:
        sys.exit(f"unknown experiment {name}, choose one of: {', '.join([*EXPERIMENTS, 'final', 'summary'])}")


if __name__ == "__main__":
    main()
