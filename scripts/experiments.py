"""Overview experiments (task 11): all algorithms on instances of different sizes.
Settings are the tuned values of task 10. Gap is relative to the best feasible objective found for the
instance by any algorithm and seed.
"""

import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

from rckst.core import RCKSTFileManager, RCKSTTaskConfig, RCKSTTaskOptions
from rckst.neighborhoods import ExtensionNeighborhood, ShiftNeighborhood, SwapNeighborhood
from rckst.tasks import BeamSearchTask, DeterministicConstructionTask, GRASPTask, GVNSTask, LocalSearchTask, RandomizedConstructionTask, VNDTask
from rckst.tasks.vnd import STATS

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "assets" / "instances" / "test"
OUT = ROOT / "docs" / "results" / "overview.csv"

# (size, instances per m, seeds). 1000 and 2000 are expensive (GRASP takes minutes), larger sizes are not run.
SIZES = [(50, 3, 5), (100, 3, 5), (200, 3, 5), (500, 3, 5), (1000, 2, 3), (2000, 1, 3)]
NEIGHBORHOODS = {"shift": ShiftNeighborhood, "extension": ExtensionNeighborhood, "swap": SwapNeighborhood}
VND_ORDER = ["shift", "extension", "swap"]

FIRST = {"mode": "first_improvement"}
# name -> (task, neighborhoods, params, deterministic); parameters from task 10
ALGORITHMS = {
    "deterministic": (DeterministicConstructionTask, [], {"alpha": 0.99}, True),
    "randomized": (RandomizedConstructionTask, [], {"alpha": 0.7, "temperature": 0.003}, False),
    "beam_search": (BeamSearchTask, [], {"beta": 5}, True),
    "local_search": (LocalSearchTask, ["extension"], {"alpha": 0.99, **FIRST}, True),
    "vnd": (VNDTask, VND_ORDER, {"alpha": 0.99, **FIRST}, True),
    "grasp": (GRASPTask, VND_ORDER, {"alpha": 0.7, "temperature": 0.003, "graspIterations": 20, **FIRST}, False),
    "gvns": (GVNSTask, VND_ORDER, {"alpha": 0.99, "maxShake": 20, "gvnsIterations": 20, **FIRST}, False),
}
FIELDS = ["algorithm", "instance", "n", "m", "seed", "weight", "feasible", "seconds", "iterations", "evaluated"]


def run(job: tuple) -> dict:
    algorithm, path, seed = job
    task, neighborhoods, params, _ = ALGORITHMS[algorithm]
    instance = RCKSTFileManager.load_instance(Path(path))
    config = RCKSTTaskConfig(instance, RCKSTTaskOptions(seed=seed, params=dict(params)), [NEIGHBORHOODS[n]() for n in neighborhoods] or None)
    STATS.update(evaluated=0, iterations=0)
    start = perf_counter()
    solution = task().solve(config)
    seconds = round(perf_counter() - start, 3)
    return {
        "algorithm": algorithm, "instance": instance.name, "n": instance.n, "m": instance.m, "seed": seed,
        "weight": solution.total_weight, "feasible": solution.feasible, "seconds": seconds,
        "iterations": STATS["iterations"], "evaluated": STATS["evaluated"],
    }


def jobs() -> list[tuple]:
    result = []
    for size, perM, seeds in SIZES:
        for m in (2, 3):
            for path in sorted((TEST / str(size)).glob(f"n{size}_*_m{m}_s*.txt"))[:perM]:
                for algorithm, (_, _, _, deterministic) in ALGORITHMS.items():
                    # seeds are far apart, GRASP uses seed, seed+1, ... internally
                    for seed in [0] if deterministic else [i * 1000 for i in range(seeds)]:
                        result.append((algorithm, str(path), seed))
    # long jobs first so the pool is not waiting for one big job at the end
    return sorted(result, key=lambda j: -int(Path(j[1]).name.split("_")[0][1:]))


def run_all() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    allJobs = jobs()
    with Pool(10) as pool, OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(run, allJobs), 1):
            writer.writerow(row)
            f.flush()
            print(f"\r{i}/{len(allJobs)}", end="", flush=True)
    print()


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summary() -> None:
    with OUT.open() as f:
        rows = [{**r, "n": int(r["n"]), "weight": float(r["weight"]), "seconds": float(r["seconds"]), "iterations": int(r["iterations"]),
                 "evaluated": int(r["evaluated"]), "feasible": r["feasible"] == "True"} for r in csv.DictReader(f)]
    best: dict[str, float] = {}
    for r in rows:
        if r["feasible"]:
            best[r["instance"]] = min(best.get(r["instance"], float("inf")), r["weight"])
    for r in rows:
        r["gap"] = 100 * (r["weight"] - best[r["instance"]]) / best[r["instance"]] if r["feasible"] and r["instance"] in best else None

    sizes = sorted({r["n"] for r in rows})
    for title, key, fmt in (
        ("Mean objective value (feasible runs)", "weight", "{:.0f}"), ("Mean gap to best known in % (feasible runs)", "gap", "{:.2f}"),
        ("Mean runtime in seconds", "seconds", "{:.3f}"), ("Mean VND iterations", "iterations", "{:.0f}"), ("Mean evaluated neighbors", "evaluated", "{:.0f}"),
    ):
        print(f"\n### {title}\n")
        print("| algorithm | " + " | ".join(f"n={n}" for n in sizes) + " |")
        print("|---|" + "---|" * len(sizes))
        for algorithm in ALGORITHMS:
            cells = []
            for n in sizes:
                group = [r for r in rows if r["algorithm"] == algorithm and r["n"] == n and (key not in ("weight", "gap") or r["feasible"])]
                cells.append(fmt.format(mean([r[key] for r in group])) if group else "-")
            print(f"| {algorithm} | " + " | ".join(cells) + " |")

    print("\n### Feasible runs\n")
    print("| algorithm | " + " | ".join(f"n={n}" for n in sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    for algorithm in ALGORITHMS:
        cells = []
        for n in sizes:
            group = [r for r in rows if r["algorithm"] == algorithm and r["n"] == n]
            cells.append(f"{sum(r['feasible'] for r in group)}/{len(group)}")
        print(f"| {algorithm} | " + " | ".join(cells) + " |")

    wins: dict[str, int] = defaultdict(int)
    perInstance = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["feasible"]:
            perInstance[r["instance"]][r["algorithm"]].append(r["weight"])
    for algorithms in perInstance.values():
        wins[min(algorithms, key=lambda a: min(algorithms[a]))] += 1
    print(f"\nInstances: {len(perInstance)}. Instances where the algorithm found the best known solution: {dict(wins)}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if command == "run":
        run_all()
        summary()
    elif command == "summary":
        summary()
    else:
        sys.exit("usage: experiments.py run|summary")
