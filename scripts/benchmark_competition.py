"""Time construction methods and one local search iteration on large test instances."""

from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from rckst.core import RCKSTFileManager, RCKSTTaskConfig, RCKSTTaskOptions
from rckst.neighborhoods import ExtensionNeighborhood, ShiftNeighborhood, SwapNeighborhood
from rckst.tasks import BeamSearchTask, DeterministicConstructionTask, LocalSearchTask, RandomizedConstructionTask


INSTANCE_DIR = Path(__file__).resolve().parent.parent / "assets" / "instances" / "test" / "1000"
SEED = 42
BEAM_WIDTH = 5
ROOT_RETRIES = 1
BATCH_SIZE = 2**7
PROGRESS_SECONDS = 10


def main() -> None:
    paths = sorted(INSTANCE_DIR.glob("*.txt"))[:1]
    results = []
    totalStart = perf_counter()
    print(f"instances={INSTANCE_DIR}", flush=True)
    print(f"seed={SEED} beta={BEAM_WIDTH} rootRetries={ROOT_RETRIES} batchSize={BATCH_SIZE} localSearch=best_improvement, one iteration", flush=True)

    for path in paths:
        print(f"\n{path.name}", flush=True)
        instance = RCKSTFileManager.load_instance(path)
        constructions = [
            ("deterministic_construction", DeterministicConstructionTask(), {"rootRetries": ROOT_RETRIES}),
            ("randomized_construction", RandomizedConstructionTask(), {"rootRetries": ROOT_RETRIES}),
             ("beam_search", BeamSearchTask(), {"beta": BEAM_WIDTH}),
        ]
        startSolution = None
        for name, task, params in constructions:
            config = RCKSTTaskConfig(instance, RCKSTTaskOptions(seed=SEED, params=params))
            print(f"  {name}: running", flush=True)
            start = perf_counter()
            solution = task.solve(config)
            elapsed = perf_counter() - start
            results.append((path.name, name, elapsed, solution))
            print(f"  {name}: {elapsed:.4f}s weight={solution.total_weight} feasible={solution.feasible}", flush=True)
            if startSolution is None:
                startSolution = solution

        for name, neighborhood in [("shift", ShiftNeighborhood()), ("extension", ExtensionNeighborhood()), ("swap", SwapNeighborhood())]:
            params = {"initialSolution": startSolution, "mode": "best_improvement", "maxIterations": 5, "batchSize": BATCH_SIZE}
            config = RCKSTTaskConfig(instance, RCKSTTaskOptions(seed=SEED, params=params), neighborhood)
            label = f"local_search/{name}"
            print(f"  {label}: running", flush=True)
            start = perf_counter()
            done = Event()

            def progress() -> None:
                while not done.wait(PROGRESS_SECONDS):
                    print(f"  {label}: still running ({perf_counter() - start:.1f}s)", flush=True)

            reporter = Thread(target=progress, daemon=True)
            reporter.start()
            solution = LocalSearchTask().solve(config)
            elapsed = perf_counter() - start
            done.set()
            reporter.join()
            results.append((path.name, label, elapsed, solution))
            print(f"  {label}: {elapsed:.4f}s weight={solution.total_weight} feasible={solution.feasible}", flush=True)

    print("\nFinal report", flush=True)
    print(f"{'instance':<32} {'method':<28} {'seconds':>12}  result", flush=True)
    for instanceName, name, elapsed, solution in results:
        print(f"{instanceName:<32} {name:<28} {elapsed:>12.4f}  weight={solution.total_weight} feasible={solution.feasible}", flush=True)
    print(f"Total elapsed: {perf_counter() - totalStart:.4f}s", flush=True)


if __name__ == "__main__":
    main()
