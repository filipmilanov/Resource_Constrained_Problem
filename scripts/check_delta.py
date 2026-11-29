"""Check that delta evaluation equals full evaluation on whole neighborhoods and time both."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from rckst.core import RCKSTFileManager, RCKSTTaskConfig, RCKSTTaskOptions
from rckst.neighborhoods import ExtensionNeighborhood, ShiftNeighborhood, SwapNeighborhood
from rckst.tasks import DeterministicConstructionTask, RandomizedConstructionTask
from rckst.tasks.vnd import delta_state, evaluate_batch, evaluate_batch_delta

INSTANCE = Path(__file__).resolve().parent.parent / "assets" / "instances" / "test" / "100" / "n100_k30_m2_s20001.txt"
SEEDS = range(5)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else INSTANCE
    instance = RCKSTFileManager.load_instance(path)
    neighborhoods = {"shift": ShiftNeighborhood(), "extension": ExtensionNeighborhood(), "swap": SwapNeighborhood()}
    starts = [DeterministicConstructionTask().solve(RCKSTTaskConfig(instance, RCKSTTaskOptions(params={"rootRetries": 1})))]
    starts += [RandomizedConstructionTask().solve(RCKSTTaskConfig(instance, RCKSTTaskOptions(seed=s, params={"rootRetries": 1}))) for s in SEEDS]
    print(f"instance={instance.name} starts={len(starts)}")

    for name, neighborhood in neighborhoods.items():
        checked = 0
        fullTime = deltaTime = 0.0
        for start in starts:
            config = RCKSTTaskConfig(instance)
            state = delta_state(instance, start.edges)
            for candidates, removed in neighborhood.generate_batches(config, start, 1024):
                t = perf_counter()
                fullWeights, fullFeasible = evaluate_batch(instance, candidates)
                fullTime += perf_counter() - t
                t = perf_counter()
                deltaWeights, deltaFeasible = evaluate_batch_delta(instance, start.edges, state, candidates, removed)
                deltaTime += perf_counter() - t
                assert np.array_equal(fullWeights, deltaWeights), f"{name}: weights differ"
                assert np.array_equal(fullFeasible, deltaFeasible), f"{name}: feasibility differs"
                checked += candidates.shape[0]
        print(f"{name:<10} neighbors={checked:<8} full={fullTime:.4f}s delta={deltaTime:.4f}s speedup={fullTime / max(deltaTime, 1e-9):.1f}x  OK")


if __name__ == "__main__":
    main()
