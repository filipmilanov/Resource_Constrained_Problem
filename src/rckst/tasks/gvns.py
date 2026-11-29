import logging

from rckst.core.models import RCKSTSolution, RCKSTTask, RCKSTTaskConfig, RCKSTTaskOptions
from rckst.tasks.deterministic_construction import DeterministicConstructionTask
from rckst.tasks.vnd import VNDTask, evaluate_batch


def _better(a: RCKSTSolution, b: RCKSTSolution) -> bool:
    return (a.feasible and not b.feasible) or (a.feasible == b.feasible and a.total_weight < b.total_weight)


class GVNSTask(RCKSTTask):
    @property
    def name(self) -> str:
        return "gvns"

    def solve(self, config: RCKSTTaskConfig) -> RCKSTSolution:
        """
        General Variable Neighborhood Search on top of the VND.

        Loop: shake the current solution with s random moves, improve it with VND and accept it if it
        is better. After an improvement s is reset to 1, otherwise s grows until maxShake.

        params[gvnsIterations] number of shake + VND rounds, default 20
        params[maxShake] maximal number of random moves in one shake, default 3
        params[initialSolution] starting solution; if not provided deterministic construction is used
        Other parameters (mode, batchSize, maxIterations) are passed to the VND.
        """
        iterations = config.options.params.get("gvnsIterations", 20)
        maxShake = config.options.params.get("maxShake", 3)
        initialSolution = config.options.params.get("initialSolution")
        neighborhoods = config.neighborhood
        assert type(iterations) is int and iterations > 0
        assert type(maxShake) is int and maxShake > 0
        assert neighborhoods
        if not isinstance(neighborhoods, list):
            neighborhoods = [neighborhoods]

        logger = logging.getLogger(__name__)
        logger.info("gvns started instance=%s", config.instance.name)
        vnd = VNDTask()

        def runVnd(start: RCKSTSolution, seed: int) -> RCKSTSolution:
            params = config.options.params.copy()
            params["initialSolution"] = start
            params.setdefault("mode", "first_improvement")
            return vnd.solve(RCKSTTaskConfig(config.instance, RCKSTTaskOptions(seed=seed, params=params), neighborhoods))

        if initialSolution is None:
            # copy the params because the deterministic construction overwrites the temperature
            start = DeterministicConstructionTask().solve(RCKSTTaskConfig(config.instance, RCKSTTaskOptions(config.options.seed, config.options.params.copy())))
        else:
            start = initialSolution
        current = runVnd(start, config.options.seed)
        best = current

        shake = 1
        for i in range(iterations):
            # shaking: s random moves in randomly chosen neighborhoods
            shaken = current
            for _ in range(shake):
                neighborhood = neighborhoods[config.rng.integers(len(neighborhoods))]
                candidate = neighborhood.sample_random(config, shaken)
                if candidate is None:
                    break
                weights, feasible = evaluate_batch(config.instance, candidate[None, ...])
                shaken = RCKSTSolution(config.instance.name, candidate, weights[0].item(), bool(feasible[0]))

            improved = runVnd(shaken, config.options.seed + i + 1)
            if _better(improved, current):
                current = improved
                shake = 1
                if _better(current, best):
                    best = current
            else:
                shake = shake + 1 if shake < maxShake else 1
            logger.info("gvns iteration=%d shake=%d current_weight=%s best_weight=%s best_feasible=%s", i + 1, shake, current.total_weight, best.total_weight, best.feasible)

        logger.info("gvns finished weight=%s feasible=%s", best.total_weight, best.feasible)
        return best
