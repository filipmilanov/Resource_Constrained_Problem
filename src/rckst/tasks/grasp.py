import logging
import time

from rckst.core.models import RCKSTError, RCKSTNeighborhood, RCKSTSolution, RCKSTTask, RCKSTTaskConfig, RCKSTTaskOptions, TaskParams
from rckst.tasks.randomized_construction import RandomizedConstructionTask
from rckst.tasks.vnd import VNDTask


class GRASPTask(RCKSTTask):
    @property
    def name(self) -> str:
        return "grasp"

    def solve(self, config: RCKSTTaskConfig) -> RCKSTSolution:
        """
        Repeatedly construct a random solution and improve it with VND. The best feasible solution is
        returned, or the best infeasible solution if no feasible solution was found.

        params[graspIterations] number of constructions, default 10
        params[mode] VND step function, default first_improvement
        Other parameters are passed to randomized construction and VND.
        """
        iterations = config.options.params.get("graspIterations", 10)
        neighborhoods = config.neighborhood

        assert type(iterations) is int and iterations > 0
        assert neighborhoods
        if not isinstance(neighborhoods, list):
            neighborhoods = [neighborhoods]
        

        construction = RandomizedConstructionTask()
        vnd = VNDTask()
        logger = logging.getLogger(__name__)
        bestSolution: RCKSTSolution | None = None
        iteration: int = 0

        # construct a new tree for every restart. a different seed makes the starts reproducible without
        # constructing the same random tree in every iteration
        while iteration < iterations:
            seed: int = (config.options.seed + iteration) % (2**64)
            params: TaskParams = config.options.params.copy()
            constructionConfig = RCKSTTaskConfig(config.instance, RCKSTTaskOptions(seed=seed, params=params))
            constructionStart: float = time.perf_counter()
            
            solution = construction.solve(constructionConfig)
            
            constructionTime: float = time.perf_counter() - constructionStart

            constructed = solution
            localSearchStart: float = time.perf_counter()
            searchParams: TaskParams = config.options.params.copy()
            searchParams["initialSolution"] = constructed
            searchParams.setdefault("mode", "first_improvement")
            vndConfig = RCKSTTaskConfig(config.instance, RCKSTTaskOptions(seed=seed, params=searchParams), neighborhoods)
            solution = vnd.solve(vndConfig)
            localSearchTime: float = time.perf_counter() - localSearchStart

            if bestSolution is None or (solution.feasible and not bestSolution.feasible) or (solution.feasible == bestSolution.feasible and solution.total_weight < bestSolution.total_weight):
                bestSolution = solution
            logger.info(
                "GRASP iteration=%d seed=%s construction_weight=%s construction_feasible=%s construction_seconds=%.3f "
                "local_weight=%s local_feasible=%s local_seconds=%.3f best_weight=%s best_feasible=%s",
                iteration + 1, seed, constructed.total_weight, constructed.feasible, constructionTime,
                solution.total_weight, solution.feasible, localSearchTime, bestSolution.total_weight, bestSolution.feasible,
            )
            iteration += 1

        if bestSolution is None:
            raise RCKSTError("GRASP could not construct a solution")
        return bestSolution
