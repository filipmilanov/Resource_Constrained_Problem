import logging

from rckst.core.models import RCKSTSolution, RCKSTTask, RCKSTTaskConfig
from rckst.neighborhoods import ExtensionNeighborhood
from rckst.tasks.vnd import VNDTask


class LocalSearchTask(RCKSTTask):
    @property
    def name(self) -> str:
        return "local_search"

    def solve(self, config: RCKSTTaskConfig) -> RCKSTSolution:
        """
        Basic Local Search framework.

        Applies iterative improvement on a given neighborhood structure using the configured
        step function (mode="best_improvement", "first_improvement", or "random_step") until
        a local optimum or maxIterations is reached. This is a special case of the vnd implementation
        with a single neighborhood

        params[mode] step function to use ("best_improvement", "first_improvement", "random_step") default "best_improvement"
        params[maxIterations] maximum number of improvement iterations default 1000
        params[batchSize] chunk batch size passed to neighborhood evaluations default 1024
        params[initialSolution] optional starting RCKSTSolution. If None, DeterministicConstructionTask is used.
        """
        assert config.neighborhood is not None
        neighborhoods = config.neighborhood if isinstance(config.neighborhood, list) else [config.neighborhood]
        assert len(neighborhoods) == 1
        logger = logging.getLogger(__name__)
        logger.info("local_search started instance=%s", config.instance.name)
        solution = VNDTask().solve(RCKSTTaskConfig(config.instance, config.options, neighborhoods))
        logger.info("local_search finished weight=%s feasible=%s", solution.total_weight, solution.feasible)
        return solution
