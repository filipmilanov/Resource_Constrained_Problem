import logging

from rckst.core.models import RCKSTSolution, RCKSTTask, RCKSTTaskConfig, RCKSTError
from .randomized_construction import RandomizedConstructionTask


class DeterministicConstructionTask(RCKSTTask):
    def __init__(self) -> None:
        super().__init__()
        self._randConstruction = RandomizedConstructionTask()

    @property
    def name(self) -> str:
        return "deterministic_construction"

    def solve(self, config: RCKSTTaskConfig) -> RCKSTSolution:
        """
        special case of randomized construction with temperature 0 always select the node with
        the highest score
        """
        config.options.params["temperature"] = 0
        logger = logging.getLogger(__name__)
        logger.info("deterministic_construction started instance=%s", config.instance.name)
        solution = self._randConstruction.solve(config)
        logger.info("deterministic_construction finished weight=%s feasible=%s", solution.total_weight, solution.feasible)
        return solution
