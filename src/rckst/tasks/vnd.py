import logging

import numpy as np
from jaxtyping import Bool, Int
from numpy import ndarray

from rckst.core.models import RCKSTError, RCKSTInstance, RCKSTNeighborhood, RCKSTSolution, RCKSTTask, RCKSTTaskConfig
from rckst.tasks.deterministic_construction import DeterministicConstructionTask


def evaluate_batch(inst: RCKSTInstance, candidateEdges: Int[ndarray, "B 2 (k-1)"]) -> tuple[Int[ndarray, "B"], Bool[ndarray, "B"]]:
    """
    Evaluates a batch of candidate solutions in a fully vectorized NumPy call.
    Returns (totalWeights, isFeasible).
    """
    B = candidateEdges.shape[0]
    u = candidateEdges[:, 0, :]
    v = candidateEdges[:, 1, :]
    edgeIds = inst.edge_lookup[u, v]

    totalWeights: Int[ndarray, "B"] = inst.edge_weights[edgeIds].sum(axis=-1)
    edgeCostsSum: Int[ndarray, "B m"] = inst.edge_costs[edgeIds].sum(axis=1)

    nodes: Int[ndarray, "B 2*(k-1)"] = np.sort(candidateEdges.reshape(B, -1), axis=1)
    uniqueNodesMask: Bool[ndarray, "B 2*(k-1)"] = np.ones_like(nodes, dtype=np.bool_)
    uniqueNodesMask[:, 1:] = nodes[:, 1:] != nodes[:, :-1]
    nodeYieldsSum: Int[ndarray, "B m"] = (inst.node_resources[nodes - 1] * uniqueNodesMask[..., None]).sum(axis=1)

    resourceSlack = nodeYieldsSum - edgeCostsSum
    isFeasible: Bool[ndarray, "B"] = (resourceSlack >= 0).all(axis=-1)

    return totalWeights, isFeasible


class VNDTask(RCKSTTask):
    @property
    def name(self) -> str:
        return "vnd"
    
    def solveBestImprovement(self, neigh: RCKSTNeighborhood, config: RCKSTTaskConfig, current: RCKSTSolution) -> tuple[RCKSTSolution, int | float, bool]:
        batchSize = config.options.params.get("batchSize", 1024)
        assert isinstance(batchSize, int) and batchSize > 0
        bestSolution = current

        for candidates in neigh.generate_batches(config, current, batchSize):
            if candidates.shape[0] > 0:
                weights, feasible = evaluate_batch(config.instance, candidates)
                if bestSolution.feasible:
                    mask: Bool[ndarray, "B"] = feasible & (weights < bestSolution.total_weight)
                else:
                    mask: Bool[ndarray, "B"] = feasible | (weights < bestSolution.total_weight)
                if np.any(mask):
                    if np.any(mask & feasible):
                        mask &= feasible
                    indices: Int[ndarray, "C"] = np.where(mask)[0]
                    bestIndex: np.integer = indices[np.argmin(weights[indices])]
                    bestSolution = RCKSTSolution(config.instance.name, candidates[bestIndex].copy(), weights[bestIndex].item(), bool(feasible[bestIndex]))
        return bestSolution, bestSolution.total_weight, bestSolution.feasible
        
    def solveFirstImprovement(self, neigh: RCKSTNeighborhood, config: RCKSTTaskConfig, current: RCKSTSolution) -> tuple[RCKSTSolution, int | float, bool]:
        batchSize = config.options.params.get("batchSize", 1024)
        assert isinstance(batchSize, int) and batchSize > 0

        for candidates in neigh.generate_batches(config, current, batchSize):
            if candidates.shape[0] > 0:
                weights, feasible = evaluate_batch(config.instance, candidates)
                if current.feasible:
                    mask: Bool[ndarray, "B"] = feasible & (weights < current.total_weight)
                else:
                    mask: Bool[ndarray, "B"] = feasible | (weights < current.total_weight)
                indices: Int[ndarray, "C"] = np.where(mask)[0]
                if indices.size > 0:
                    index = indices[0]
                    solution = RCKSTSolution(config.instance.name, candidates[index].copy(), weights[index].item(), bool(feasible[index]))
                    return solution, solution.total_weight, solution.feasible
        return current, current.total_weight, current.feasible

    
    def solveRandomImprovement(self, neigh: RCKSTNeighborhood, config: RCKSTTaskConfig, current: RCKSTSolution) -> tuple[RCKSTSolution, int | float, bool]:
        nextS = neigh.sample_random(config, current)
        if nextS is None:
            return current, current.total_weight, current.feasible
        weights, feasible = evaluate_batch(config.instance, nextS[None, ...])
        score, isFeasible = weights[0].item(), bool(feasible[0])
        if (isFeasible and not current.feasible) or (isFeasible == current.feasible and score < current.total_weight):
            nextSolution = RCKSTSolution(config.instance.name, nextS.copy(), score, isFeasible)
            return nextSolution, score, isFeasible
        return current, current.total_weight, current.feasible
    
    
    def solve(self, config: RCKSTTaskConfig) -> RCKSTSolution:
        """
        Variable Neighborhood Descent (VND) switches in each local search step the neighborhood 
        to one of the provided in the config. 

        params[mode] step function to use ("best_improvement", "first_improvement", "random_step") default "best_improvement"
        params[maxIterations] maximum number of improvement iterations default 1000 if negative iterates for ever
        params[batchSize] chunk batch size, how many neighborhood are generated at ones default 1024
        params[initialSolution] starting solution; if not provided deterministic construction is used
        """
        mode = config.options.params.get("mode", "best_improvement")
        maxIterations = config.options.params.get("maxIterations", 1000)
        batchSize = config.options.params.get("batchSize", 1024)
        initialSolution = config.options.params.get("initialSolution")
        
        
        assert mode in ["best_improvement", "first_improvement", "random_step"]
        assert isinstance(maxIterations, int)
        assert type(config.neighborhood) == list and len(config.neighborhood) >= 1        
        assert initialSolution is None or isinstance(initialSolution, RCKSTSolution)

        logger = logging.getLogger(__name__)
        logger.info("vnd started instance=%s mode=%s", config.instance.name, mode)
        
        config.rng = np.random.default_rng(config.options.seed % (2**64))
            
        current = initialSolution if initialSolution is not None else DeterministicConstructionTask().solve(config)
        bestSolution = current

        neighborhoodIndex = 0
        i = 0
        while neighborhoodIndex < len(config.neighborhood) and (i < maxIterations or maxIterations < 0):
            neighborhood = config.neighborhood[neighborhoodIndex]
            if mode == "best_improvement":
                solution, score, feasible = self.solveBestImprovement(neighborhood, config, current)
            elif mode == "first_improvement":
                solution, score, feasible = self.solveFirstImprovement(neighborhood, config, current)
            else:
                solution, score, feasible = self.solveRandomImprovement(neighborhood, config, current)
            if (feasible and not current.feasible) or (feasible == current.feasible and score < current.total_weight):
                current = solution
                if (current.feasible and not bestSolution.feasible) or (current.feasible == bestSolution.feasible and current.total_weight < bestSolution.total_weight):
                    bestSolution = current
                neighborhoodIndex = 0
            else:
                neighborhoodIndex += 1
            i += 1
        logger.info("vnd finished iterations=%d weight=%s feasible=%s", i, bestSolution.total_weight, bestSolution.feasible)
        return bestSolution
