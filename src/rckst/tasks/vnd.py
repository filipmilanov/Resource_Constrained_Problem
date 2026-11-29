import logging

import numpy as np
from jaxtyping import Bool, Int
from numpy import ndarray

from rckst.core.models import RCKSTError, RCKSTInstance, RCKSTNeighborhood, RCKSTSolution, RCKSTTask, RCKSTTaskConfig
from rckst.tasks.deterministic_construction import DeterministicConstructionTask


STATS = {"evaluated": 0, "iterations": 0}

def evaluate_batch(inst: RCKSTInstance, candidateEdges: Int[ndarray, "B 2 (k-1)"]) -> tuple[Int[ndarray, "B"], Bool[ndarray, "B"]]:
    """
    Evaluates a batch of candidate solutions in a fully vectorized NumPy call.
    Returns (totalWeights, isFeasible).
    """
    B = candidateEdges.shape[0]
    STATS["evaluated"] += B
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


def delta_state(inst: RCKSTInstance, edges: Int[ndarray, "2 (k-1)"]) -> tuple[int, Int[ndarray, "m"], Int[ndarray, "n+1"]]:
    """
    Data of the current solution needed by evaluate_batch_delta. It is computed once per
    neighborhood scan in O(k*m) and reused for every candidate.
    Returns (totalWeight, resourceBalance, degree) where degree is 0 for nodes outside the tree.
    """
    edgeIds: Int[ndarray, "k-1"] = inst.edge_lookup[edges[0], edges[1]]
    degree: Int[ndarray, "n+1"] = np.bincount(edges.ravel(), minlength=inst.n + 1)
    treeNodes: Int[ndarray, "k"] = np.flatnonzero(degree)
    balance: Int[ndarray, "m"] = inst.node_resources[treeNodes - 1].sum(axis=0) - inst.edge_costs[edgeIds].sum(axis=0)
    return int(inst.edge_weights[edgeIds].sum()), balance, degree


def evaluate_batch_delta(
    inst: RCKSTInstance, edges: Int[ndarray, "2 (k-1)"], state: tuple[int, Int[ndarray, "m"], Int[ndarray, "n+1"]],
    candidateEdges: Int[ndarray, "B 2 (k-1)"], removed: Int[ndarray, "B"],
) -> tuple[Int[ndarray, "B"], Bool[ndarray, "B"]]:
    """
    Delta evaluation: every candidate equals the current solution except that the edge in column
    removed[i] was replaced by another edge. Instead of summing all k-1 edges only the difference
    is computed, which costs O(m) per candidate instead of O(k*m + k log k).

    weight'  = weight - w(old edge) + w(new edge)
    balance' = balance + c(old edge) - c(new edge) - yield(nodes that leave) + yield(nodes that join)
    A node leaves if it is a leaf (degree 1) of the old edge and not an endpoint of the new edge.
    A node joins if it is an endpoint of the new edge and not yet in the tree.
    Returns (totalWeights, isFeasible).
    """
    weight, balance, degree = state
    STATS["evaluated"] += candidateEdges.shape[0]
    rows = np.arange(candidateEdges.shape[0])
    old: Int[ndarray, "2 B"] = edges[:, removed]
    new: Int[ndarray, "2 B"] = candidateEdges[rows, :, removed].T
    oldIds: Int[ndarray, "B"] = inst.edge_lookup[old[0], old[1]]
    newIds: Int[ndarray, "B"] = inst.edge_lookup[new[0], new[1]]

    totalWeights: Int[ndarray, "B"] = weight - inst.edge_weights[oldIds] + inst.edge_weights[newIds]
    newBalance: Int[ndarray, "B m"] = balance + inst.edge_costs[oldIds] - inst.edge_costs[newIds]
    for side in range(2):
        leaves: Bool[ndarray, "B"] = (degree[old[side]] == 1) & (old[side] != new[0]) & (old[side] != new[1])
        joins: Bool[ndarray, "B"] = degree[new[side]] == 0
        newBalance -= inst.node_resources[old[side] - 1] * leaves[:, None]
        newBalance += inst.node_resources[new[side] - 1] * joins[:, None]

    isFeasible: Bool[ndarray, "B"] = (newBalance >= 0).all(axis=-1)
    return totalWeights, isFeasible


class VNDTask(RCKSTTask):
    @property
    def name(self) -> str:
        return "vnd"
    
    def solveBestImprovement(self, neigh: RCKSTNeighborhood, config: RCKSTTaskConfig, current: RCKSTSolution) -> tuple[RCKSTSolution, int | float, bool]:
        batchSize = config.options.params.get("batchSize", 1024)
        assert isinstance(batchSize, int) and batchSize > 0
        bestSolution = current
        state = delta_state(config.instance, current.edges)

        for candidates, removed in neigh.generate_batches(config, current, batchSize):
            if candidates.shape[0] > 0:
                weights, feasible = evaluate_batch_delta(config.instance, current.edges, state, candidates, removed)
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
        state = delta_state(config.instance, current.edges)

        for candidates, removed in neigh.generate_batches(config, current, batchSize):
            if candidates.shape[0] > 0:
                weights, feasible = evaluate_batch_delta(config.instance, current.edges, state, candidates, removed)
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
        STATS["iterations"] += i
        logger.info("vnd finished iterations=%d weight=%s feasible=%s", i, bestSolution.total_weight, bestSolution.feasible)
        return bestSolution
