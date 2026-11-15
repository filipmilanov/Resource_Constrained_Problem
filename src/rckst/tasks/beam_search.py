import logging
from typing import Callable
from rckst.core.models import RCKSTSolution, RCKSTTask, RCKSTTaskConfig, RCKSTError

import numpy as np


class BeamSearchTask(RCKSTTask):
    @property
    def name(self) -> str:
        return "beam_search"

    def solve(self, config: RCKSTTaskConfig) -> RCKSTSolution:
        """
        performs beam search implements the pseudo code from the slides "02_construction_heuristics" slide 29

        Starts with a empty  solution then expands the solution by one edge in each step until a complete solution is found.
        In each step all possible extensions are considered but only beta many are kept for the next iteration
        for the selection of the best a simple Heuristic is used.
        
        The solutions are ranked by considering the weight as well on how near they are to be feasible. 
        The final rank is a blending of the value for the weight and the feasibility(both max normed).
        The feasibility value are all negative values of the resource vector squared. And the resource 
        vector is the resource bilance of the current partial solution   
        
        params[beta] number of partial solutions kept in each step default 50
        params[normalizeBeforeBlend] default is True the values for the rank calculation are normalized before blending 
        params[alpha] importance of the resource constraint. if 0 ignore the hard constraint default 0.9
        
        note for the code: by convention zeros in the solutions tensor means that it is partial
        """
        inst = config.instance
        logger = logging.getLogger(__name__)
        logger.info("beam_search started instance=%s", inst.name)

        beta = config.options.params["beta"]
        normalizeBeforeRank = config.options.params.get("normalizeBeforeBlend", True)
        alpha = config.options.params.get("alpha", 0.9)

        assert type(beta) == int
        assert type(alpha) == int or type(alpha) == float
        assert type(normalizeBeforeRank) == bool

        solutions: np.ndarray = np.zeros([1, 2, inst.k - 1], dtype=np.int64)
        currentCosts: np.ndarray = np.zeros([1, inst.m], dtype=inst.node_resources.dtype)
        currentTotalWeight: np.ndarray = np.zeros([1], dtype=inst.edge_weights.dtype)

        for i in range(0, inst.k - 1):
            # create all one-step extensions
            if i == 0:
                # every edge is selectable 
                selectableEdgesMask: np.ndarray = np.ones([solutions.shape[0], inst.E], dtype=np.bool_)
            else:
                # only edges are selectable that are connected to one node in the current solution
                selectedNodes: np.ndarray = solutions[:, :, 0:i].reshape(solutions.shape[0], -1)
                inSrc: np.ndarray = (inst.edge_index[0][None, :, None] == selectedNodes[:, None, :]).any(axis=2)
                inDest: np.ndarray = (inst.edge_index[1][None, :, None] == selectedNodes[:, None, :]).any(axis=2)
                addsNewNode: np.ndarray = inSrc != inDest
                selectableEdgesMask = (inSrc | inDest) & addsNewNode

            parentIds: np.ndarray
            addableEdgesIndices: np.ndarray
            parentIds, addableEdgesIndices = np.nonzero(selectableEdgesMask)
            extensions: np.ndarray = solutions[parentIds]
            extensions[:, :, i] = inst.edge_index[:, addableEdgesIndices].T

            if extensions.shape[0] == 0:
                raise RCKSTError("not extensions found")

            addableEdges: np.ndarray = inst.edge_index[:, addableEdgesIndices]
            if i == 0:
                # add the resources of both nodes of the first edge
                newNodesResources: np.ndarray = inst.node_resources[addableEdges.T - 1].sum(axis=1)
            else:
                # get the indices of the new nodes and get thier resources  
                newNodes: np.ndarray = np.where(inSrc[parentIds, addableEdgesIndices], addableEdges[1], addableEdges[0])
                newNodesResources: np.ndarray = inst.node_resources[newNodes - 1]

            # deta evaluation 
            newEdgeCosts: np.ndarray = inst.edge_costs[addableEdgesIndices]
            resourceBalances: np.ndarray = currentCosts[parentIds] + (newNodesResources - newEdgeCosts)
            edgeWeights: np.ndarray = inst.edge_weights[addableEdgesIndices]
            totalWeight: np.ndarray = currentTotalWeight[parentIds] + edgeWeights
            resourceScore: np.ndarray = np.where(resourceBalances < 0, np.power(resourceBalances, 2), 0).sum(1)
            
            norm:Callable[[np.ndarray, bool], np.ndarray]= lambda data, doNorm: data if not doNorm else data / (data.max() + 1e-9)
            rank: np.ndarray = (norm(resourceScore, normalizeBeforeRank) * alpha) + (norm(totalWeight, normalizeBeforeRank) * (1 - alpha))

            if i < inst.k - 2:
                bestSols: np.ndarray = np.argsort(rank)[:min(beta, extensions.shape[0])]
                solutions = extensions[bestSols]
                currentCosts = resourceBalances[bestSols]
                currentTotalWeight = totalWeight[bestSols]
            else:
                weightIndex: np.ndarray = np.argsort(totalWeight)
                feasible: np.ndarray = resourceScore[weightIndex] == 0
                bestFeasible: bool = bool(feasible.any().item())
                bestIndex: np.ndarray = weightIndex[np.nonzero(feasible)[0][0]] if bestFeasible else weightIndex[0]
                bestWeight: int | float = totalWeight[bestIndex].item()
                logger.info("beam_search finished weight=%s feasible=%s", bestWeight, bestFeasible)
                return RCKSTSolution(inst.name, extensions[bestIndex, : ,:], bestWeight, bestFeasible)

        raise RCKSTError("No solution found ")
      

