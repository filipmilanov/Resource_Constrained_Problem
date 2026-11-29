from collections.abc import Iterator

import numpy as np
from jaxtyping import Bool, Int
from numpy import ndarray

from rckst.core.models import RCKSTNeighborhood, RCKSTSolution, RCKSTTaskConfig


class ExtensionNeighborhood(RCKSTNeighborhood):
    """
        This Neighborhood consideres all trees of the current solution neighbours if they are obtainable
        by removing one leaf node and add a new leaf to the tree. The Neighborhood is a special case of
        the swap neighborhood where the swap candidates are allowed to have exactly one node inside the 
        solution and the other inside edge also need to be one that leads to a leaf
    """

    def generate_batches(self, config: RCKSTTaskConfig, solution: RCKSTSolution, batchSize: int = 1024) -> Iterator[tuple[Int[ndarray, "B 2 (k-1)"], Int[ndarray, "B"]]]:
        if batchSize <= 0:
            raise ValueError("batchSize must be positive")
        inst = config.instance
        solEdges: Int[ndarray, "2 (k-1)"] = solution.edges
        if solEdges.shape[1] == 0:
            return

        # find the leafs of the solution and their corresponding edges
        edgeFlat: Int[ndarray, "2*(k-1)"] = solEdges.flatten()
        edgeFlatSortedIndices: Int[ndarray, "2*(k-1)"] = np.argsort(edgeFlat)
        edgeFlatSorted: Int[ndarray, "2*(k-1)"] = edgeFlat[edgeFlatSortedIndices]
        # not leaf if a node is present in at least two edges. Therefore if we flatten and sort the vertices ids and 
        # compare to next we  get a mask where each node that is not a leaf has a one. if we have a,b,c we know if the
        # mask at position a == 1 => (b == a), we also know if b == 1 => (b == c). to check if the node is in only one edge
        # we want to check for a!=b, b!= c. contra positions of both means a!=b => a == 0 and  b!=c => b == 0 so we need
        # to check that the current position and the one before is zero this holds to the inner indices.
        # on the first is only depends if the current is 0, and at the end if the last is 0
        notLeafMask: Bool[ndarray, "2*(k-1)-1"] = edgeFlatSorted[:-1] == edgeFlatSorted[1:]
        leafMask: Bool[ndarray, "2*(k-1)"] = np.ones_like(edgeFlatSorted, dtype=np.bool_)
        leafMask[:-1] &= ~notLeafMask  
        leafMask[1:] &= ~notLeafMask  
        leafs: Int[ndarray, "L"] = edgeFlatSorted[leafMask]
        originalLeafIndices: Int[ndarray, "L"] = edgeFlatSortedIndices[leafMask]
        # flatten() stores the first row followed by the second row.
        edgeIndexInSolution: Int[ndarray, "L"] = originalLeafIndices % solEdges.shape[1]
        globalLeafEdgeIndices: Int[ndarray, "L"] = inst.edge_lookup[solEdges[0, edgeIndexInSolution], solEdges[1, edgeIndexInSolution]]
        # we got in leaf the node indices and in globalLeafEdgeIndices the edge indices of the leafs

        # Observation all possible extensions use edges that are asdjacent to a leaf node. Therefore we can calculate 
        # those once for the current solution and can then for each leaf remove only those that are no longer possible
        # to select because the leaf was removed
        
        # We only look at edges since those are the things we add. we choose a edge if either the start or the end of the edge
        # is in a leaf node and it connects a new node the Tree. first create a mask for each node if it is in the graph.
        # then if for all edges  
        inTree: Bool[ndarray, "n"] = np.zeros(inst.n, dtype=np.bool_)
        inTree[edgeFlat-1] = True
        inLeaf: Bool[ndarray, "n"] = np.zeros(inst.n, dtype=np.bool_)
        inLeaf[leafs - 1] = True
        inSrc: Bool[ndarray, "E"] = inTree[inst.edge_index[0] - 1]
        inDest: Bool[ndarray, "E"] = inTree[inst.edge_index[1] - 1]
        # a removed leaf can also be connected back to the remaining tree through a different edge
        connectsLeaf: Bool[ndarray, "E"] = inLeaf[inst.edge_index[0] - 1] | inLeaf[inst.edge_index[1] - 1]
        addableEdgesIndices: Int[ndarray, "D"] = np.where((inSrc ^ inDest) | (inSrc & inDest & connectsLeaf))[0]
        addableEdges: Int[ndarray, "2 D"] = inst.edge_index[:, addableEdgesIndices]
        numAddable = addableEdges.shape[1]
        if numAddable == 0:
            return

        # for each removed leaf directly select the additions that connect exactly one
        # endpoint to the remaining tree. The other endpoint becomes the new leaf.
        src: Int[ndarray, "D"] = addableEdges[0]
        dest: Int[ndarray, "D"] = addableEdges[1]
        for leafIndex, leaf in enumerate(leafs):
            inRemainingSrc: Bool[ndarray, "D"] = inTree[src - 1] & (src != leaf)
            inRemainingDest: Bool[ndarray, "D"] = inTree[dest - 1] & (dest != leaf)
            valid: Bool[ndarray, "D"] = (inRemainingSrc ^ inRemainingDest) & (addableEdgesIndices != globalLeafEdgeIndices[leafIndex])
            additionIndices: Int[ndarray, "V"] = np.where(valid)[0]

            # copy only valid neighbors and replace the removed leaf edge
            for start in range(0, additionIndices.size, batchSize):
                selected: Int[ndarray, "B"] = additionIndices[start : start + batchSize]
                candidates: Int[ndarray, "B 2 (k-1)"] = np.repeat(solEdges[None, :, :], selected.size, axis=0)
                candidates[:, :, edgeIndexInSolution[leafIndex]] = addableEdges[:, selected].T
                yield candidates, np.full(selected.size, edgeIndexInSolution[leafIndex])

    def sample_random(self, config: RCKSTTaskConfig, solution: RCKSTSolution) -> Int[ndarray, "2 (k-1)"] | None:
        inst = config.instance
        solEdges: Int[ndarray, "2 (k-1)"] = solution.edges
        if solEdges.shape[1] == 0:
            return None

        # find the leafs as in generate_batches: a leaf occurs only once in the sorted endpoints
        edgeFlat: Int[ndarray, "2*(k-1)"] = solEdges.flatten()
        edgeFlatSorted: Int[ndarray, "2*(k-1)"] = np.sort(edgeFlat)
        notLeafMask: Bool[ndarray, "2*(k-1)-1"] = edgeFlatSorted[:-1] == edgeFlatSorted[1:]
        leafMask: Bool[ndarray, "2*(k-1)"] = np.ones_like(edgeFlatSorted, dtype=bool)
        leafMask[:-1] &= ~notLeafMask
        leafMask[1:] &= ~notLeafMask
        leafs: Int[ndarray, "L"] = edgeFlatSorted[leafMask]
        inTree: Bool[ndarray, "n+1"] = np.zeros(inst.n + 1, dtype=bool)
        inTree[edgeFlat] = True

        # select edges with at least one endpoint in the current tree
        u, v = inst.edge_index
        inSolution: Bool[ndarray, "E"] = np.zeros(inst.E, dtype=bool)
        inSolution[inst.edge_lookup[solEdges[0], solEdges[1]]] = True
        additions: Int[ndarray, "2 D"] = inst.edge_index[:, (inTree[u] | inTree[v]) & ~inSolution]
        numAdditions = additions.shape[1]

        # try the pairs in random order so every valid extension is equally likely
        for pair in config.rng.permutation(leafs.size * numAdditions):
            leafIndex, additionIndex = divmod(int(pair), numAdditions)
            leaf = leafs[leafIndex]
            addition: Int[ndarray, "2"] = additions[:, additionIndex]
            inRemaining: Bool[ndarray, "2"] = inTree[addition] & (addition != leaf)
            if inRemaining[0] != inRemaining[1]:
                keep: Bool[ndarray, "k-1"] = (solEdges[0] != leaf) & (solEdges[1] != leaf)
                return np.concatenate((solEdges[:, keep], addition[:, None]), axis=1)
        return None
