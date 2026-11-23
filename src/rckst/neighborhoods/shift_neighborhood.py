from collections.abc import Iterator

import numpy as np
from jaxtyping import Bool, Int
from numpy import ndarray

from rckst.core.models import RCKSTNeighborhood, RCKSTSolution, RCKSTTaskConfig


class ShiftNeighborhood(RCKSTNeighborhood):
    """
        This Neighborhood considers all trees that can be obtained by replacing a leaf with
        a new node that is connected to the same node as the removed leaf. It is a special
        case of the extension neighborhood because the new leaf must be attached at the
        same position instead of anywhere in the remaining tree.
    """

    def generate_batches(self, config: RCKSTTaskConfig, solution: RCKSTSolution, batchSize: int = 1024) -> Iterator[tuple[Int[ndarray, "B 2 (k-1)"], Int[ndarray, "B"]]]:
        if batchSize <= 0:
            raise ValueError("batchSize must be positive")
        inst = config.instance
        edges: Int[ndarray, "2 (k-1)"] = solution.edges
        if edges.shape[1] == 0:
            return

        # find the leafs of the solution and their corresponding edges as in extension
        edgeFlat: Int[ndarray, "2*(k-1)"] = edges.flatten()
        edgeFlatSortedIndices: Int[ndarray, "2*(k-1)"] = np.argsort(edgeFlat)
        edgeFlatSorted: Int[ndarray, "2*(k-1)"] = edgeFlat[edgeFlatSortedIndices]
        # a node is a leaf if it occurs only once in the sorted endpoints
        notLeafMask: Bool[ndarray, "2*(k-1)-1"] = edgeFlatSorted[:-1] == edgeFlatSorted[1:]
        leafMask: Bool[ndarray, "2*(k-1)"] = np.ones_like(edgeFlatSorted, dtype=bool)
        leafMask[:-1] &= ~notLeafMask
        leafMask[1:] &= ~notLeafMask
        leafs: Int[ndarray, "L"] = edgeFlatSorted[leafMask]
        originalLeafIndices: Int[ndarray, "L"] = edgeFlatSortedIndices[leafMask]
        # flatten stores the first row followed by the second row
        leafEdges: Int[ndarray, "L"] = originalLeafIndices % edges.shape[1]
        attachments: Int[ndarray, "L"] = np.where(edges[0, leafEdges] == leafs, edges[1, leafEdges], edges[0, leafEdges])
        inTree: Bool[ndarray, "n+1"] = np.zeros(inst.n + 1, dtype=bool)
        inTree[edgeFlat] = True

        # find edges with exactly one endpoint in the tree. The other endpoint is the new
        # node that can be attached. For each of these edges find its endpoint inside the tree.
        # A shift is possible if this endpoint is also the attachment of a leaf edge.
        a, b = inst.edge_index
        external: Bool[ndarray, "E"] = inTree[a] ^ inTree[b]
        additions: Int[ndarray, "2 D"] = inst.edge_index[:, external]
        additionAttachments: Int[ndarray, "D"] = np.where(inTree[additions[0]], additions[0], additions[1])
        # compare each leaf attachment with each addition attachment. Each match is one
        # possible pair of a removed leaf edge and an added edge.
        leafIndices, additionIndices = np.where(attachments[:, None] == additionAttachments[None, :])

        # each matching pair gives one neighbor. Copy the current solution for each pair and
        # replace its leaf edge with the selected addition. Each batch has at most batchSize trees.
        for start in range(0, leafIndices.size, batchSize):
            selectedLeafs: Int[ndarray, "B"] = leafIndices[start : start + batchSize]
            selectedAdditions: Int[ndarray, "B"] = additionIndices[start : start + batchSize]
            candidates: Int[ndarray, "B 2 (k-1)"] = np.repeat(edges[None, :, :], selectedLeafs.size, axis=0)
            candidates[np.arange(selectedLeafs.size), :, leafEdges[selectedLeafs]] = additions[:, selectedAdditions].T
            yield candidates, leafEdges[selectedLeafs]

    def sample_random(self, config: RCKSTTaskConfig, solution: RCKSTSolution) -> Int[ndarray, "2 (k-1)"] | None:
        inst = config.instance
        edges: Int[ndarray, "2 (k-1)"] = solution.edges
        if edges.shape[1] == 0:
            return None

        # find the leafs of the solution and their corresponding edges as in extension
        edgeFlat: Int[ndarray, "2*(k-1)"] = edges.flatten()
        edgeFlatSortedIndices: Int[ndarray, "2*(k-1)"] = np.argsort(edgeFlat)
        edgeFlatSorted: Int[ndarray, "2*(k-1)"] = edgeFlat[edgeFlatSortedIndices]
        # a node is a leaf if it occurs only once in the sorted endpoints
        notLeafMask: Bool[ndarray, "2*(k-1)-1"] = edgeFlatSorted[:-1] == edgeFlatSorted[1:]
        leafMask: Bool[ndarray, "2*(k-1)"] = np.ones_like(edgeFlatSorted, dtype=bool)
        leafMask[:-1] &= ~notLeafMask
        leafMask[1:] &= ~notLeafMask
        leafs: Int[ndarray, "L"] = edgeFlatSorted[leafMask]
        originalLeafIndices: Int[ndarray, "L"] = edgeFlatSortedIndices[leafMask]
        # flatten stores the first row followed by the second row
        leafEdges: Int[ndarray, "L"] = originalLeafIndices % edges.shape[1]
        attachments: Int[ndarray, "L"] = np.where(edges[0, leafEdges] == leafs, edges[1, leafEdges], edges[0, leafEdges])
        inTree: Bool[ndarray, "n+1"] = np.zeros(inst.n + 1, dtype=bool)
        inTree[edgeFlat] = True

        # only edges connecting the tree to a new node can be added
        a, b = inst.edge_index
        external: Bool[ndarray, "E"] = inTree[a] ^ inTree[b]
        additions: Int[ndarray, "2 D"] = inst.edge_index[:, external]
        numAdditions = additions.shape[1]

        # try all combinations of a leaf edge and an addition in random order. A pair is
        # valid if the addition touches the attachment of the leaf. Since the pairs are
        # randomly ordered, every valid shift has the same chance of being selected.
        for pair in config.rng.permutation(leafEdges.size * numAdditions):
            leafIndex, additionIndex = divmod(int(pair), numAdditions)
            addition = additions[:, additionIndex]
            if attachments[leafIndex] in addition:
                candidate: Int[ndarray, "2 (k-1)"] = edges.copy()
                candidate[:, leafEdges[leafIndex]] = addition
                return candidate
        return None
