from collections.abc import Iterator

import numpy as np
from jaxtyping import Bool, Int
from numpy import ndarray

from rckst.core.models import RCKSTNeighborhood, RCKSTSolution, RCKSTTaskConfig


class SwapNeighborhood(RCKSTNeighborhood):
    """
        All trees that are obtainable by selecting a arbitrary of the graph and swaping 
        it with a edge in the tree which results in again a tree is a neighbour of the 
        current solution
        
        Important Observation only edges which have either one endpoint or both endpoints 
        in the current Solution are viable selection for the swapping since otherwise 
        the resulting Graph can't be a tree due to the lack of being connected. Also note
        that two nodes in the graph can still be a possible swap partner since the underlying 
        graph is no tree and there can be multiple ways to get to a node. And lastly this is
        just the set of possible swap partners in reality many of those might still be invalid
        since it requires the other edge to stay connected so this just reduces the set of
        edges needed to consider
        
        1. select a edge of the underlying Graph
        2. select a edge of the tree
        3. remove the tree edge and add the new one
        4. check if still a Tree
        
        
        The batchsize limits the number of valid trees returned in each batch.
    """

    def generate_batches(self, config: RCKSTTaskConfig, solution: RCKSTSolution, batchSize: int = 1024) -> Iterator[tuple[Int[ndarray, "B 2 (k-1)"], Int[ndarray, "B"]]]:
        if batchSize <= 0:
            raise ValueError("batchSize must be positive")
        edges: Int[ndarray, "2 (k-1)"] = solution.edges
        if edges.shape[1] == 0:
            return
        
        # find the possible swap partners (edges with at least one endpoint in the current solution)
        selectedNodes: Int[ndarray, "2*(k-1)"] = edges.reshape(-1)
        inSrc: Bool[ndarray, "E"] = (config.instance.edge_index[0, :, None] == selectedNodes[None, :]).any(axis=1)
        inDest: Bool[ndarray, "E"] = (config.instance.edge_index[1, :, None] == selectedNodes[None, :]).any(axis=1)
        inSolution: Bool[ndarray, "E"] = np.zeros(config.instance.E, dtype=bool)
        inSolution[config.instance.edge_lookup[edges[0], edges[1]]] = True
        
        additions: Int[ndarray, "2 D"] = config.instance.edge_index[:, (inSrc | inDest) & ~inSolution]
        # removing a tree edge splits the tree into two components. Build the adjacency
        # list once so each cut only needs to be traversed once for all possible additions.
        neighbors = [[] for _ in range(config.instance.n + 1)]
        for index, (u, v) in enumerate(edges.T):
            neighbors[u].append((v, index))
            neighbors[v].append((u, index))
        inTree: Bool[ndarray, "n+1"] = np.zeros(config.instance.n + 1, dtype=bool)
        inTree[selectedNodes] = True
        a, b = additions
        aInTree: Bool[ndarray, "D"] = inTree[a]
        bInTree: Bool[ndarray, "D"] = inTree[b]

        for removed in range(edges.shape[1]):
            component: Bool[ndarray, "n+1"] = np.zeros(config.instance.n + 1, dtype=bool)
            root = edges[0, removed]
            component[root] = True
            stack = [root]
            while stack:
                node = stack.pop()
                for neighbor, edgeIndex in neighbors[node]:
                    if edgeIndex != removed and not component[neighbor]:
                        component[neighbor] = True
                        stack.append(neighbor)

            # An edge between tree nodes must cross the cut. An edge to a new node
            # is valid only if the other component is a single removed leaf.
            aInComponent: Bool[ndarray, "D"] = component[a]
            bInComponent: Bool[ndarray, "D"] = component[b]
            componentSize = int(component.sum())
            crossesCut: Bool[ndarray, "D"] = aInTree & bInTree & (aInComponent ^ bInComponent)
            attachesComponent: Bool[ndarray, "D"] = (aInComponent & ~bInTree) | (bInComponent & ~aInTree)
            attachesOther: Bool[ndarray, "D"] = (aInTree & ~aInComponent & ~bInTree) | (bInTree & ~bInComponent & ~aInTree)
            valid: Bool[ndarray, "D"] = crossesCut | (attachesComponent & (config.instance.k - componentSize == 1)) | (attachesOther & (componentSize == 1))
            additionIndices: Int[ndarray, "V"] = np.where(valid)[0]

            # Only materialize valid neighbors and keep the requested batch size.
            for start in range(0, additionIndices.size, batchSize):
                selected: Int[ndarray, "B"] = additionIndices[start : start + batchSize]
                candidates: Int[ndarray, "B 2 (k-1)"] = np.repeat(edges[None, :, :], selected.size, axis=0)
                candidates[:, :, removed] = additions[:, selected].T
                yield candidates, np.full(selected.size, removed)

    def sample_random(self, config: RCKSTTaskConfig, solution: RCKSTSolution) -> Int[ndarray, "2 (k-1)"] | None:
        inst = config.instance
        edges: Int[ndarray, "2 (k-1)"] = solution.edges
        if edges.shape[1] == 0:
            return None

        # select edges with at least one endpoint in the current tree
        selectedNodes: Int[ndarray, "2*(k-1)"] = edges.reshape(-1)
        inSrc: Bool[ndarray, "E"] = (inst.edge_index[0, :, None] == selectedNodes[None, :]).any(axis=1)
        inDest: Bool[ndarray, "E"] = (inst.edge_index[1, :, None] == selectedNodes[None, :]).any(axis=1)
        inSolution: Bool[ndarray, "E"] = np.zeros(inst.E, dtype=bool)
        inSolution[inst.edge_lookup[edges[0], edges[1]]] = True
        additions: Int[ndarray, "2 D"] = inst.edge_index[:, (inSrc | inDest) & ~inSolution]
        numAdditions = additions.shape[1]

        # a random order of all pairs makes the first valid swap uniformly random
        for pair in config.rng.permutation(edges.shape[1] * numAdditions):
            removed, addition = divmod(int(pair), numAdditions)
            candidate: Int[ndarray, "2 (k-1)"] = edges.copy()
            candidate[:, removed] = additions[:, addition]
            nodes = set(candidate.flatten())
            if len(nodes) == inst.k:
                # a connected graph with k nodes and k-1 edges is a tree
                reached = {candidate[0, 0]}
                previous = set()
                while reached != previous:
                    previous = reached.copy()
                    for u, v in candidate.T:
                        if u in previous or v in previous:
                            reached.update((u, v))
                if len(reached) == inst.k:
                    return candidate
        return None
