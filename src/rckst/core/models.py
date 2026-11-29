from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

type ConfigValue = str | int | float | bool | RCKSTSolution
type TaskParams = dict[str, ConfigValue]


class RCKSTError(Exception):
    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message: str = message


@dataclass(slots=True, frozen=True)
class RCKSTInstance:
    name: str  # instance name without extension
    n: int  # number of nodes |V|
    E: int  # number of edges |E|
    k: int  # number of nodes to span
    m: int  # number of resource dimensions
    node_resources: np.ndarray  # resource yield per node
    edge_index: np.ndarray  # endpoint pairs (u, v) per edge
    edge_weights: np.ndarray  # weight/cost per edge
    edge_costs: np.ndarray  # resource costs per edge
    edge_lookup: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        edge_lookup = np.full((self.n + 1, self.n + 1), -1, dtype=np.int64)
        u, v = self.edge_index
        edge_ids = np.arange(self.edge_index.shape[1], dtype=np.int64)
        edge_lookup[u, v] = edge_ids
        edge_lookup[v, u] = edge_ids
        object.__setattr__(self, "edge_lookup", edge_lookup)


@dataclass(slots=True)
class RCKSTTaskOptions:
    seed: int = 0
    params: TaskParams = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert type(self.seed) is int


@dataclass(slots=True)
class RCKSTSolution:
    instance_name: str
    edges: np.ndarray
    total_weight: int | float
    feasible: bool
    


class RCKSTNeighborhood(ABC):
    @abstractmethod
    def generate_batches(self, config: RCKSTTaskConfig, solution: RCKSTSolution, batchSize: int = 1024) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Yield batches of at most batchSize candidates as (candidates, removed). candidates holds the
        candidate edge tensors and removed[i] is the column of the solution whose edge was replaced
        in candidates[i]; all other columns are unchanged. This is needed for delta evaluation.
        """
        
        ...

    @abstractmethod
    def sample_random(self, config: RCKSTTaskConfig, solution: RCKSTSolution) -> np.ndarray | None: ...


@dataclass(slots=True)
class RCKSTTaskConfig:
    instance: RCKSTInstance
    options: RCKSTTaskOptions = field(default_factory=RCKSTTaskOptions)
    neighborhood: list[RCKSTNeighborhood] | RCKSTNeighborhood | None = None
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.options.seed % (2**64))


class RCKSTTask(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def solve(self, config: RCKSTTaskConfig) -> RCKSTSolution: ...
