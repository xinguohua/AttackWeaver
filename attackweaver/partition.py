"""Paper-aligned process--resource collaboration partitioning."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    AbstractSet,
    Dict,
    FrozenSet,
    Iterable,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)
import random

from .config import PartitionConfig
from .graph import CanonicalGraph, EntityType, canonical_relation


DEFAULT_LINEAGE_RELATIONS: FrozenSet[str] = frozenset(
    {"CLONE", "FORK", "SPAWN", "START"}
)


Lineage = Mapping[str, AbstractSet[str]]
AccessMap = Mapping[str, AbstractSet[str]]


def _normalized_lineage(lineage: Lineage) -> Dict[str, FrozenSet[str]]:
    result: MutableMapping[str, Set[str]] = defaultdict(set)
    for parent, children in lineage.items():
        parent_id = str(parent)
        result.setdefault(parent_id, set())
        for child in children:
            child_id = str(child)
            if child_id == parent_id:
                raise ValueError("process lineage cannot contain a self-loop")
            result[parent_id].add(child_id)
            result.setdefault(child_id, set())

    # Lineage is a process tree/forest contract, so cycles are data errors.
    # Kahn's iterative check also handles long process chains without recursion.
    in_degree = {process: 0 for process in result}
    for children in result.values():
        for child in children:
            in_degree[child] += 1
    queue = deque(sorted(process for process, degree in in_degree.items() if degree == 0))
    visited = 0
    while queue:
        process = queue.popleft()
        visited += 1
        for child in sorted(result[process]):
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)
    if visited != len(result):
        raise ValueError("process lineage must be acyclic")
    return {process: frozenset(children) for process, children in result.items()}


def _parents(lineage: Mapping[str, AbstractSet[str]]) -> Dict[str, FrozenSet[str]]:
    parent_map: MutableMapping[str, Set[str]] = defaultdict(set)
    for parent, children in lineage.items():
        parent_map.setdefault(parent, set())
        for child in children:
            parent_map[child].add(parent)
    return {process: frozenset(values) for process, values in parent_map.items()}


def _reachable(start: str, adjacency: Mapping[str, AbstractSet[str]]) -> FrozenSet[str]:
    reached: Set[str] = set()
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for neighbor in adjacency.get(current, frozenset()):
            if neighbor not in reached:
                reached.add(neighbor)
                queue.append(neighbor)
    reached.discard(start)
    return frozenset(reached)


def _minimum_distance(sources, targets, children, parents):
    """Shortest undirected lineage path between two disjoint accessor sets."""
    queue = deque((source, 0) for source in sources)
    seen = set(sources)
    while queue:
        current, distance = queue.popleft()
        for neighbor in children[current] | parents[current]:
            if neighbor in targets:
                return distance + 1
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, distance + 1))
    raise ValueError("shared resource has no positive lineage distance")


def process_process_weight(
    parent: str,
    child: str,
    lineage: Lineage,
    accesses: AccessMap,
    base_weight: float = 1.0,
) -> float:
    """Compute the manuscript's :math:`W_{pp}(p_i,p_j)` exactly.

    ``lineage`` maps parent process IDs to child process IDs. ``accesses`` maps
    each process ID to the resources it accesses.  Only the parent/ancestor and
    child/descendant sides of this lineage edge participate; arbitrary paths
    through resource nodes never establish lineage.
    """

    if base_weight <= 0:
        raise ValueError("base_weight must be positive")
    normalized = _normalized_lineage(lineage)
    parent_id, child_id = str(parent), str(child)
    if child_id not in normalized.get(parent_id, frozenset()):
        raise ValueError("W_pp is defined for a direct parent-child lineage edge")

    process_accesses = {
        str(process): frozenset(str(resource) for resource in resources)
        for process, resources in accesses.items()
    }
    return _lineage_weight(
        parent_id, child_id, normalized, _parents(normalized), process_accesses, base_weight
    )


def _lineage_weight(parent_id, child_id, normalized, parent_map, process_accesses, base_weight):
    left_processes = {parent_id, *_reachable(parent_id, parent_map)}
    right_processes = {child_id, *_reachable(child_id, normalized)}
    left_resources = set().union(
        *(process_accesses.get(process, frozenset()) for process in left_processes)
    )
    right_resources = set().union(
        *(process_accesses.get(process, frozenset()) for process in right_processes)
    )

    enhancement = 0.0
    for resource in sorted(left_resources & right_resources):
        left_accessors = sorted(
            process
            for process in left_processes
            if resource in process_accesses.get(process, frozenset())
        )
        right_accessors = sorted(
            process
            for process in right_processes
            if resource in process_accesses.get(process, frozenset())
        )
        enhancement += 1.0 / _minimum_distance(
            left_accessors, set(right_accessors), normalized, parent_map
        )
    return base_weight * (1.0 + enhancement)


class _DisjointSet:
    def __init__(self, members: Iterable[str]) -> None:
        self.parent = {member: member for member in members}

    def find(self, member: str) -> str:
        root = member
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[member] != member:
            next_member = self.parent[member]
            self.parent[member] = root
            member = next_member
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        # Stable root selection makes classification independent of input order.
        first, second = sorted((left_root, right_root))
        self.parent[second] = first


def process_resource_classes(
    resource: str,
    lineage: Lineage,
    accesses: AccessMap,
) -> Tuple[FrozenSet[str], ...]:
    """Classify accessors by ancestry or another shared resource.

    Relatedness is closed transitively with a disjoint-set data structure, so
    overlapping pairwise relations cannot produce overlapping classes.
    """

    normalized = _normalized_lineage(lineage)
    parent_map = _parents(normalized)
    target = str(resource)
    process_accesses = {
        str(process): frozenset(str(item) for item in resources)
        for process, resources in accesses.items()
    }
    accessors = sorted(
        process for process, resources in process_accesses.items() if target in resources
    )
    return _accessor_groups(target, accessors, parent_map, process_accesses)


def _accessor_groups(target, accessors, parent_map, process_accesses):
    if len(accessors) < 2:
        return (frozenset(accessors),) if accessors else ()
    sets = _DisjointSet(accessors)
    # A shared ancestor or another resource joins an entire equivalence class.
    owners = {}
    for process in accessors:
        ancestors = {process, *_reachable(process, parent_map)}
        for ancestor in ancestors:
            sets.union(process, owners.setdefault(("ancestor", ancestor), process))
        for resource in process_accesses[process]:
            if resource != target:
                sets.union(process, owners.setdefault(("resource", resource), process))
    classes: MutableMapping[str, Set[str]] = defaultdict(set)
    for process in accessors:
        classes[sets.find(process)].add(process)
    return tuple(
        sorted(
            (frozenset(members) for members in classes.values()),
            key=lambda members: tuple(sorted(members)),
        )
    )


def process_resource_weight(
    process: str,
    resource: str,
    lineage: Lineage,
    accesses: AccessMap,
    base_weight: float = 1.0,
) -> float:
    """Compute the manuscript's :math:`W_{pr}(p,r)` exactly."""

    if base_weight <= 0:
        raise ValueError("base_weight must be positive")
    process_id, resource_id = str(process), str(resource)
    classes = process_resource_classes(resource_id, lineage, accesses)
    all_processes = set().union(*classes) if classes else set()
    if process_id not in all_processes:
        raise ValueError("process does not access the target resource")
    type_size = next(len(group) for group in classes if process_id in group)
    return _resource_weight(type_size, len(all_processes), base_weight)


def _resource_weight(type_size, count, base_weight):
    if count == 1:
        return base_weight
    return base_weight * (1.0 + (type_size - 1.0) / (count - 1.0))


# Formula aliases make the manuscript notation discoverable without duplicating
# implementations.
compute_w_pp = process_process_weight
compute_w_pr = process_resource_weight


@dataclass(frozen=True, order=True)
class WeightedProjectionEdge:
    source: str
    target: str
    weight: float


@dataclass(frozen=True)
class PartitionResult:
    communities: Tuple[FrozenSet[str], ...]
    gamma: float
    seed: int
    weighted_edges: Tuple[WeightedProjectionEdge, ...]

    @property
    def membership(self) -> Mapping[str, int]:
        return MappingProxyType(
            {
                node: community_id
                for community_id, community in enumerate(self.communities)
                for node in community
            }
        )

    def community_for(self, node_id: str) -> int:
        try:
            return self.membership[node_id]
        except KeyError as error:
            raise KeyError(f"unknown node {node_id!r}") from error


def partition_inputs(
    graph: CanonicalGraph,
    lineage_relations: Iterable[str] = DEFAULT_LINEAGE_RELATIONS,
) -> Tuple[Dict[str, FrozenSet[str]], Dict[str, FrozenSet[str]]]:
    """Extract process lineage and process-to-resource accesses from the graph."""

    lineage_set = frozenset(canonical_relation(item) for item in lineage_relations)
    node_map = graph.node_map
    lineage: MutableMapping[str, Set[str]] = defaultdict(set)
    accesses: MutableMapping[str, Set[str]] = defaultdict(set)
    for node in graph.nodes:
        if node.type is EntityType.PROCESS:
            lineage.setdefault(node.id, set())
            accesses.setdefault(node.id, set())
    for edge in graph.edges:
        head_type = node_map[edge.head].type
        tail_type = node_map[edge.tail].type
        if (
            head_type is EntityType.PROCESS
            and tail_type is EntityType.PROCESS
            and edge.relation in lineage_set
        ):
            lineage[edge.head].add(edge.tail)
        if head_type is EntityType.PROCESS and tail_type in {
            EntityType.FILE,
            EntityType.SOCKET,
        }:
            accesses[edge.head].add(edge.tail)
        elif tail_type is EntityType.PROCESS and head_type in {
            EntityType.FILE,
            EntityType.SOCKET,
        }:
            accesses[edge.tail].add(edge.head)
    normalized_lineage = _normalized_lineage(lineage)
    return normalized_lineage, {
        process: frozenset(resources) for process, resources in accesses.items()
    }


def weighted_projection(
    graph: CanonicalGraph,
    config: PartitionConfig,
    lineage_relations: Iterable[str] = DEFAULT_LINEAGE_RELATIONS,
) -> Tuple[WeightedProjectionEdge, ...]:
    """Create the undirected weighted graph consumed by Leiden.

    Each surviving edge contributes once. Events merged into one edge
    share its weight, while dependency-separated edges contribute separately.
    """

    relation_set = frozenset(canonical_relation(item) for item in lineage_relations)
    lineage, accesses = partition_inputs(graph, relation_set)
    node_map = graph.node_map
    accumulated: MutableMapping[Tuple[str, str], float] = defaultdict(float)
    process_process_cache: Dict[Tuple[str, str], float] = {}
    parent_map = _parents(lineage)
    accessors = defaultdict(list)
    for process, resources in accesses.items():
        for resource in resources:
            accessors[resource].append(process)
    process_resource_cache = {}
    for resource, processes in accessors.items():
        for members in _accessor_groups(resource, processes, parent_map, accesses):
            weight = _resource_weight(len(members), len(processes), config.base_weight)
            for process in members:
                process_resource_cache[process, resource] = weight
    for edge in graph.edges:
        if edge.head == edge.tail:
            continue
        source, target = sorted((edge.head, edge.tail))
        head_type, tail_type = node_map[edge.head].type, node_map[edge.tail].type
        if (
            head_type is EntityType.PROCESS
            and tail_type is EntityType.PROCESS
            and edge.relation in relation_set
        ):
            cache_key = (edge.head, edge.tail)
            weight = process_process_cache.get(cache_key)
            if weight is None:
                weight = _lineage_weight(
                    edge.head,
                    edge.tail,
                    lineage,
                    parent_map,
                    accesses,
                    config.base_weight,
                )
                process_process_cache[cache_key] = weight
        elif head_type is EntityType.PROCESS and tail_type in {
            EntityType.FILE,
            EntityType.SOCKET,
        }:
            weight = process_resource_cache[edge.head, edge.tail]
        elif tail_type is EntityType.PROCESS and head_type in {
            EntityType.FILE,
            EntityType.SOCKET,
        }:
            weight = process_resource_cache[edge.tail, edge.head]
        else:
            weight = config.base_weight
        accumulated[(source, target)] += weight
    return tuple(
        WeightedProjectionEdge(source, target, weight)
        for (source, target), weight in sorted(accumulated.items())
    )


def _leiden_membership(
    node_ids: Sequence[str],
    edges: Sequence[WeightedProjectionEdge],
    gamma: float,
    seed: int,
) -> Tuple[int, ...]:
    """Run igraph's full-graph Leiden implementation with a local RNG."""

    try:
        import igraph as ig
    except ImportError as error:  # pragma: no cover - exercised in minimal envs
        raise RuntimeError(
            "python-igraph is required for paper-aligned Leiden partitioning"
        ) from error

    if not node_ids:
        return tuple()
    if not edges:
        return tuple(range(len(node_ids)))
    indices = {node_id: index for index, node_id in enumerate(node_ids)}
    igraph_graph = ig.Graph(
        n=len(node_ids),
        edges=[(indices[edge.source], indices[edge.target]) for edge in edges],
        directed=False,
    )
    weights = [edge.weight for edge in edges]
    ig.set_random_number_generator(random.Random(seed))
    try:
        clustering = igraph_graph.community_leiden(
            objective_function="modularity",
            weights=weights,
            resolution=gamma,
            n_iterations=-1,
        )
    finally:
        # Restore igraph's internal RNG rather than leaking task-local state.
        ig.set_random_number_generator(None)
    return tuple(int(value) for value in clustering.membership)


def partition_graph(
    graph: CanonicalGraph,
    config: PartitionConfig,
    lineage_relations: Iterable[str] = DEFAULT_LINEAGE_RELATIONS,
) -> PartitionResult:
    """Partition the complete canonical graph without dropping small communities."""

    node_ids = tuple(sorted(node.id for node in graph.nodes))
    projection = weighted_projection(graph, config, lineage_relations)
    membership = _leiden_membership(
        node_ids, projection, gamma=config.gamma, seed=config.seed
    )
    if len(membership) != len(node_ids):
        raise RuntimeError("Leiden returned incomplete membership")
    grouped: MutableMapping[int, Set[str]] = defaultdict(set)
    for node_id, community_id in zip(node_ids, membership):
        grouped[community_id].add(node_id)
    communities = tuple(
        sorted(
            (frozenset(members) for members in grouped.values()),
            key=lambda members: tuple(sorted(members)),
        )
    )
    covered = set().union(*communities) if communities else set()
    if covered != set(node_ids) or sum(map(len, communities)) != len(node_ids):
        raise RuntimeError("partition must cover every node exactly once")
    return PartitionResult(
        communities=communities,
        gamma=config.gamma,
        seed=config.seed,
        weighted_edges=projection,
    )


# Explicit name for callers that want to state the backend in orchestration.
leiden_partition = partition_graph


__all__ = [
    "DEFAULT_LINEAGE_RELATIONS",
    "PartitionResult",
    "WeightedProjectionEdge",
    "compute_w_pp",
    "compute_w_pr",
    "leiden_partition",
    "partition_graph",
    "partition_inputs",
    "process_process_weight",
    "process_resource_classes",
    "process_resource_weight",
    "weighted_projection",
]
