"""Grounded, bounded attack-chain reasoning over observed provenance edges.

The reasoning layer deliberately knows nothing about a particular LLM SDK.  A
backend may rank observed candidates and assess report coverage, but it can
only refer to candidates by their stable edge IDs.  Every returned path is
therefore reconstructible from the input provenance evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from .config import ReasoningConfig


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be a finite number")


@dataclass(frozen=True)
class ObservedTriple:
    """One immutable, directed provenance event.

    ``edge_id`` identifies the concrete event, so parallel edges between the
    same entities remain distinct. During matching the endpoints may be
    representatives. Only rewritten events need to carry a separate pair
    of original IDs, which the reasoner restores before indexing adjacency.
    """

    edge_id: str
    source: str
    relation: str
    target: str
    timestamp: Optional[float] = None
    relation_importance_score: float = 0.0
    source_entity_importance_score: float = 0.0
    target_entity_importance_score: float = 0.0
    source_name: Optional[str] = None
    target_name: Optional[str] = None
    original_endpoints: Optional[Tuple[str, str]] = None

    def __post_init__(self) -> None:
        _require_text(self.edge_id, "edge_id")
        _require_text(self.source, "source")
        _require_text(self.relation, "relation")
        _require_text(self.target, "target")
        if self.original_endpoints is not None:
            if (
                not isinstance(self.original_endpoints, tuple)
                or len(self.original_endpoints) != 2
            ):
                raise ValueError("original_endpoints must be a pair of entity IDs")
            source, target = self.original_endpoints
            _require_text(source, "original source")
            _require_text(target, "original target")
        if self.source_name is not None:
            _require_text(self.source_name, "source_name")
        if self.target_name is not None:
            _require_text(self.target_name, "target_name")
        if self.timestamp is not None:
            _require_finite(self.timestamp, "timestamp")
        _require_finite(self.relation_importance_score, "relation_importance_score")
        _require_finite(
            self.source_entity_importance_score,
            "source_entity_importance_score",
        )
        _require_finite(
            self.target_entity_importance_score,
            "target_entity_importance_score",
        )

    @property
    def event_endpoints(self) -> Tuple[str, str]:
        return self.original_endpoints or (self.source, self.target)

    @property
    def score(self) -> float:
        """Compatibility alias used by deterministic ranking code."""

        return self.relation_importance_score


@dataclass(frozen=True)
class AnchorEntity:
    """An evidence-graph entity proposed as a reasoning start point."""

    entity_id: str
    score: float = 0.0

    def __post_init__(self) -> None:
        _require_text(self.entity_id, "entity_id")
        _require_finite(self.score, "score")


@dataclass(frozen=True)
class TraversalCandidate:
    """An observed triple viewed from the current search endpoint."""

    triple: ObservedTriple
    traverse_from: str
    traverse_to: str
    direction: str

    def __post_init__(self) -> None:
        _require_text(self.traverse_from, "traverse_from")
        _require_text(self.traverse_to, "traverse_to")
        if self.direction not in ("forward", "backward"):
            raise ValueError("direction must be 'forward' or 'backward'")
        if self.direction == "forward":
            endpoints = (self.triple.source, self.triple.target)
        else:
            endpoints = (self.triple.target, self.triple.source)
        if endpoints != (self.traverse_from, self.traverse_to):
            raise ValueError("traversal endpoints do not match the observed triple")

    @property
    def edge_id(self) -> str:
        return self.triple.edge_id


@dataclass(frozen=True)
class PathStep:
    """A traversal step that refers to exactly one observed edge ID."""

    edge_id: str
    traverse_from: str
    traverse_to: str

    def __post_init__(self) -> None:
        _require_text(self.edge_id, "edge_id")
        _require_text(self.traverse_from, "traverse_from")
        _require_text(self.traverse_to, "traverse_to")


@dataclass(frozen=True)
class ReasoningPath:
    """An immutable path through observed evidence."""

    anchor_id: str
    anchor_score: float = 0.0
    steps: Tuple[PathStep, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.anchor_id, "anchor_id")
        _require_finite(self.anchor_score, "anchor_score")
        object.__setattr__(self, "steps", tuple(self.steps))
        if self.anchor_id not in self.entity_ids:
            raise ValueError("anchor must occur on the path")
        previous = self.first_entity
        for step in self.steps:
            if not isinstance(step, PathStep):
                raise ValueError("steps must contain PathStep values")
            if step.traverse_from != previous:
                raise ValueError("path steps must form a continuous traversal")
            previous = step.traverse_to

    @property
    def first_entity(self) -> str:
        return self.steps[0].traverse_from if self.steps else self.anchor_id

    @property
    def last_entity(self) -> str:
        return self.steps[-1].traverse_to if self.steps else self.anchor_id

    @property
    def current_entity(self) -> str:
        """Legacy single-frontier view. Expansion always uses both endpoints."""
        return (
            self.first_entity
            if self.anchor_id == self.last_entity
            else self.last_entity
        )

    def endpoint(self, direction: str) -> str:
        return self.first_entity if direction == "backward" else self.last_entity

    @property
    def depth(self) -> int:
        return len(self.steps)

    @property
    def edge_ids(self) -> Tuple[str, ...]:
        return tuple(step.edge_id for step in self.steps)

    @property
    def entity_ids(self) -> Tuple[str, ...]:
        return (self.first_entity,) + tuple(step.traverse_to for step in self.steps)

    def extend(self, candidate: TraversalCandidate) -> "ReasoningPath":
        if candidate.edge_id in self.edge_ids:
            raise ValueError("path extension cannot reuse an observed event")
        if candidate.traverse_from != self.endpoint(candidate.direction):
            raise ValueError("candidate does not start at the path endpoint")
        event = candidate.triple
        step = PathStep(event.edge_id, event.source, event.target)
        steps = (
            (step,) + self.steps
            if candidate.direction == "backward"
            else self.steps + (step,)
        )
        return ReasoningPath(self.anchor_id, self.anchor_score, steps)


@dataclass(frozen=True)
class PathExtensionCandidate:
    """An observed event incident to a path before semantic filtering."""

    parent_path: ReasoningPath
    traversal: TraversalCandidate

    def __post_init__(self) -> None:
        if not isinstance(self.parent_path, ReasoningPath):
            raise ValueError("parent_path must be a ReasoningPath")
        if not isinstance(self.traversal, TraversalCandidate):
            raise ValueError("traversal must be a TraversalCandidate")
        if self.traversal.traverse_from not in (
            self.parent_path.first_entity,
            self.parent_path.last_entity,
        ):
            raise ValueError("candidate must touch a path endpoint")

    @property
    def edge_id(self) -> str:
        return self.traversal.edge_id

    def extend(self) -> ReasoningPath:
        return self.parent_path.extend(self.traversal)


@dataclass(frozen=True)
class CoverageDecision:
    """Structured backend judgement about report-step coverage."""

    covered: bool
    covered_steps: Tuple[str, ...] = ()
    missing_steps: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.covered, bool):
            raise ValueError("covered must be a boolean")
        covered_steps = tuple(self.covered_steps)
        missing_steps = tuple(self.missing_steps)
        if not all(isinstance(item, str) for item in covered_steps + missing_steps):
            raise ValueError("coverage steps must be strings")
        if len(set(covered_steps)) != len(covered_steps):
            raise ValueError("covered_steps must be unique")
        if len(set(missing_steps)) != len(missing_steps):
            raise ValueError("missing_steps must be unique")
        if set(covered_steps).intersection(missing_steps):
            raise ValueError("covered and missing steps must be disjoint")
        if self.covered and missing_steps:
            raise ValueError("a covered decision cannot contain missing steps")
        object.__setattr__(self, "covered_steps", covered_steps)
        object.__setattr__(self, "missing_steps", missing_steps)


class ReasoningBackend(Protocol):
    """The only capabilities a reasoning backend may exercise."""

    def select_candidates(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        candidates: Sequence[PathExtensionCandidate],
        limit: int,
    ) -> Sequence[str]:
        """Return at most ``limit`` unique observed edge IDs globally."""

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        """Return a structured report-coverage decision."""


@dataclass(frozen=True)
class ReasoningResult:
    paths: Tuple[ReasoningPath, ...]
    coverage: CoverageDecision
    termination: str
    rounds: int
    backend_rejections: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", tuple(self.paths))
        object.__setattr__(self, "backend_rejections", tuple(self.backend_rejections))
        if self.termination not in (
            "covered",
            "exhausted",
            "depth_limit",
            "context_error",
            "backend_error",
        ):
            raise ValueError("invalid termination reason")
        if self.rounds < 0:
            raise ValueError("rounds cannot be negative")


def admissible(path, candidate, observed):
    """Eq. (14): orient by dependency, compare times at the matching end."""
    if observed.get(candidate.edge_id) != candidate.triple:
        return False
    if candidate.traverse_from != path.endpoint(candidate.direction):
        return False
    if candidate.edge_id in path.edge_ids:
        return False
    time = candidate.triple.timestamp
    if time is None:
        return True  # unknown time conveys no ordering constraint
    backward = candidate.direction == "backward"
    ids = path.edge_ids if backward else reversed(path.edge_ids)
    for key in ids:
        bound = observed[key].timestamp
        if bound is not None:
            return time <= bound if backward else time >= bound
    return True


class ReasoningContextError(ValueError):
    """The available context cannot hold a selection or coverage request."""


def select_in_batches(backend, report, paths, candidates, config, batch_limit=None):
    """Keep all parent paths of one event together and pool only validated IDs."""
    from .prompts import build_selection_messages

    k = config.top_k
    groups = {}
    for c in candidates:
        groups.setdefault(c.edge_id, []).append(c)
    pool = list(groups)
    count = getattr(backend, "selection_tokens", None)

    def batch_paths(items):
        # A single selected representative can seed thousands of members.
        # Do not repeat unrelated empty paths in every first-round prompt.
        if len(paths) > k and not paths[0].steps:
            return tuple(dict.fromkeys(c.parent_path for c in items))
        return paths

    def fits(ids):
        if not getattr(backend, "uses_prompt", True):
            return True
        items = [c for key in ids for c in groups[key]]
        messages = build_selection_messages(report, batch_paths(items), items, k)
        # Without a tokenizer, use a conservative byte bound plus chat framing.
        size = (
            count(messages)
            if count
            else sum(len(msg["content"].encode("utf-8")) + 16 for msg in messages)
        )
        return size <= min(
            config.selection_input_tokens,
            getattr(backend, "selection_input_tokens", config.selection_input_tokens),
        )

    while pool:
        winners = []
        pos = 0
        while pos < len(pool):
            # Probe increasingly large prefixes without serializing the entire
            # remaining neighborhood for each small batch on a high-degree hub.
            stop = min(len(pool), pos + (batch_limit or len(pool)))
            end = pos
            hi = min(stop, pos + k)
            while fits(pool[pos:hi]):
                end = hi
                if end == stop:
                    break
                hi = min(stop, pos + 2 * (end - pos))
            while hi - end > 1:
                mid = (end + hi) // 2
                if fits(pool[pos:mid]):
                    end = mid
                else:
                    hi = mid
            if end == pos:
                raise ReasoningContextError(
                    "one event and its context exceed the input budget"
                )
            batch = [c for key in pool[pos:end] for c in groups[key]]
            selected = backend.select_candidates(
                report, batch_paths(batch), tuple(batch), k
            )
            if pos == 0 and end == len(pool):
                return selected  # caller validates the final global selection
            if isinstance(selected, (bytes, str)):
                raise ValueError("invalid batch selection")
            ids = tuple(selected)
            if (
                len(ids) > k
                or len(set(ids)) != len(ids)
                or not set(ids) <= set(pool[pos:end])
            ):
                raise ValueError("invalid batch selection")
            winners.extend(ids)
            pos = end
        if len(winners) == len(pool):
            # All disjoint batches selected every item. Return the union only
            # when it already satisfies the global K and no pooling progress
            # is possible.
            if len(winners) <= k:
                return tuple(winners)
            raise ReasoningContextError(
                "context budget cannot reduce candidates at this K"
            )
        pool = winners
    return ()


class GroundedReasoner:
    """Select up to K incident triples and extend all compatible paths."""

    candidate_limit: Optional[int] = None

    def __init__(
        self,
        triples: Iterable[ObservedTriple],
        backend: Optional[ReasoningBackend] = None,
        config: Optional[ReasoningConfig] = None,
    ) -> None:
        self.config = config or ReasoningConfig()
        if backend is None:
            # Local import avoids a module cycle while keeping the safe,
            # deterministic implementation as the no-network default.
            from .backends import DeterministicScoreBackend

            backend = DeterministicScoreBackend()
        self.backend = backend

        observed: Dict[str, ObservedTriple] = {}
        adjacency: Dict[str, List[str]] = {}
        self._members: Dict[str, set[str]] = {}
        for triple in triples:
            if not isinstance(triple, ObservedTriple):
                raise ValueError("triples must contain ObservedTriple values")
            if triple.edge_id in observed:
                raise ValueError(f"duplicate observed edge ID: {triple.edge_id}")
            if triple.original_endpoints is not None:
                source, target = triple.original_endpoints
                for representative, member in (
                    (triple.source, source),
                    (triple.target, target),
                ):
                    if representative != member:
                        self._members.setdefault(representative, set()).add(member)
                triple = replace(
                    triple, source=source, target=target, original_endpoints=None
                )
            observed[triple.edge_id] = triple
            adjacency.setdefault(triple.source, []).append(triple.edge_id)
            if triple.target != triple.source:
                adjacency.setdefault(triple.target, []).append(triple.edge_id)

        if not observed:
            raise ValueError("at least one observed triple is required")
        self._observed = observed
        self._adjacency = {
            entity_id: tuple(sorted(edge_ids, key=self._edge_sort_key))
            for entity_id, edge_ids in adjacency.items()
        }

    @property
    def observed(self) -> Mapping[str, ObservedTriple]:
        return MappingProxyType(self._observed)

    def _edge_sort_key(self, edge_id: str) -> Tuple[float, int, float, str]:
        triple = self._observed[edge_id]
        timestamp_missing = 1 if triple.timestamp is None else 0
        timestamp = 0.0 if triple.timestamp is None else triple.timestamp
        return (-float(triple.score), timestamp_missing, timestamp, triple.edge_id)

    def _validate_grounded_path(self, path: ReasoningPath) -> None:
        previous = path.first_entity
        last_time = None
        used_edges = set()
        for step in path.steps:
            if step.edge_id in used_edges:
                raise ValueError("a grounded path cannot reuse an observed event")
            used_edges.add(step.edge_id)
            triple = self._observed.get(step.edge_id)
            if triple is None:
                raise ValueError(f"path refers to unknown edge ID: {step.edge_id}")
            if step.traverse_from != previous:
                raise ValueError("path is not continuous")
            if (step.traverse_from, step.traverse_to) != (triple.source, triple.target):
                raise ValueError("path traversal does not match its observed edge")
            if triple.timestamp is not None:
                if last_time is not None and triple.timestamp < last_time:
                    raise ValueError("observed path timestamps decrease")
                last_time = triple.timestamp
            previous = step.traverse_to

    def _has_incident(self, entity_id: str) -> bool:
        return entity_id in self._adjacency or entity_id in self._members

    def _anchor_members(self, entity_id: str) -> Iterable[str]:
        if entity_id in self._adjacency:
            yield entity_id
        yield from sorted(self._members.get(entity_id, ()))

    def _incident_triples(self, endpoint: str) -> Iterable[ObservedTriple]:
        for edge_id in self._adjacency.get(endpoint, ()):
            yield self._observed[edge_id]

    def _incident_candidates(
        self, path: ReasoningPath
    ) -> Tuple[TraversalCandidate, ...]:
        """Collect T(n+1) at both endpoints before applying extension rules."""
        self._validate_grounded_path(path)
        candidates = []
        for endpoint in dict.fromkeys((path.first_entity, path.last_entity)):
            for event in self._incident_triples(endpoint):
                if event.source == endpoint:
                    candidates.append(
                        TraversalCandidate(event, endpoint, event.target, "forward")
                    )
                if event.target == endpoint and (
                    path.steps or event.source != endpoint
                ):
                    candidates.append(
                        TraversalCandidate(event, endpoint, event.source, "backward")
                    )
        return tuple(
            sorted(
                candidates,
                key=lambda c: (
                    self._edge_sort_key(c.edge_id),
                    c.traverse_to,
                    c.direction,
                ),
            )
        )

    def discover_candidates(
        self, path: ReasoningPath
    ) -> Tuple[TraversalCandidate, ...]:
        """Inspect which adjacent events could extend this path in time order."""
        return tuple(
            c
            for c in self._incident_candidates(path)
            if admissible(path, c, self._observed)
        )

    def discover_path_extensions(
        self, paths: Sequence[ReasoningPath]
    ) -> Tuple[PathExtensionCandidate, ...]:
        """Collect all incoming and outgoing events for global selection."""
        if not all(isinstance(path, ReasoningPath) for path in paths):
            raise ValueError("paths must contain ReasoningPath values")
        extensions = [
            PathExtensionCandidate(path, candidate)
            for path in paths
            for candidate in self._incident_candidates(path)
        ]
        extensions.sort(key=lambda c: self._edge_sort_key(c.edge_id))
        return tuple(extensions)

    def _validate_selection(
        self,
        selected: object,
        candidates: Sequence[PathExtensionCandidate],
    ) -> Tuple[Tuple[str, ...], Optional[str]]:
        if isinstance(selected, (str, bytes)):
            return (), "backend selection must be a sequence of edge IDs"
        try:
            edge_ids = tuple(selected)  # type: ignore[arg-type]
        except TypeError:
            return (), "backend selection is not iterable"

        if not all(isinstance(edge_id, str) for edge_id in edge_ids):
            return (), "backend selection contains a non-string edge ID"
        if len(edge_ids) > self.config.top_k:
            return (), f"backend selected more than K={self.config.top_k} edges"
        if len(set(edge_ids)) != len(edge_ids):
            return (), "backend selection contains duplicate edge IDs"

        candidate_ids = {candidate.edge_id for candidate in candidates}
        unknown = tuple(edge_id for edge_id in edge_ids if edge_id not in candidate_ids)
        if unknown:
            return (), "backend selected unknown/non-candidate edge IDs: " + ", ".join(
                unknown
            )
        return edge_ids, None

    def _expand(self, candidates, selected_ids):
        """Construct the set S(n+1) of distinct ordered event sequences."""
        selected = set(selected_ids)
        paths = {}
        for item in candidates:
            if item.edge_id not in selected:
                continue
            if not admissible(item.parent_path, item.traversal, self._observed):
                continue
            path = item.extend()
            # The same sequence may be discovered from either end. Keep the
            # first anchor in score order without counting the path twice.
            paths.setdefault(path.edge_ids, path)
        return tuple(paths.values())

    def reason(self, report: str, anchors: Sequence[AnchorEntity]) -> ReasoningResult:
        """Reconstruct grounded candidate chains under the paper's K/D budget."""

        _require_text(report, "report")
        if not anchors:
            raise ValueError("at least one anchor is required")
        if not all(isinstance(anchor, AnchorEntity) for anchor in anchors):
            raise ValueError("anchors must contain AnchorEntity values")

        by_entity: Dict[str, AnchorEntity] = {}
        for anchor in anchors:
            if not self._has_incident(anchor.entity_id):
                raise ValueError(
                    f"anchor is not present in observed evidence: {anchor.entity_id}"
                )
            previous = by_entity.get(anchor.entity_id)
            if previous is None or anchor.score > previous.score:
                by_entity[anchor.entity_id] = anchor
        selected_anchors = sorted(
            by_entity.values(), key=lambda anchor: (-anchor.score, anchor.entity_id)
        )[: self.config.top_k]
        # K ranks matching-graph representatives. Each selected representative
        # seeds all its incident members, which never become interchangeable.
        paths = tuple(
            ReasoningPath(member, anchor.score)
            for anchor in selected_anchors
            for member in self._anchor_members(anchor.entity_id)
        )

        coverage = CoverageDecision(False)

        def failure(phase, exc):
            termination = (
                "context_error"
                if isinstance(exc, ReasoningContextError)
                else "backend_error"
            )
            return ReasoningResult(
                paths,
                CoverageDecision(False),
                termination,
                round_number,
                (f"{phase} failed in round {round_number}: {exc}",),
            )

        for round_number in range(1, self.config.max_depth + 1):
            candidates = self.discover_path_extensions(paths)
            try:
                raw = select_in_batches(
                    self.backend,
                    report,
                    paths,
                    candidates,
                    self.config,
                    batch_limit=self.candidate_limit,
                )
                selected, rejection = self._validate_selection(raw, candidates)
                if rejection:
                    raise ValueError(rejection)
            except Exception as exc:
                return failure("selection", exc)

            expanded = self._expand(candidates, selected)
            if not expanded:
                return ReasoningResult(paths, coverage, "exhausted", round_number)
            paths = expanded
            try:
                for path in paths:
                    self._validate_grounded_path(path)
                coverage = self.backend.assess_coverage(report, paths, self.observed)
                if not isinstance(coverage, CoverageDecision):
                    raise TypeError("invalid coverage decision")
            except Exception as exc:
                return failure("coverage", exc)
            if coverage.covered:
                return ReasoningResult(paths, coverage, "covered", round_number)

        return ReasoningResult(paths, coverage, "depth_limit", self.config.max_depth)
