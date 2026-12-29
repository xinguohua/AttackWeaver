"""Matching representatives must never substitute for a raw event endpoint."""

import json
from dataclasses import asdict, replace

import torch

from attackweaver.backends import DeterministicScoreBackend
from attackweaver.cli import fit_embeddings, hunt
from attackweaver.config import MatchingConfig, ReasoningConfig
from attackweaver.external_events import (
    ExternalGroundedReasoner,
    StrictJsonlEventSource,
)
from attackweaver.matching import AttackWeaverMatcher
from attackweaver.pipeline import (
    IdentifiedAuditEvent,
    build_external_grounded_graph,
    build_grounded_graph,
    simplify_grounded_graph,
)
from attackweaver.reasoning import AnchorEntity, GroundedReasoner


class RecordingBackend(DeterministicScoreBackend):
    def __init__(self):
        super().__init__()
        self.candidates = []
        self.coverage = []

    def select_candidates(self, report, paths, candidates, limit):
        self.candidates.append(candidates)
        return super().select_candidates(report, paths, candidates, limit)

    def assess_coverage(self, report, paths, observed):
        self.coverage.append((paths, dict(observed)))
        return super().assess_coverage(report, paths, observed)


def test_hunt_expands_and_submits_only_raw_connected_paths():
    # The same name and structural signature allow both file IDs to be merged.
    events = [
        IdentifiedAuditEvent(
            f"event-{n}",
            "editor",
            "process",
            f"note-{i}",
            "file",
            relation,
            n + 1,
            object_attributes={"path": "/tmp/note"},
        )
        for n, i, relation in (
            (0, 0, "READ"),
            (1, 1, "WRITE"),
            (9, 0, "WRITE"),
            (28, 1, "READ"),
        )
    ]
    raw = build_grounded_graph(events)
    embedder = fit_embeddings(raw.graph.triples, 1, "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        model = AttackWeaverMatcher(32, 32, MatchingConfig(match_threshold=1e-6)).eval()
    backend = RecordingBackend()
    output = hunt(
        "The editor reads, writes and reads a note.",
        raw.graph,
        (asdict(e) for e in events),
        embedder,
        model,
        backend,
    )
    assert output["paths"] == [["event-0", "event-1", "event-28"]]
    assert output["termination"] == "exhausted"
    scores = output["communities"][0]["node_scores"]
    assert set(scores) == {"process:editor", "file:note-0"}
    expected = raw.observed_by_id
    for candidates in backend.candidates:
        for candidate in candidates:
            event = candidate.traversal.triple
            original = expected[event.edge_id]
            assert (event.source, event.target) == (original.source, original.target)
            assert (event.relation, event.timestamp) == (
                original.relation,
                original.timestamp,
            )
    assert len(backend.coverage) == 3
    for paths, observed in backend.coverage:
        assert observed["event-1"].target == "file:note-1"
        assert observed["event-1"].target_name == "/tmp/note"
        assert (
            observed["event-1"].target_entity_importance_score == scores["file:note-0"]
        )
        assert (
            observed["event-28"].source_entity_importance_score == scores["file:note-0"]
        )
        for path in paths:
            for step in path.steps:
                event = expected[step.edge_id]
                assert (step.traverse_from, step.traverse_to) == event.event_endpoints
            times = [expected[key].timestamp for key in path.edge_ids]
            assert times == sorted(times)


def _workers():
    # Each process writes before it reads. A representative-only expansion
    # would spuriously link row2 (input -> alpha) to row3 (beta -> output).
    return [
        IdentifiedAuditEvent(
            f"row{i}",
            actor,
            "process",
            file,
            "file",
            relation,
            1557946699571502038 + i,
            actor_attributes={"image": "/bin/demo-worker", "args": "--job"},
            object_attributes={"path": f"/var/{file}"},
        )
        for i, (actor, file, relation) in enumerate(
            [
                ("alpha", "output", "WRITE"),
                ("alpha", "input", "READ"),
                ("beta", "output", "WRITE"),
                ("beta", "input", "READ"),
            ],
            1,
        )
    ]


def test_merged_workers_never_form_a_cross_process_path_in_memory_or_sqlite(tmp_path):
    events = _workers()
    raw = build_grounded_graph(events)
    simple, _ = simplify_grounded_graph(raw)
    assert len(simple.graph.nodes) == 3
    anchors = [AnchorEntity(node.id) for node in simple.graph.nodes]
    source = tmp_path / "events.jsonl"
    source.write_text("".join(json.dumps(asdict(e)) + "\n" for e in events))
    disk = build_external_grounded_graph(StrictJsonlEventSource(source))
    try:
        projected, _ = simplify_grounded_graph(
            disk, node_attributes=raw.node_attributes
        )
        for reasoner in (
            GroundedReasoner(simple.observed_triples),
            GroundedReasoner(projected.materialize().observed_triples),
            ExternalGroundedReasoner(
                disk.external_store,
                {},
                {},
                DeterministicScoreBackend(),
                ReasoningConfig(),
                candidate_limit=7,
            ),
        ):
            result = reasoner.reason("A worker reads then writes.", anchors)
            assert result.termination == "exhausted"
            assert {path.edge_ids for path in result.paths} == {
                (e.event_id,) for e in events
            }
            assert reasoner.observed == raw.observed_by_id
    finally:
        disk.external_store.close()


def test_top_k_selects_representatives_then_considers_every_member():
    simple, _ = simplify_grounded_graph(build_grounded_graph(_workers()))
    backend = RecordingBackend()
    reasoner = GroundedReasoner(
        simple.observed_triples, backend, ReasoningConfig(top_k=1, max_depth=1)
    )
    result = reasoner.reason(
        "A worker writes output.",
        [AnchorEntity("process:alpha", 0.9), AnchorEntity("file:input", 0.8)],
    )
    candidates = backend.candidates[0]
    assert {c.parent_path.anchor_id for c in candidates} == {
        "process:alpha",
        "process:beta",
    }
    assert {c.parent_path.anchor_score for c in candidates} == {0.9}
    assert len(candidates) == 4
    assert len(result.paths) == 1


def test_many_members_share_one_anchor_without_exhausting_selection_context():
    class LimitedContext(RecordingBackend):
        uses_prompt = True
        selection_input_tokens = 2

        def selection_tokens(self, messages):
            return len(json.loads(messages[-1]["content"])["current_paths"])

    write = _workers()[0]
    events = [
        replace(write, actor_id=worker, event_id=worker, timestamp=t)
        for worker, t in (("alpha", 3), ("beta", 2), ("gamma", 1))
    ]
    simple, manifest = simplify_grounded_graph(build_grounded_graph(events))
    backend = LimitedContext()
    result = GroundedReasoner(
        simple.observed_triples, backend, ReasoningConfig(top_k=1, max_depth=1)
    ).reason(
        "A worker writes output.",
        [AnchorEntity(manifest.node_merges[0].representative)],
    )
    assert result.termination == "depth_limit"
    assert [path.edge_ids for path in result.paths] == [("gamma",)]
    assert {c.edge_id for batch in backend.candidates for c in batch} == {
        "alpha",
        "beta",
        "gamma",
    }


def test_external_store_separates_changed_entity_attributes(tmp_path):
    original = _workers()[0]
    changed = replace(
        original, event_id="changed", object_attributes={"path": "/other"}
    )
    repeated = replace(original, event_id="repeat")
    source = tmp_path / "events.jsonl"
    source.write_text(
        "".join(json.dumps(asdict(e)) + "\n" for e in (original, changed, repeated))
    )
    disk = build_external_grounded_graph(StrictJsonlEventSource(source))
    try:
        projected, manifest = simplify_grounded_graph(disk)
        assert len(projected.graph.edges) == manifest.output_edge_count == 2
        materialized = projected.materialize()
        assert sorted(materialized.edge_event_ids) == [("changed",), ("repeat", "row1")]
        assert materialized.observed_event_count == projected.observed_event_count == 3
        again, _ = simplify_grounded_graph(materialized)
        assert sorted(map(sorted, again.edge_event_ids)) == [
            ["changed"],
            ["repeat", "row1"],
        ]
    finally:
        disk.external_store.close()
