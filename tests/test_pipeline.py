from dataclasses import replace
from datetime import datetime, timezone

import pytest
import torch

from attackweaver.backends import DeterministicScoreBackend
from attackweaver.config import MatchingConfig, PartitionConfig
from attackweaver.embedding import TransEConfig, TransEEmbedder
from attackweaver.graph import CanonicalTriple, stable_entity_id
from attackweaver.matching import AttackWeaverMatcher, MatchingOutput
from attackweaver.partition import partition_graph
from attackweaver.pipeline import (
    IdentifiedAuditEvent,
    MatchRejectedError,
    OOVEmbeddingVectors,
    PipelineAlignmentError,
    PipelineMatchError,
    build_grounded_graph,
    execute_match,
    execute_reasoning,
    ground_reasoning_inputs,
    induced_community_subgraph,
    iter_community_subgraphs,
    simplify_grounded_graph,
    tensorize_graph,
)
from attackweaver.simplification import SimplificationConfig


def _events():
    return (
        IdentifiedAuditEvent("evt-1", "p0", "PROCESS", "p1", "PROCESS", "fork", 1),
        IdentifiedAuditEvent("evt-2", "p1", "PROCESS", "payload", "FILE", "write", 2),
        IdentifiedAuditEvent("evt-3", "p1", "PROCESS", "c2", "FLOW", "send", 3),
        # The canonical graph merges this edge; reasoning must retain both IDs.
        IdentifiedAuditEvent("evt-4", "p1", "PROCESS", "c2", "FLOW", "send", 4),
        IdentifiedAuditEvent(
            "evt-5", "background", "PROCESS", "cache", "FILE", "write", 5
        ),
    )


def _transe_config() -> TransEConfig:
    return TransEConfig(
        embedding_dim=8,
        learning_rate=0.03,
        epochs=3,
        batch_size=2,
        margin=1.0,
        negatives_per_positive=1,
        p_norm=1,
        seed=31,
        weight_decay=0.0,
        normalize_entities=True,
        corrupt_head_probability=0.5,
        init_bound=0.2,
        device="cpu",
    )


def test_partition_induction_preserves_order_attributes_and_event_alignment():
    rows = [
        replace(
            event,
            actor_attributes={"name": event.actor_id},
            event_attributes={"size": i},
        )
        for i, event in enumerate(_events())
    ]
    evidence = replace(
        build_grounded_graph(reversed(rows)), dropped_event_ids=("dropped",)
    )
    groups = [
        {"process:background", "file:cache"},
        {"process:p1", "file:payload", "socket:c2"},
        {"process:p0"},
    ]
    parts = list(iter_community_subgraphs(evidence, iter(groups)))
    assert len(parts) == 3
    for group, part in zip(groups, parts):
        assert part == induced_community_subgraph(evidence, group)
        assert part.graph.nodes == tuple(
            n for n in evidence.graph.nodes if n.id in group
        )
        assert part.graph.edges == tuple(
            e for e in evidence.graph.edges if e.head in group and e.tail in group
        )
        assert part.observed_triples == tuple(
            t
            for t in evidence.observed_triples
            if t.source in group and t.target in group
        )
        assert part.dropped_event_ids == ("dropped",)
    assert [list(part.observed_by_id) for part in parts] == [
        ["evt-5"],
        ["evt-2", "evt-3", "evt-4"],
        [],
    ]
    assert ("evt-3", "evt-4") in parts[1].edge_event_ids
    assert parts[1].node_attributes == {"process:p1": {"name": "p1"}}
    assert set(parts[1].event_attributes) == {"evt-2", "evt-3", "evt-4"}
    assert "evt-1" in evidence.observed_by_id
    with pytest.raises(PipelineAlignmentError, match="disjoint"):
        list(iter_community_subgraphs(evidence, [groups[0], groups[0]]))


def _run_end_to_end():
    evidence = build_grounded_graph(_events())
    partition = partition_graph(evidence.graph, PartitionConfig(gamma=1.0, seed=8))
    community_ids = max(partition.communities, key=len)
    community = induced_community_subgraph(evidence, community_ids)
    assert community.graph.edges

    embedder = TransEEmbedder(_transe_config())
    embedder.fit(evidence.graph)
    query = tensorize_graph(community.graph, embedder)
    provenance = tensorize_graph(community, embedder)

    torch.manual_seed(101)
    matcher = AttackWeaverMatcher(
        node_feature_dim=8,
        edge_feature_dim=8,
        config=MatchingConfig(match_threshold=1e-6),
    ).eval()
    match = execute_match(matcher, query, provenance)
    grounded = ground_reasoning_inputs(match, query, provenance)
    required_relation = community.graph.edges[0].relation
    reasoning = execute_reasoning(
        "Report grounded in one observed relation.",
        grounded,
        backend=DeterministicScoreBackend([required_relation]),
    )
    return evidence, partition, community, provenance, match, grounded, reasoning


def test_deterministic_graph_to_leiden_to_match_to_reasoning() -> None:
    pytest.importorskip("igraph")
    first = _run_end_to_end()
    second = _run_end_to_end()
    evidence, partition, community, provenance, match, grounded, reasoning = first

    merged_key = CanonicalTriple(
        stable_entity_id("p1", "PROCESS"),
        "SEND",
        stable_entity_id("c2", "SOCKET"),
    )
    assert evidence.edge_to_event_ids[merged_key] == ("evt-3", "evt-4")
    assert set(evidence.event_to_edge_index) == {
        "evt-1",
        "evt-2",
        "evt-3",
        "evt-4",
        "evt-5",
    }
    assert provenance.node_ids == tuple(node.id for node in community.graph.nodes)
    assert provenance.edge_triples == community.graph.triples
    assert {triple.edge_id for triple in grounded.observed_triples} == {
        event_id for ids in community.edge_event_ids for event_id in ids
    }
    for triple in grounded.observed_triples:
        original = community.observed_by_id[triple.edge_id]
        assert (triple.source, triple.relation, triple.target, triple.timestamp) == (
            original.source,
            original.relation,
            original.target,
            original.timestamp,
        )
    assert bool(match.matched[0])
    assert reasoning.coverage.covered
    assert not reasoning.backend_rejections

    assert partition.communities == second[1].communities
    assert provenance.node_ids == second[3].node_ids
    assert provenance.edge_triples == second[3].edge_triples
    assert torch.equal(match.edge_probabilities, second[4].edge_probabilities)
    assert grounded.observed_triples == second[5].observed_triples
    assert reasoning == second[6]


def test_pipeline_fails_closed_on_identity_subset_and_match_alignment_errors() -> None:
    duplicate = replace(_events()[1], event_id="evt-1")
    with pytest.raises(ValueError, match="globally unique"):
        build_grounded_graph((_events()[0], duplicate))

    evidence = build_grounded_graph(_events())
    with pytest.raises(PipelineAlignmentError, match="unknown canonical node"):
        induced_community_subgraph(evidence, {"process:not-present"})

    embedder = TransEEmbedder(_transe_config())
    embedder.fit(evidence.graph)
    tensorized = tensorize_graph(evidence, embedder)
    torch.manual_seed(7)
    matcher = AttackWeaverMatcher(8, 8, MatchingConfig(match_threshold=1e-6)).eval()
    output = execute_match(matcher, tensorized, tensorized)

    misaligned = replace(output, edge_probabilities=output.edge_probabilities[:-1])
    with pytest.raises(PipelineAlignmentError, match="do not align"):
        ground_reasoning_inputs(misaligned, tensorized, tensorized)

    rejected = replace(output, matched=torch.zeros_like(output.matched))
    with pytest.raises(MatchRejectedError, match="reasoning is blocked"):
        ground_reasoning_inputs(rejected, tensorized, tensorized)

    unfitted = TransEEmbedder(_transe_config())
    with pytest.raises(PipelineAlignmentError, match="fitted"):
        tensorize_graph(evidence, unfitted)


def test_oov_vectors_use_training_means_or_exact_explicit_handoff() -> None:
    training = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "train-1", "known-p", "PROCESS", "known-f", "FILE", "write", 1
            ),
        )
    )
    target = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "report-1", "new-p", "PROCESS", "new-s", "FLOW", "connect", 2
            ),
        )
    )
    embedder = TransEEmbedder(_transe_config())
    embedder.fit(training.graph)

    frozen = tensorize_graph(target, embedder)
    assert (frozen.oov_entities, frozen.oov_relations) == (2, 1)
    expected = embedder.entity_vectors()
    for node in target.graph.nodes:
        row = frozen.tensor.node_features[frozen.node_index[node.id]]
        assert torch.equal(
            row, expected[-1] if node.type.value == "process" else expected.mean(0)
        )
    assert torch.equal(
        frozen.tensor.edge_features[0], embedder.relation_vectors().mean(0)
    )

    node_vectors = {
        node.id: torch.full((8,), float(index + 1))
        for index, node in enumerate(target.graph.nodes)
    }
    relation = target.graph.edges[0].relation
    handoff = OOVEmbeddingVectors(
        entity_vectors=node_vectors,
        relation_vectors={relation: torch.full((8,), 7.0)},
    )
    tensorized = tensorize_graph(target, embedder, oov_vectors=handoff)

    for index, node_id in enumerate(tensorized.node_ids):
        assert torch.equal(
            tensorized.tensor.node_features[index], node_vectors[node_id]
        )
    assert torch.equal(
        tensorized.tensor.edge_features[0], handoff.relation_vectors[relation]
    )

    incomplete = OOVEmbeddingVectors(
        entity_vectors={target.graph.nodes[0].id: torch.ones(8)},
        relation_vectors={relation: torch.ones(8)},
    )
    with pytest.raises(PipelineAlignmentError, match="must match exactly"):
        tensorize_graph(target, embedder, oov_vectors=incomplete)


def test_match_output_is_bound_to_both_same_shaped_input_graphs() -> None:
    first = build_grounded_graph(
        (IdentifiedAuditEvent("first-1", "a-p", "PROCESS", "a-f", "FILE", "write", 1),)
    )
    second = build_grounded_graph(
        (IdentifiedAuditEvent("second-1", "b-p", "PROCESS", "b-f", "FILE", "write", 2),)
    )
    embedder = TransEEmbedder(_transe_config())
    embedder.fit(first.graph.triples + second.graph.triples)
    first_tensor = tensorize_graph(first, embedder)
    second_tensor = tensorize_graph(second, embedder)
    assert first_tensor.tensor.num_nodes == second_tensor.tensor.num_nodes
    assert first_tensor.tensor.num_edges == second_tensor.tensor.num_edges

    torch.manual_seed(19)
    matcher = AttackWeaverMatcher(8, 8, MatchingConfig(match_threshold=1e-6)).eval()
    output = execute_match(matcher, first_tensor, second_tensor)
    grounded = ground_reasoning_inputs(
        output, first_tensor, second_tensor, require_match=False
    )
    assert {triple.edge_id for triple in grounded.observed_triples} == {"second-1"}
    grounded_triple = grounded.observed_triples[0]
    provenance_node_scores = {
        node_id: float(output.node_anchor_scores[index])
        for index, node_id in enumerate(second_tensor.node_ids)
    }
    assert grounded_triple.relation_importance_score == pytest.approx(
        float(output.edge_probabilities[0])
    )
    assert grounded_triple.source_entity_importance_score == pytest.approx(
        provenance_node_scores[grounded_triple.source]
    )
    assert grounded_triple.target_entity_importance_score == pytest.approx(
        provenance_node_scores[grounded_triple.target]
    )

    with pytest.raises(PipelineAlignmentError, match="fingerprint"):
        ground_reasoning_inputs(
            output, second_tensor, first_tensor, require_match=False
        )

    unbound = MatchingOutput(
        logits=output.logits,
        probabilities=output.probabilities,
        matched=output.matched,
        edge_logits=output.edge_logits,
        edge_probabilities=output.edge_probabilities,
        evidence_weights=output.evidence_weights,
        node_anchor_scores=output.node_anchor_scores,
        query_node_states=output.query_node_states,
        provenance_node_states=output.provenance_node_states,
    )
    with pytest.raises(PipelineMatchError, match="graph-bound"):
        ground_reasoning_inputs(
            unbound, first_tensor, second_tensor, require_match=False
        )


def test_numeric_and_iso_timestamps_are_normalized_without_changing_identity() -> None:
    evidence = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "iso",
                "p1",
                "PROCESS",
                "f1",
                "FILE",
                "write",
                "2026-01-02T03:04:05Z",
            ),
            IdentifiedAuditEvent(
                "numeric", "p2", "PROCESS", "f2", "FILE", "write", "42.5"
            ),
        )
    )
    observed = evidence.observed_by_id
    assert observed["numeric"].timestamp == 42.5
    assert (
        observed["iso"].timestamp
        == datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp()
    )
    assert observed["numeric"].edge_id == "numeric"
    assert observed["iso"].edge_id == "iso"

    with pytest.raises(PipelineAlignmentError, match="numeric or ISO-8601"):
        build_grounded_graph(
            (
                IdentifiedAuditEvent(
                    "bad-time", "p", "PROCESS", "f", "FILE", "write", "later"
                ),
            )
        )


def test_grounded_simplification_rewrites_merged_endpoints_and_keeps_event_ids() -> (
    None
):
    evidence = build_grounded_graph(
        (
            IdentifiedAuditEvent("one", "p1", "PROCESS", "f", "FILE", "write", 1),
            IdentifiedAuditEvent("two", "p2", "PROCESS", "f", "FILE", "write", 2),
        )
    )
    simplified, manifest = simplify_grounded_graph(
        evidence,
        SimplificationConfig(remove_read_only_initialization=False),
        node_attributes={
            stable_entity_id("p1", "PROCESS"): {"image": "/bin/worker", "args": []},
            stable_entity_id("p2", "PROCESS"): {"image": "/bin/worker", "args": []},
        },
    )
    assert len(simplified.graph.edges) == 1
    assert simplified.graph.edges[0].count == 2
    assert simplified.edge_event_ids == (("one", "two"),)
    assert {triple.edge_id for triple in simplified.observed_triples} == {"one", "two"}
    assert len({triple.source for triple in simplified.observed_triples}) == 1
    assert manifest.node_merges[0].members == (
        stable_entity_id("p1", "PROCESS"),
        stable_entity_id("p2", "PROCESS"),
    )


def test_nanosecond_order_and_repeated_entity():
    from attackweaver.reasoning import GroundedReasoner, ReasoningPath

    t = 1557946699571502038
    evidence = build_grounded_graph(
        [
            IdentifiedAuditEvent("write", "p", "process", "f", "file", "WRITE", str(t)),
            IdentifiedAuditEvent("early", "p", "process", "f", "file", "READ", t - 1),
            IdentifiedAuditEvent("late", "p", "process", "f", "file", "READ", t + 1),
        ]
    )
    observed = evidence.observed_by_id
    assert (
        observed["early"].timestamp
        < observed["write"].timestamp
        < observed["late"].timestamp
    )
    reasoner = GroundedReasoner(evidence.observed_triples)
    path = ReasoningPath(observed["write"].source)
    write = next(c for c in reasoner.discover_candidates(path) if c.edge_id == "write")
    path = path.extend(write)
    options = reasoner.discover_candidates(path)
    assert {(c.edge_id, c.direction) for c in options} == {
        ("early", "backward"),
        ("late", "forward"),
    }


@pytest.mark.parametrize("dependency", ["source", "destination", "attributes", "none"])
def test_causal_event_aggregation(dependency):
    first = IdentifiedAuditEvent(
        "a", "p", "process", "f", "file", "WRITE", 1, event_attributes={"size": 8}
    )
    events = [
        first,
        replace(
            first,
            event_id="b",
            timestamp=3,
            event_attributes={"size": 9 if dependency == "attributes" else 8},
        ),
    ]
    if dependency == "source":
        events.append(IdentifiedAuditEvent("c", "p", "process", "g", "file", "READ", 2))
    if dependency == "destination":
        events.append(IdentifiedAuditEvent("c", "q", "process", "f", "file", "READ", 2))
    graph, manifest = simplify_grounded_graph(build_grounded_graph(reversed(events)))
    writes = [e for e in graph.graph.edges if e.relation == "WRITE"]
    assert [e.first_timestamp for e in writes] == (
        [1] if dependency == "none" else [1, 3]
    )
    assert graph.edge_to_event_ids[writes[0].triple] == ("a", "b")
    assert manifest.output_edge_count == len(graph.graph.edges)
    assert (graph.event_to_edge_index["a"] == graph.event_to_edge_index["b"]) == (
        dependency == "none"
    )


@pytest.mark.parametrize("relation", ["WRITE", "READ"])
@pytest.mark.parametrize("change", ["file", "image", "command", "missing", "none"])
def test_endpoint_snapshots_control_event_merging(relation, change):
    actor = {"image": "/bin/worker", "cmdLine": "worker a"}
    obj = {"filePath": "/old"}
    first = IdentifiedAuditEvent(
        "a",
        "p",
        "process",
        "f",
        "file",
        relation,
        1,
        actor_attributes=actor,
        object_attributes=obj,
    )
    second = replace(
        first,
        event_id="b",
        timestamp=2,
        actor_attributes={
            "image": "/bin/other" if change == "image" else actor["image"],
            "cmdLine": "worker b" if change == "command" else actor["cmdLine"],
        },
        object_attributes=(
            None
            if change == "missing"
            else {"filePath": "/new" if change == "file" else "/old"}
        ),
    )
    graph, manifest = simplify_grounded_graph(build_grounded_graph([second, first]))
    assert (
        len(graph.graph.edges)
        == manifest.output_edge_count
        == (1 if change == "none" else 2)
    )
    assert set(graph.event_to_edge_index) == {"a", "b"}
    assert (graph.event_to_edge_index["a"] == graph.event_to_edge_index["b"]) == (
        change == "none"
    )
    assert sum(e.count for e in graph.graph.edges) == 2
