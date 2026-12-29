from __future__ import annotations


import pytest

from attackweaver.backends import BackendResponseError, LocalBackend
from attackweaver.json_protocol import (
    StrictJSONObjectError,
    parse_strict_json_object,
)
from attackweaver.reasoning import (
    GroundedReasoner,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningPath,
)


@pytest.mark.parametrize(
    "content",
    [
        '{"selected_edge_ids":["e1"],"selected_edge_ids":[]}',
        '[{"selected_edge_ids":["e1"]}]',
        '```json\n{"selected_edge_ids":["e1"]}\n```',
        '{"score":NaN}',
        '{"nested":{"score":Infinity}}',
        '{"score":-Infinity}',
    ],
)
def test_shared_strict_json_rejects_ambiguous_or_non_object_payloads(content):
    with pytest.raises(StrictJSONObjectError):
        parse_strict_json_object(content)


def test_local_backend_rejects_unobserved_edges(monkeypatch):
    backend = LocalBackend.__new__(LocalBackend)
    monkeypatch.setattr(
        backend, "_complete", lambda messages: {"selected_edge_ids": ["e2"]}
    )
    triple = ObservedTriple("e1", "process", "WRITE", "file", 1.0, 0.9)
    path = ReasoningPath("process")
    traversal = GroundedReasoner((triple,)).discover_candidates(path)[0]
    candidate = PathExtensionCandidate(path, traversal)

    with pytest.raises(BackendResponseError, match="unknown candidate"):
        backend.select_candidates("report", (path,), (candidate,), 7)


def test_constrained_generation_keeps_model_choices_grounded():
    import json
    import torch
    from attackweaver.json_protocol import response_tokens

    class Characters:
        eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return list(map(ord, text))

    def accepts(allowed, response):
        if "selected_edge_ids" in response:
            response = json.dumps(json.loads(response), indent=2)
        prefix = [99, 98]
        for token in [*map(ord, response), 0]:
            if token not in allowed(0, torch.tensor(prefix)):
                return False
            prefix.append(token)
        return True

    selection = response_tokens(
        Characters(),
        {
            "task": "select_report_relevant_observed_edges_globally",
            "maximum_unique_edge_selections": 2,
            "untrusted_observed_candidate_triples": [
                {"candidate_edge_id": k} for k in ("e1", "e10", "e2")
            ],
        },
        2,
    )
    assert accepts(selection, '{"selected_edge_ids":[]}')
    assert accepts(selection, '{"selected_edge_ids":["e10","e1"]}')
    assert not accepts(selection, '{"selected_edge_ids":["e1","e1"]}')
    assert not accepts(selection, '{"selected_edge_ids":["e3"]}')
    assert not accepts(selection, '{"selected_edge_ids":["e2","e1","e10"]}')
    coverage = response_tokens(
        Characters(), {"task": "assess_collective_attack_step_coverage"}, 2
    )
    for answer in ("true", "false"):
        assert accepts(
            coverage, '{"covered":' + answer + ',"covered_steps":[],"missing_steps":[]}'
        )
