"""Graph pairs must be reproducible and sampled independently of annotations."""

import json
import sys
from pathlib import Path

import pytest

from attackweaver.cli import main
from attackweaver.ingest import normalize
from attackweaver.pairs import build_pairs, build_report_pairs, load_pairs, vf2_label


@pytest.fixture
def events():
    return list(
        normalize([Path(__file__).resolve().parents[1] / "data/examples/events.csv"])
    )


def pair_command(monkeypatch, events, output, *options):
    args = ["attackweaver", "build-pairs", "--dataset", "example"]
    args += ["--events", str(events), "--output", str(output), *options]
    monkeypatch.setattr(sys, "argv", args)
    return main()


def test_query_min_cli_and_split_replay(events, tmp_path, monkeypatch, capsys):
    source = tmp_path / "events.jsonl"
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    output = tmp_path / "pairs"
    assert (
        pair_command(
            monkeypatch,
            source,
            output,
            "--size",
            "5",
            "--query-min",
            "2",
            "--limit",
            "60",
        )
        == 0
    )
    index = json.loads(capsys.readouterr().out)
    assert index["query_min"] == 2
    assert index == build_pairs(
        reversed(events), tmp_path / "replay", "example", size=5, query_min=2, limit=60
    )
    sizes = set()
    for split in ("train", "validation", "test"):
        part = index["splits"][split]
        assert part["count"] > 0
        for pair, query, candidate in load_pairs(output, split):
            sizes.add(len(query["nodes"]))
            assert len(candidate["nodes"]) == 5
            assert pair["label"] == vf2_label(query, candidate)
            for graph in (query, candidate):
                assert all(
                    part["start"] <= edge[3] <= part["end"] for edge in graph["edges"]
                )
    assert sizes == {2, 3, 4, 5}


def test_query_size_limits_and_legacy_default(events, tmp_path):
    for minimum in (1, 6):
        with pytest.raises(ValueError, match="Query minimum"):
            build_pairs(events, tmp_path, "example", size=5, query_min=minimum)
    index = build_pairs(events, tmp_path, "example", size=5, limit=20)
    assert "query_min" not in index
    pairs = list(load_pairs(tmp_path))
    assert pairs and all(len(q["nodes"]) == len(c["nodes"]) == 5 for _, q, c in pairs)


def test_report_rejects_query_min(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        pair_command(
            monkeypatch,
            "events",
            tmp_path,
            "--query",
            "query",
            "--annotation",
            "annotation",
            "--query-min",
            "2",
        )
    assert error.value.code == 2
    assert "--query-min" in capsys.readouterr().err


def report_candidates(events, folder, writes, size):
    query = {
        "dataset": "example",
        "scenario_id": "editor",
        "nodes": {"p": "process", "n": "file"},
        "edges": [["p", "WRITE", "n"]],
    }
    annotation = {
        "scenario_id": "editor",
        "node_ids": ["editor", *[f"note-{i}" for i in writes]],
        "event_ids": [f"event-{i}" for i in writes],
    }
    build_report_pairs(
        events, folder, "example", query, annotation, limit=32, size=size
    )
    return [
        (
            pair["candidate_graph_id"],
            frozenset(e[4] for e in graph["edges"]),
            pair["label"],
        )
        for pair, _, graph in load_pairs(folder, "report")
    ]


def test_mixed_candidates_do_not_depend_on_annotation_size(events, tmp_path):
    # With a two-node BFS budget, the second annotation only fits a whole community.
    small = report_candidates(events[:5], tmp_path / "one", [1], size=2)
    large = report_candidates(events[:5], tmp_path / "two", [1, 2], size=2)
    assert [r[:2] for r in small] == [r[:2] for r in large]
    assert {len(ids) for _, ids, _ in small} == {1, 5}
    assert len(small) == len({ids for _, ids, _ in small}) == 6
    for (_, ids, one), (_, _, two) in zip(small, large):
        assert one == ("event-1" in ids)
        assert two == ({"event-1", "event-2"} <= ids)
    assert small != large


def test_whole_community_is_not_repeated_in_a_full_size_bfs(events, tmp_path):
    # The first event is a READ, so BFS and source order differ on this star.
    candidates = report_candidates(events[:5], tmp_path, [1], size=6)
    assert len(candidates) == 1
    assert candidates[0][1] == {e["event_id"] for e in events[:5]}


def test_one_hop_cross_community_candidates(monkeypatch, tmp_path):
    from attackweaver.pairs import graph_from_events

    events = [
        dict(
            event_id=str(i),
            actor_id=a,
            actor_type="process",
            object_id=b,
            object_type=kind,
            relation=rel,
            timestamp=i,
        )
        for i, (a, rel, b, kind) in enumerate(
            [
                ("p", "START", "s", "socket"),
                ("p", "CREATE", "f", "file"),
                ("q", "READ", "f", "file"),
                ("q", "WRITE", "g", "file"),
            ]
        )
    ]
    groups = [graph_from_events(events[:1]), graph_from_events(events[2:])]
    monkeypatch.setattr(
        "attackweaver.pairs.community_graphs", lambda *args: list(groups)
    )
    query = dict(
        dataset="sample",
        scenario_id="case",
        nodes={"a": "process", "b": "file"},
        edges=[["a", "CREATE", "b"]],
    )
    results = []
    for i, (ids, nodes) in enumerate(
        [
            (["0", "1"], ["p", "s", "f"]),
            (["2", "3"], ["q", "f", "g"]),
        ]
    ):
        path = tmp_path / str(i)
        annotation = dict(scenario_id="case", node_ids=nodes, event_ids=ids)
        build_report_pairs(
            events, path, "sample", query, annotation, one_hop=True, pair_offset=10
        )
        results.append(list(load_pairs(path, "report")))
    first, second = results
    assert [pair["pair_id"] for pair, _, _ in first] == [
        f"case-{i:04}" for i in range(10, 14)
    ]
    assert [c for _, _, c in first] == [c for _, _, c in second]
    assert [p["label"] for p, _, _ in first] != [p["label"] for p, _, _ in second]
    (positive,) = [c for p, _, c in first if p["label"]]
    assert set(positive["nodes"]) == {"p", "s", "f"}
    assert positive["edges"] == graph_from_events(events[:2])["edges"]


def test_one_hop_recovers_branches_sharing_a_parent(monkeypatch, tmp_path):
    from attackweaver.pairs import graph_from_events

    events = [
        dict(
            event_id=str(i),
            actor_id=a,
            actor_type="process",
            relation=r,
            object_id=b,
            object_type="process" if r == "CLONE" else "socket",
            timestamp=i,
        )
        for i, (a, r, b) in enumerate(
            [
                ("a", "SENDTO", "s1"),
                ("b", "SENDTO", "s2"),
                ("parent", "CLONE", "a"),
                ("parent", "CLONE", "b"),
                ("parent", "SENDTO", "other"),
            ]
        )
    ]
    groups = [graph_from_events([events[i]]) for i in (0, 1, 4)]
    monkeypatch.setattr("attackweaver.pairs.community_graphs", lambda *a: list(groups))
    query = dict(
        dataset="sample",
        scenario_id="case",
        nodes={"a": "process", "s1": "socket"},
        edges=[["a", "SENDTO", "s1"]],
    )

    def sample(folder, selected, limit=32):
        subset = [events[i] for i in selected]
        ann = dict(
            scenario_id="case",
            node_ids=list(graph_from_events(subset)["nodes"]),
            event_ids=[e["event_id"] for e in subset],
        )
        build_report_pairs(
            events, folder, "sample", query, ann, one_hop=True, limit=limit
        )
        return list(load_pairs(folder, "report"))

    first = sample(tmp_path / "siblings", [0, 1])
    second = sample(tmp_path / "other", [4])
    assert [c for _, _, c in first] == [c for _, _, c in second]
    (joined,) = [c for p, _, c in first if p["label"]]
    assert set(joined["nodes"]) == {"parent", "a", "b", "s1", "s2"}
    assert joined["edges"] == graph_from_events(events[:4])["edges"]
    limited = sample(tmp_path / "limited", [0, 1], limit=3)
    assert len(limited) == 3
    assert any(len(c["nodes"]) > 2 for _, _, c in limited)
