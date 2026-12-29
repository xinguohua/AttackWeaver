import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import pytest

from attackweaver.graph import canonical_relation
from attackweaver.ingest import DIRECTIONS


BASE = Path(__file__).resolve().parents[1] / "data" / "annotations"


@pytest.mark.skipif(not BASE.is_dir(), reason="Requires the annotation data package")
def test_query_edges_resolve_to_directed_events():
    mappings = defaultdict(list)
    with (BASE / "query_mappings.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            mappings[row["scenario_id"]].append(row)
    with (BASE / "scenarios.csv").open(encoding="utf-8") as stream:
        scenarios = list(csv.DictReader(stream))
    assert set(mappings) == {s["scenario_id"] for s in scenarios}
    assert len(mappings) == 26

    for scenario in scenarios:
        query = json.loads((BASE / scenario["query_file"]).read_text())
        annotation = json.loads((BASE / scenario["behavior_file"]).read_text())
        assert (
            query["scenario_id"] == scenario["scenario_id"] == annotation["scenario_id"]
        )
        assert scenario["evaluation_role"] == "report_excerpt"
        with (BASE / scenario["node_file"]).open() as stream:
            types = {
                n["node_id"]: n["entity_type"]
                for n in csv.DictReader(stream)
                if n["matched_in_source"] == "1"
            }
        required = set(annotation["event_ids"])
        with gzip.open(BASE / scenario["edge_file"], "rt") as stream:
            events = {
                e["event_id"]: e
                for e in csv.DictReader(stream)
                if e["event_id"] in required
            }
        assert set(events) == required
        supported, observed = set(), set()
        for row in mappings[scenario["scenario_id"]]:
            assert row["basis"] and row["report_ref"] == annotation.get(
                "report_ref", query["report_ref"]
            )
            src, rel, dst = (
                row[f"query_{field}"] for field in ("source", "relation", "target")
            )
            assert [src, rel, dst] in query["edges"]
            u, v = row["query_source_node_id"], row["query_target_node_id"]
            assert (types[u], types[v]) == (query["nodes"][src], query["nodes"][dst])
            x, y = row["observed_source"], row["observed_target"]
            raw = row["observed_relation"]
            relation = canonical_relation(raw)
            assert {u, v} == {x, y}
            assert (x, relation, y) not in observed
            observed.add((x, relation, y))
            ids = row["event_ids"].split()
            assert ids
            for event_id in ids:
                event = events.pop(event_id)
                assert event["relation"] == raw
                a, b = event["actor_id"], event["object_id"]
                if DIRECTIONS[relation].value == "object_to_actor":
                    a, b = b, a
                assert (x, y) == (a, b)
            kind = row["evidence_kind"]
            if kind == "context":
                assert relation != rel
                continue
            if kind == "indirect":
                assert (rel, relation) in {
                    ("CONNECT", "SENDTO"),
                    ("CONNECT", "START"),
                    ("WRITE", "CREATE"),
                }
            else:
                assert kind == "direct"
                assert rel == relation
            assert (u, v) == (x, y)
            supported.add((src, rel, dst))
        assert not events
        assert supported == {tuple(edge) for edge in query["edges"]}


@pytest.mark.skipif(not BASE.is_dir(), reason="Requires the annotation data package")
def test_firefox_excerpt_keeps_distinct_browser_subjects():
    query = json.loads((BASE.parent / "query_graphs/01-e3-theia.json").read_text())
    assert query["report_ref"] == "E3 §3.3.4"
    assert {tuple(edge) for edge in query["edges"]} == {
        ("firefox", "CONNECT", "web"),
        ("firefox", "WRITE", "executable"),
    }
    with (BASE / "query_mappings.csv").open(encoding="utf-8") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["scenario_id"] == query["scenario_id"]
        ]
    assert len(rows) == 2 and all(r["evidence_kind"] == "direct" for r in rows)
    assert len({r["query_source_node_id"] for r in rows}) == 2
