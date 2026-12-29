import pytest
import csv
import gzip
import hashlib
import json
from pathlib import Path

from attackweaver.graph import canonical_relation
from attackweaver.pairs import graph_from_events, load_pairs, report_label
from attackweaver.prompts import instruction_prompt
from html import unescape


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.mark.parametrize(
    "name",
    sorted(p.name for p in (DATA / "graph_pairs/report").iterdir() if p.is_dir()),
)
def test_report_labels_against_event_annotations(name):
    folder = DATA / f"graph_pairs/report/{name}"
    query = json.loads((DATA / f"query_graphs/{name}.json").read_text())
    annotation = json.loads((DATA / f"annotations/{name}.json").read_text())
    index = json.loads((folder / "index.json").read_text())
    assert index["annotation"] == annotation
    part = index["splits"]["report"]
    benign = DATA / "graph_pairs/benign" / index["dataset"] / "index.json"
    assert json.loads(benign.read_text())["splits"]["test"]["end"] < annotation["start"]
    with (DATA / f"annotations/nodes/{name}.csv").open() as stream:
        nodes = {n["node_id"]: n["entity_type"] for n in csv.DictReader(stream)}
    nodes = {n: nodes[n] for n in annotation["node_ids"]}
    event_ids = set(annotation["event_ids"])
    with gzip.open(DATA / f"annotations/edges/{name}.csv.gz", "rt") as stream:
        events = [e for e in csv.DictReader(stream) if e["event_id"] in event_ids]
    assert all(
        annotation["start"] <= int(e["timestamp_ns"]) < annotation["end_exclusive"]
        for e in events
    )
    assert set(annotation["event_ids"]) == {e["event_id"] for e in events}
    assert len(event_ids) == len(events) == len(annotation["event_ids"])
    assert set(nodes) == {e[k] for e in events for k in ("actor_id", "object_id")}
    behavior = graph_from_events(
        dict(
            e,
            actor_type=nodes[e["actor_id"]],
            object_type=nodes[e["object_id"]],
            relation=canonical_relation(e["relation"]),
            timestamp=int(e["timestamp_ns"]),
        )
        for e in events
    )
    assert report_label(behavior, nodes, behavior["edges"])
    annotated_triples = {tuple(e[:3]) for e in behavior["edges"]}
    assert annotated_triples == {tuple(e[:3]) for e in index["behavior"]["edges"]}
    assert index["behavior"]["nodes"] == nodes
    seen = set()
    count = 0
    for row, q, c in load_pairs(folder, "report"):
        assert row["scenario_id"] == query["scenario_id"] == annotation["scenario_id"]
        assert q == {k: query[k] for k in ("nodes", "edges")}
        assert row["candidate_graph_id"] not in seen
        seen.add(row["candidate_graph_id"])
        assert all(
            annotation["start"] <= edge[3] < annotation["end_exclusive"]
            for edge in c["edges"]
        )
        assert report_label(c, nodes, behavior["edges"]) == row["label"]
        count += row["label"]
    assert 0 < len(seen) == part["count"] <= 1000
    assert 0 < count == part["positive"] < len(seen)


def test_source_checksums_and_example_prompts():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        file = ROOT / path
        assert file.stat().st_size < 50 * 1024**2
        assert hashlib.sha256(file.read_bytes()).hexdigest() == expected
    html = unescape((ROOT / "website/prompt-templates.html").read_text())
    for line in (DATA / "examples/instructions.jsonl").read_text().splitlines():
        assert instruction_prompt(json.loads(line)) in html


def test_catalog():
    base = DATA / "annotations"
    with (base / "scenarios.csv").open() as stream:
        scenarios = list(csv.DictReader(stream))
    assert len(scenarios) == len({r["scenario_id"] for r in scenarios}) == 26
    published = {
        p.resolve() for p in (DATA / "graph_pairs/report").glob("*/index.json")
    }
    assert len(published) == len(scenarios)
    assert published == {
        (base / s["report_pairs"]).resolve() for s in scenarios
    }
    for s in scenarios:
        assert s["edge_file"] and int(s["edge_events"]) > 0
        index = json.loads((base / s["report_pairs"]).read_text())
        ids = json.loads((base / s["behavior_file"]).read_text())
        assert ids["scenario_id"] == s["scenario_id"]
        assert index["annotation"] == ids
        query = json.loads((base / s["query_file"]).read_text())
        assert query["scenario_id"] == s["scenario_id"]
        with (base / s["node_file"]).open() as stream:
            nodes = list(csv.DictReader(stream))
        assert len(nodes) == int(s["node_records"])
        assert sum(int(n["matched_in_source"]) for n in nodes) == int(
            s["source_matches"]
        )
        if not s["observation_file"]:
            assert int(s["observation_count"]) == 0
            continue
        with gzip.open(base / s["observation_file"], "rt") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == int(s["observation_count"])
        if s["dataset"] == "atlas":
            assert s["observation_kind"] == "ATLAS_marker"
            assert all(r["marker"].endswith("+") for r in rows)
            accesses = [r for r in rows if r["access"]]
            assert accesses and all(
                len(r["process_id"]) == len(r["file_id"]) == 64 for r in accesses
            )
            if s["observation_file"].endswith("12-atlas.csv.gz"):
                benign = DATA / "graph_pairs/benign/atlas/index.json"
                idx = json.loads(benign.read_text())
                first = min(int(r["clock_seconds"]) for r in rows)
                assert idx["source"] == "ATLAS S2/logs/security_events.txt"
                assert idx["before"] == (1514678400 + first) * 10**9
                assert idx["splits"]["test"]["end"] < idx["before"]
            if s["edge_file"]:
                markers = {int(r["row"]): r for r in rows if r["host"] == "h1"}
                with gzip.open(base / s["edge_file"], "rt") as stream:
                    edges = list(csv.DictReader(stream))
                assert len(edges) == int(s["edge_events"])
                for edge in edges:
                    assert edge["event_id"].endswith("-h1:" + edge["row"])
                    assert edge["marker_rows"]
                    for row in edge["marker_rows"].split():
                        mark = markers[int(row)]
                        assert mark["marker"] == "-LA+"
                        seconds = int(mark["clock_seconds"]) + 1514678400
                        assert seconds * 10**9 == int(edge["timestamp_ns"])
                        if edge["relation"] == "READ":
                            assert mark["file_id"] == edge["object_id"]
                            assert "readdata" in mark["access"]
        else:
            ids = {n["node_id"] for n in nodes}
            assert all({r["actor_id"], r["object_id"]} <= ids for r in rows)


def test_binfmt_elevate_excerpt():
    base = DATA / "annotations"
    behavior = json.loads((base / "22-e5-theia.json").read_text())
    assert behavior["report_ref"] == "E5 §8.6.5 (14:54 EDT)"
    assert behavior["activity"] == "malicious"
    assert behavior["file_name"] == "/run/shm/lc"
    with gzip.open(base / "edges/22-e5-theia.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["relation"] for r in rows] == [
        "EVENT_OPEN", "EVENT_WRITE", "EVENT_EXECUTE"
    ]
    assert [r["event_id"] for r in rows[1:]] == behavior["event_ids"] == [
        "6D150A89-6387-5FF9-A4EC-15A69A6FFDB1",
        "0DD99030-914C-5DB9-A156-24BA59C249AC",
    ]
    times = [int(r["timestamp_ns"]) for r in rows]
    assert 1557946485000000000 <= times[0] < times[1] < times[2] < 1557946486000000000
    for name in ("21-e5-theia", "23-e5-theia"):
        adjacent = json.loads((base / f"{name}.json").read_text())
        assert set(behavior["event_ids"]).isdisjoint(adjacent["event_ids"])
    folder = DATA / "graph_pairs/report/22-e5-theia"
    selected = set(behavior["event_ids"])
    hits = [
        row["candidate_graph_id"] for row, _, graph in load_pairs(folder, "report")
        if selected <= {edge[4] for edge in graph["edges"]}
    ]
    assert hits == ["a0ad21aef6eb127bf40664767e468a7fbaf82f2e283db83dcb8d5cf043a55be5"]


def test_instruction_sources_and_choices():
    rows = list(
        map(json.loads, (DATA / "examples/instructions.jsonl").read_text().splitlines())
    )
    page = (ROOT / "website/prompt-templates.html").read_text()
    choices = [row for row in rows if row["task"] == "step_selection"]
    coverage = [row for row in rows if row["task"] == "coverage_determination"]
    assert len(choices) >= 3 and len(coverage) >= 3
    assert {row["output"] for row in coverage} == {False, True}
    assert any(
        option[2] == "registry/A972977C-95EC-9F21-DCC4-595CA3A0E033"
        for row in choices
        for option in row["input"]["options"].values()
    )
    for row in rows:
        source, inputs = row["source"], row["input"]
        assert source["technique"] == inputs["technique"]
        assert inputs["report"].strip()
        for key in ("metadata", "archive"):
            assert f'/{source["commit"]}/{source[key]}"' in page
            assert len(bytes.fromhex(source[key + "_sha256"])) == 32
        if row["task"] == "step_selection":
            options = inputs["options"]
            assert row["output"] in options
            assert len(set(map(tuple, options.values()))) == len(options)
            count = len(options)
        else:
            count = sum(map(len, inputs["paths"]))
        assert len(source["evidence"]) == count > 0
        for event in source["evidence"]:
            assert event["line"] > 0 and event["utc_time"]
            assert event["event_id"] in (1, 11, 13)
            assert len(bytes.fromhex(event["sha256"])) == 32


def test_rq4_figures():
    base = ROOT / "supplementary/rq4"
    index = (base / "README.md").read_text()
    for dataset in ("e5_theia", "e5_cadets", "atlas", "optc"):
        for ext, signature in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
            figure = base / f"hyperparameters_{dataset}.{ext}"
            assert f"({figure.name})" in index
            with figure.open("rb") as stream:
                assert stream.read(4) == signature


def test_cadets_training_files_have_distinct_typed_aliases():
    folder = DATA / "graph_pairs/benign/e5-cadets"
    train = json.loads((folder / "index.json").read_text())["splits"]["train"]
    execute = "1C9D5543-66B5-4D23-B13C-9279032A1B7B"
    expected = {
        execute: ("EXECUTE", "/usr/local/bin/bash"),
        execute + ":2": ("EXECUTE", "/libexec/ld-elf.so.1"),
        "A219561D-9237-4FD0-8FE1-D9220F340C66": ("OPEN", "/dev/hpet0"),
    }
    seen = set()
    for shard in train["graphs"]:
        with gzip.open(folder / shard["path"]) as stream:
            for line in stream:
                graph = json.loads(line)
                for head, relation, tail, _, uid in graph["edges"]:
                    if uid not in expected:
                        continue
                    action, path = expected[uid]
                    assert relation == action
                    file, actor = (head, tail) if action == "EXECUTE" else (tail, head)
                    assert graph["nodes"][file] == "file"
                    assert graph["nodes"][actor] == "process"
                    alias = train["entity_aliases"]["file:" + file]
                    assert alias == "file:sha256-" + hashlib.sha256(path.encode()).hexdigest()
                    seen.add(uid)
    assert seen == expected.keys()


def test_benign_pair_counts():
    for name in ("e5-cadets", "e5-theia", "atlas", "optc"):
        folder = DATA / "graph_pairs/benign" / name
        split = json.loads((folder / "index.json").read_text())["splits"]["test"]
        labels = [p["label"] for p, _, _ in load_pairs(folder, "test")]
        assert (len(labels), sum(labels)) == (split["count"], split["positive"])
