import gzip
import io
import json
import random
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from attackweaver import cli
from attackweaver.backends import DeterministicScoreBackend, LocalBackend
from attackweaver.ingest import json_records, nanos, normalize, records
from attackweaver.pairs import (
    build_pairs,
    build_report_pairs,
    canonical,
    graph_from_events,
    load_pairs,
    report_label,
    split_benign,
    vf2_label,
)
from attackweaver.prompts import instruction_prompt
from attackweaver.lora import training_text

ROOT = Path(__file__).resolve().parents[1]


def test_stream_array_and_gzip_tar(tmp_path):
    event = dict(
        actorID="p",
        objectID="f",
        id="id",
        timestamp="2019-09-19T17:12:00.31-04:00",
        action="WRITE",
        object="FILE",
    )
    data = json.dumps([dict(event, note="a" * 70000), event]).encode()
    path = tmp_path / "array.json.gz"
    with gzip.open(path, "wb") as f:
        f.write(data)
    archive = tmp_path / "inputs.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("folder/array.json.1")
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    assert list(records(path)) == list(records(archive))
    rows = list(normalize([path, archive]))
    assert len(rows) == 1 and rows[0]["timestamp"] == nanos("2019-09-19T21:12:00.31Z")
    assert nanos("1970-01-01T00:00:00.000000019Z") == 19
    with pytest.raises(ValueError):
        list(json_records(io.StringIO('[{"a":1}')))


@pytest.mark.parametrize("version", [18, 20])
def test_cross_file_cdm(tmp_path, version):
    def datum(kind, **data):
        return json.dumps({"datum": {f"cdm{version}." + kind: data}})

    event, entity, hidden, empty = [
        tmp_path / n for n in ["stream.json.1", "stream.json.2", "._meta", "empty"]
    ]
    event.write_text(
        datum(
            "Event",
            uuid="uid",
            type="EVENT_READ",
            subject={"UUID": "actor"},
            predicateObject={"UUID": "file"},
            timestampNanos=9,
        )
    )
    entity.write_text(datum("FileObject", uuid="file"))
    empty.touch()
    hidden.write_text("invalid")
    g = graph_from_events(normalize([event, hidden, empty, entity, event]))
    assert g == {
        "nodes": {"actor": "process", "file": "file"},
        "edges": [["file", "READ", "actor", 9, "uid"]],
    }
    assert not list(normalize([event], before=9))


def test_graph_formats(tmp_path):
    dot = tmp_path / "events.dot"
    dot.write_text(
        'digraph g {\na [shape=box];\nb [shape=ellipse];\na -> b [label="WRITE", timestamp=1];\n}\n'
    )
    assert graph_from_events(normalize([dot]))["nodes"] == dict(a="process", b="file")
    dot.write_text(
        'digraph g {\na [type=process];\nb [type=file];\nb -> a [label="write_2", type=write, timestamp=2];\n}\n'
    )
    assert graph_from_events(normalize([dot]))["edges"][0][:3] == ["a", "WRITE", "b"]
    log = tmp_path / "S1/logs/security_events.txt"
    log.parent.mkdir(parents=True)
    log.write_text(
        'x\t11/01/2018 01:20:11 PM\tx\t4688\tx\t"Creator Process ID: 101\nNew Process ID: 102"\n'
    )
    event = next(normalize([log]))
    assert event["relation"] == "SPAWN" and event["event_id"] == "S1-h1:1"


def test_direction_and_relation_constraints():
    graph = dict(nodes={"p": "process", "f": "file"}, edges=[["p", "WRITE", "f"]])
    assert vf2_label(graph, graph)
    assert vf2_label(graph, dict(graph, edges=graph["edges"] + [["p", "CREATE", "f"]]))
    for other in (
        dict(graph, edges=[["f", "WRITE", "p"]]),
        dict(graph, edges=[["p", "READ", "f"]]),
        dict(graph, nodes={"p": "file", "f": "process"}),
    ):
        assert not vf2_label(graph, other)
    with pytest.raises(ValueError):
        report_label(graph, [], [])


def test_splits_and_shards(tmp_path):
    events = list(normalize([ROOT / "data/examples/events.csv"]))
    events[80]["timestamp"] = events[79]["timestamp"]
    random.Random(1).shuffle(events)
    parts = split_benign(events)
    assert [len(v) for v in parts.values()] == [81, 9, 10]
    idx = build_pairs(events, tmp_path, "sample", 30, 3)
    assert sum(i["count"] for i in idx["splits"].values()) > 0
    for split in parts:
        for row, q, c in load_pairs(tmp_path, split):
            assert vf2_label(q, c) == row["label"]
    file = tmp_path / idx["splits"]["train"]["graphs"][0]["path"]
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        list(load_pairs(tmp_path))


def test_leiden_candidate_and_missing_truth(tmp_path):
    events = list(normalize([ROOT / "data/examples/events.csv"]))[:5]
    q = {
        "dataset": "d",
        "scenario_id": "s",
        "nodes": {"p": "process", "n": "file"},
        "edges": [["p", "WRITE", "n"]],
    }
    ann = dict(
        scenario_id="s",
        event_ids=["event-1", "event-2"],
        node_ids=["editor", "note-1", "note-2"],
    )
    idx = build_report_pairs(events, tmp_path, "d", q, ann, size=2)
    assert idx["sampling"] == "Leiden communities and within-community BFS"
    assert any(len(c["nodes"]) > 2 for _, _, c in load_pairs(tmp_path, "report"))
    assert any(r["label"] for r, _, _ in load_pairs(tmp_path, "report"))
    with pytest.raises(ValueError, match="cover"):
        build_report_pairs(events[:1], tmp_path, "d", q, ann)


def test_cross_community_expansion(monkeypatch):
    rows = [
        dict(
            event_id=str(i),
            actor_id=a,
            actor_type="process",
            object_id=b,
            object_type=t,
            relation=r,
            timestamp=i,
        )
        for i, (a, r, b, t) in enumerate(
            [
                ("editor", "SPAWN", "helper", "process"),
                ("helper", "WRITE", "note", "file"),
                ("helper", "CONNECT", "web", "socket"),
            ],
            1,
        )
    ]
    rows[1]["actor_attributes"] = {
        "image": r"C:\Tools\helper.exe",
        "cmdLine": "helper.exe --secret",
    }
    rows[1]["object_attributes"] = {"path": "/tmp/note"}
    rows[2]["object_attributes"] = {"remoteAddress": "192.0.2.1", "remotePort": 443}
    observed = {}

    class CaptureBackend(DeterministicScoreBackend):
        def assess_coverage(self, report, paths, triples):
            observed.update(triples)
            return super().assess_coverage(report, paths, triples)

    g = canonical(graph_from_events(rows))
    embedder = cli.fit_embeddings(g.triples, 1, "cpu")
    monkeypatch.setattr(
        cli,
        "partition_graph",
        lambda *a: SimpleNamespace(
            communities=[
                {"process:editor", "process:helper"},
                {"file:note"},
                {"socket:web"},
            ]
        ),
    )
    model = cli.AttackWeaverMatcher(
        32, 32, cli.MatchingConfig(match_threshold=0.01)
    ).eval()
    result = cli.hunt(
        "Editor starts a helper that writes a note.",
        g,
        rows,
        embedder,
        model,
        CaptureBackend(["WRITE"]),
    )
    assert result["coverage"]["covered"] and any("2" in p for p in result["paths"])
    assert "2" not in result["communities"][0]["edge_scores"]
    assert observed["2"].source == "process:helper"
    assert observed["2"].source_name == "helper.exe"
    assert observed["2"].target_name == "/tmp/note"
    assert observed["3"].target_name == "192.0.2.1:443"
    assert observed["1"].source_name is None


@pytest.mark.parametrize(
    "termination,status",
    [("backend_error", 1), ("context_error", 1), ("no_match", 0), ("covered", 0)],
)
def test_cli_termination_status(monkeypatch, capsys, termination, status):
    monkeypatch.setattr(sys, "argv", ["attackweaver", "demo"])
    monkeypatch.setattr(cli, "run", lambda args: {"termination": termination})
    assert cli.main() == status
    assert json.loads(capsys.readouterr().out) == {"termination": termination}


def test_examples_and_missing_model(tmp_path):
    samples = [
        json.loads(line)
        for line in (ROOT / "data/examples/instructions.jsonl").read_text().splitlines()
    ]
    assert len(samples) == 6
    for sample in samples:
        prompt, target = training_text(sample, None)
        assert prompt.endswith("[Output]\n") and prompt + target == instruction_prompt(
            sample
        )
    with pytest.raises(FileNotFoundError):
        LocalBackend(tmp_path / "missing")


def test_text_instruction_answers():
    report = "Report: An editor writes a note."
    selection = {
        "instruction": "Select the supporting event.",
        "task": "step_selection",
        "input": report + "\nOptions:\nA. editor READ log\nB. editor WRITE note",
        "output": "B",
    }
    prefix, target = training_text(selection, None)
    assert target == "B"
    assert prefix.endswith("[Input]\n" + selection["input"] + "\n[Output]\n")
    with pytest.raises(ValueError, match="Unknown option"):
        training_text(dict(selection, output="C"), None)
    with pytest.raises(ValueError, match="distinct"):
        training_text(
            dict(selection, input=selection["input"] + "\nB. duplicate"), None
        )
    coverage = {
        "instruction": "Determine whether the report is covered.",
        "task": "coverage_determination",
        "input": report + "\nCandidate paths:\n1. editor WRITE note",
        "output": "False",
    }
    assert training_text(coverage, None)[1] == "false"
    assert training_text(dict(coverage, output="True"), None)[1] == "true"
    for bad in ("Yes", 1, ""):
        with pytest.raises(ValueError, match="boolean"):
            training_text(dict(coverage, output=bad), None)
    with pytest.raises(ValueError, match="boolean"):
        training_text(dict(coverage, input={"paths": []}), None)


def test_cdm_semantics_reach_simplification(tmp_path):
    from attackweaver.pipeline import (
        IdentifiedAuditEvent,
        build_grounded_graph,
        simplify_grounded_graph,
    )

    items = [
        (
            "FileObject",
            dict(uuid="f", baseObject={"properties": {"map": {"filename": "/f"}}}),
        )
    ]
    for i, arg in enumerate(("one", "one", "two")):
        items.append(("Subject", dict(uuid=f"p{i}", exec="/bin/worker", cmdLine={"string": arg}, cid=i)))
        items.append(
            (
                "Event",
                dict(
                    uuid=f"w{i}",
                    type="EVENT_WRITE",
                    subject={"UUID": f"p{i}"},
                    predicateObject={"UUID": "f"},
                    timestampNanos=i,
                    size={"long": 3},
                ),
            )
        )
    file = tmp_path / "cdm.json"
    file.write_text(
        "".join(json.dumps({"datum": {"cdm20." + k: v}}) + "\n" for k, v in items)
    )
    graph = build_grounded_graph(IdentifiedAuditEvent(**r) for r in normalize([file]))
    assert graph.event_attributes["w0"] == {"size": 3}
    simple, _ = simplify_grounded_graph(graph)
    assert sorted(simple.edge_event_ids) == [("w0", "w1"), ("w2",)]


def test_prepare_cleanup_on_late_failure(tmp_path):
    src = tmp_path / "input.jsonl"
    args = SimpleNamespace(
        command="prepare",
        inputs=[src],
        output=tmp_path / "events.jsonl",
        graph=tmp_path / "graph.json",
        limit=None,
        before=None,
        after=None,
        atlas_annotations=False,
        link_nodes=None,
    )
    row = dict(
        id="one", timestamp=1, actorID="p", objectID="f", object="FILE", action="READ"
    )
    src.write_text(
        json.dumps(row) + "\n" + json.dumps(dict(row, id="bad", timestamp="invalid"))
    )
    with pytest.raises(ValueError):
        cli.run(args)
    assert not args.output.exists() and not args.graph.exists()
    src.write_text(json.dumps(row))
    assert cli.run(args) == {"events": 1}
    content = args.output.read_bytes()
    args.graph = None
    with pytest.raises(FileExistsError):
        cli.run(args)
    assert args.output.read_bytes() == content


def test_optc_properties_and_lineage(tmp_path):
    from attackweaver.pipeline import (
        IdentifiedAuditEvent,
        build_grounded_graph,
        simplify_grounded_graph,
    )
    from attackweaver.partition import weighted_projection, PartitionConfig

    src = tmp_path / "events.json"
    events = []

    def add(actor, obj, kind, action, **props):
        n = len(events)
        events.append(
            dict(
                id=str(n),
                actorID=actor,
                objectID=obj,
                object=kind,
                action=action,
                timestamp=n,
                properties=props,
            )
        )

    add(
        "parent",
        "child",
        "PROCESS",
        "CREATE",
        parent_image_path="shell",
        image_path="app",
        command_line="app -v",
    )
    for p, image in [("parent", "shell"), ("child", "app")]:
        add(p, "file", "FILE", "READ", image_path=image, file_path="/f", size="2")
    src.write_text(json.dumps(events))

    def simplified():
        rows = list(normalize([src]))
        return simplify_grounded_graph(
            build_grounded_graph(IdentifiedAuditEvent(**r) for r in rows)
        )[0]

    assert [
        edge.weight
        for edge in weighted_projection(simplified().graph, PartitionConfig(seed=2026))
    ] == [2, 2, 2]
    add("child", "file", "FILE", "READ", image_path="app", file_path="/f", size="3")
    for i, ip in enumerate(["192.0.2.1", "192.0.2.2", "192.0.2.1"]):
        add(
            "child",
            f"flow{i}",
            "FLOW",
            "START",
            image_path="app",
            src_ip="192.0.2.3",
            src_port="50",
            dest_ip=ip,
            dest_port="80",
        )
    src.write_text(json.dumps(events))
    g = simplified()
    assert len({t.target for t in g.observed_triples if t.relation == "START"}) == 2
    assert not any({"2", "3"} <= set(ids) for ids in g.edge_event_ids)
    for k in ("THREAD", "FILE"):
        add("parent", k, k, "CREATE", image_path="shell")
    src.write_text(json.dumps(events))
    assert [e["relation"] for e in normalize([src])][-2:] == ["CREATE", "CREATE"]


def test_optc_open_carries_caller_image_and_missing_paths_are_distinct(tmp_path):
    src = tmp_path / "native.json"
    events = [
        dict(
            id="open",
            timestamp=1,
            actorID="caller",
            objectID="target",
            object="PROCESS",
            action="OPEN",
            properties={"image_path": "caller.exe", "parent_image_path": "caller.exe"},
        ),
        *[
            dict(
                id=name,
                timestamp=2,
                actorID="caller",
                objectID=name,
                object="FILE",
                action="READ",
            )
            for name in ("file1", "file2")
        ],
    ]
    src.write_text(json.dumps(events))
    opened, first, second = list(normalize([src]))
    assert opened["actor_attributes"]["image"] == "caller.exe"
    assert "image" not in opened["object_attributes"]
    assert first["object_attributes"] != second["object_attributes"]


@pytest.mark.parametrize(
    "case,expected",
    [
        ("unchanged", 1),
        ("renamed", 2),
        ("different_process", 2),
    ],
)
def test_optc_simplification_preserves_distinct_writes(tmp_path, case, expected):
    from attackweaver.pipeline import (
        IdentifiedAuditEvent,
        build_grounded_graph,
        simplify_grounded_graph,
    )

    events = [
        dict(
            id=str(i),
            timestamp=i + 1,
            object="FILE",
            action="WRITE",
            actorID=f"p{i}" if case == "different_process" else "p",
            objectID="f",
            properties=dict(
                image_path="/bin/sh",
                file_path="/new" if i and case == "renamed" else "/old",
            ),
        )
        for i in range(2)
    ]
    source = tmp_path / "writes.json"
    source.write_text(json.dumps(events))
    evidence = build_grounded_graph(
        IdentifiedAuditEvent(**r) for r in normalize([source])
    )
    simplified, _ = simplify_grounded_graph(evidence)
    assert len(simplified.graph.edges) == expected
    assert len(simplified.graph.nodes) == (3 if case == "different_process" else 2)
    assert set(simplified.event_to_edge_index) == {"0", "1"}
