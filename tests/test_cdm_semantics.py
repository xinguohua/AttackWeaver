"""CDM event fields supplement declarations only for the current operand."""

import json

import pytest

from attackweaver.cli import add_training_aliases
from attackweaver.embedding import semantic_id
from attackweaver.ingest import normalize
from attackweaver.pairs import graph_from_events, write_shards
from attackweaver.pipeline import (
    IdentifiedAuditEvent,
    build_grounded_graph,
    simplify_grounded_graph,
)


def event(uid, target, path, action="OPEN", time=1, **fields):
    return "Event", {
        "uuid": uid,
        "type": "EVENT_" + action,
        "timestampNanos": time,
        "subject": {"UUID": "actor"},
        "predicateObject": {"UUID": target} if target else None,
        "predicateObjectPath": {"string": path} if path else None,
        **fields,
    }


def source(tmp_path, version, *items):
    path = tmp_path / "events.json"
    path.write_text(
        "".join(
            json.dumps({"datum": {f"cdm{version}.{kind}": data}}) + "\n"
            for kind, data in items
        )
    )
    return path


@pytest.mark.parametrize("second, expected_nodes", [("/two/log", 3), ("/one/log", 2)])
def test_open_uses_event_paths_and_actor_executable(tmp_path, second, expected_nodes):
    path = source(
        tmp_path,
        18,
        ("FileObject", {"uuid": "a"}),
        ("FileObject", {"uuid": "b"}),
        event("one", "a", "/one/log", properties={"map": {"exec": "shell"}}),
        event("two", "b", second, properties={"map": {"exec": "reader"}}),
        ("Subject", {"uuid": "actor", "cmdLine": {"string": "shell -c reader"}}),
    )
    a, b = normalize([path])
    assert a["object_attributes"] == {"filePath": "/one/log"}
    assert b["object_attributes"] == {"filePath": second}
    assert a["actor_attributes"] == {"cmdLine": "shell -c reader", "exec": "shell"}
    assert b["actor_attributes"] == {"cmdLine": "shell -c reader", "exec": "reader"}
    graph = build_grounded_graph(IdentifiedAuditEvent(**row) for row in (a, b))
    simple, _ = simplify_grounded_graph(graph)
    assert len(simple.graph.nodes) == expected_nodes


def test_execute_uses_each_operand_path_and_direction(tmp_path):
    path = source(
        tmp_path,
        20,
        event(
            "run",
            "program",
            "/bin/tool",
            "EXECUTE",
            predicateObject2={"UUID": "loader"},
            predicateObject2Path={"string": "/lib/loader"},
            properties={"map": {"exec": "shell"}},
        ),
        event(
            "only",
            None,
            "/unused",
            "EXECUTE",
            predicateObject2={"UUID": "other"},
            predicateObject2Path="/lib/other",
        ),
    )
    rows = list(normalize([path]))
    assert all(r["object_type"] == "file" for r in rows)
    assert [r["object_attributes"]["filePath"] for r in rows] == [
        "/bin/tool",
        "/lib/loader",
        "/lib/other",
    ]
    assert rows[0]["actor_attributes"] == {"exec": "shell"}
    assert rows[1]["actor_attributes"] == rows[0]["actor_attributes"]
    assert graph_from_events(rows)["edges"] == [
        ["program", "EXECUTE", "actor", 1, "run"],
        ["loader", "EXECUTE", "actor", 1, "run:2"],
        ["other", "EXECUTE", "actor", 1, "only:2"],
    ]


def test_declarations_take_precedence_over_event_hints(tmp_path):
    path = source(
        tmp_path,
        20,
        event("open", "f", "/fallback", properties={"map": {"exec": "fallback"}}),
        event("exec", "ipc", "/bin/tool", "EXECUTE"),
        event("read", "unix", "/tmp/socket", "READ"),
        event("map", "mem", "/mapped", "MMAP"),
        ("Subject", {"uuid": "actor", "path": "/bin/declared"}),
        ("FileObject", {"uuid": "f", "filename": "/declared"}),
        ("SrcSinkObject", {"uuid": "ipc", "type": "SRCSINK_IPC"}),
        ("FileObject", {"uuid": "unix", "type": "FILE_OBJECT_UNIX_SOCKET"}),
        ("MemoryObject", {"uuid": "mem"}),
    )
    opened, ipc, unix, memory = normalize([path])
    assert opened["actor_attributes"] == {"path": "/bin/declared"}
    assert opened["object_attributes"] == {"filename": "/declared"}
    assert ipc["object_type"] == unix["object_type"] == "socket"
    assert memory["object_type"] == "other"
    assert all("object_attributes" not in r for r in (ipc, unix, memory))


def test_ambiguous_or_partial_paths_do_not_imply_file(tmp_path):
    path = source(
        tmp_path,
        20,
        event("write", "s1", "/dev/socket/logdw", "WRITE"),
        event("open", "s2", "/dev/socket/netd"),
        event("connect", "s3", "/run/service", "CONNECT"),
        event("relative", "f", "bin/tool", "EXECUTE"),
        event("unknown", "g", "<unknown>"),
    )
    rows = list(normalize([path]))
    assert all(r["object_type"] == "other" for r in rows)
    assert rows[0]["object_attributes"] == {"path": "/dev/socket/logdw"}
    assert all("object_attributes" not in r for r in rows[-2:])


@pytest.mark.parametrize("declared", [True, False])
def test_event_fallbacks_do_not_leak_between_windows(tmp_path, declared):
    items = [("FileObject", {"uuid": "f"})] if declared else []
    path = source(
        tmp_path,
        20,
        *items,
        event("before", "f", "/old", time=1, properties={"map": {"exec": "old"}}),
        event("middle", "f", None, time=2),
        event("after", "f", "/new", time=3, properties={"map": {"exec": "new"}}),
    )
    first, middle, last = normalize([path])
    assert first["object_type"] == last["object_type"] == "file"
    assert first["object_attributes"] == {"filePath": "/old"}
    assert last["object_attributes"] == {"filePath": "/new"}
    assert middle["object_type"] == ("file" if declared else "other")
    assert "actor_attributes" not in middle and "object_attributes" not in middle
    assert list(normalize([path], after=2, before=3)) == [middle]


def test_window_reconciles_unknown_operands_and_excludes_conflicting_aliases(tmp_path):
    path = source(
        tmp_path,
        20,
        event("read", "a", "/first", "READ", time=1),
        event("open", "a", "/second", time=2),
        event("other", "b", "/second", time=3),
        event("later", "b", "/validation", time=4),
    )
    rows = list(normalize([path]))
    training = rows[:3]
    for order in (training, reversed(training)):
        graph = build_grounded_graph(IdentifiedAuditEvent(**r) for r in order)
        assert graph.observed_by_id["read"].source == "file:a"
        assert graph.node_attributes["file:a"] == {"unresolved": "file:a"}
        assert len(simplify_grounded_graph(graph)[0].graph.nodes) == 3
    shards = write_shards(tmp_path, "train", [graph_from_events(training)])
    split = {"start": 1, "end": 3, "graphs": shards}
    index = {"splits": {"train": split}}
    add_training_aliases(index, tmp_path, rows)
    assert split["entity_aliases"] == {
        "file:b": semantic_id("file", {"filePath": "/second"})
    }


def test_unknown_files_in_distinct_namespaces_are_not_retyped_or_merged():
    events = [
        IdentifiedAuditEvent(
            "known", "p", "process", "a", "file", "OPEN",
            namespace="one", object_attributes={"filePath": "/tmp/file"},
        ),
        IdentifiedAuditEvent("x", "p", "process", "a", "other", "OPEN", namespace="two"),
        IdentifiedAuditEvent("y", "p", "process", "b", "other", "OPEN", namespace="two"),
    ]
    graph, _ = simplify_grounded_graph(build_grounded_graph(events))
    assert {t.target for t in graph.observed_triples} == {
        "one:file:a", "two:other:a", "two:other:b"
    }
