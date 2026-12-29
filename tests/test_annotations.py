import csv
import gzip
import json
from zipfile import ZipFile

import pytest

from attackweaver.annotations import export_annotations, linked_events
from attackweaver.ingest import normalize, records


def make_archive(path, lines):
    with ZipFile(path, "w") as z:
        for host, events in [("h1", lines), ("h2", ["4,copy-LD+"])]:
            z.writestr(
                f"M4/{host}/output/eval_seq_log_h1.dot.txt.json",
                json.dumps([None] * 6 + [events, None]),
            )


def test_host_markers(tmp_path):
    archive = tmp_path / "events.zip"
    output = tmp_path / "markers.csv.gz"
    make_archive(archive, ["1,row-LA-", "2,row-LB+"])
    assert export_annotations([archive], output) == {"events": 1}
    with gzip.open(output, "rt") as stream:
        (row,) = csv.DictReader(stream)
    assert (row["row"], row["marker"], row["host"]) == ("2", "-LB+", "h1")
    with pytest.raises(FileExistsError):
        export_annotations([archive], output)
    assert output.exists()


@pytest.mark.parametrize("events", [[], ["1,row-LA+", "2,invalid"]])
def test_invalid_or_empty_export(tmp_path, events):
    archive = tmp_path / "events.zip"
    output = tmp_path / "out.csv"
    make_archive(archive, events)
    with pytest.raises(ValueError):
        export_annotations([archive], output)
    assert not output.exists()


def test_links_require_both_endpoints(tmp_path):
    source = tmp_path / "events.csv"
    nodes = tmp_path / "nodes.csv"
    output = tmp_path / "links.csv"
    source.write_text(
        "id,timestamp,actorID,objectID,action\n1,3,a,b,READ\n2,4,a,c,WRITE\n"
    )
    nodes.write_text("node_id\na\nb\n")
    assert export_annotations([source, source], output, nodes) == {"events": 1}
    with output.open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["event_id"] == "1"


@pytest.mark.parametrize("schema", ["cdm18", "cdm20"])
def test_accept_links_keep_object_position_and_source_row(tmp_path, schema):
    source = tmp_path / "events.json.1"
    event = dict(
        uuid="ev",
        type="EVENT_ACCEPT",
        timestampNanos=42,
        subject={"UUID": "server"},
        predicateObject={"UUID": "listener"},
        predicateObject2={"UUID": "client"},
    )
    rows = [
        {"datum": {f"{schema}.Subject": {"uuid": "server"}}},
        {"datum": {f"{schema}.Event": event}},
        {"datum": {f"{schema}.Event": dict(event, uuid="ev2", predicateObject=None)}},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    nodes = {"server", "listener", "client"}
    links = list(linked_events([source, source], nodes))
    assert [(r["event_id"], r["object_id"], r["row"]) for r in links] == [
        ("ev", "listener", 2),
        ("ev:2", "client", 2),
        ("ev2:2", "client", 3),
    ]
    assert [r["event_id"] for r in links] == [
        r["event_id"] for r in normalize([source])
    ]
    assert list(linked_events([source], nodes - {"listener"})) == links[1:]
    assert all(
        r["relation"] == "EVENT_ACCEPT" and r["file"] == source.name for r in links
    )


def test_links_accept_normalized_fields_and_numeric_zero_id(tmp_path):
    source = tmp_path / "events.json"
    event = dict(actor_id="p", object_id="f", event_id=0, relation="READ", timestamp=0)
    source.write_text(json.dumps([dict(event, actor_id="f"), event]))
    (row,) = linked_events([source], {"p", "f"})
    assert (row["event_id"], row["timestamp_ns"], row["row"]) == ("0", 0, 2)
    replay = tmp_path / "links.jsonl"
    replay.write_text(json.dumps(row))
    assert next(linked_events([replay], {"p", "f"}))["timestamp_ns"] == 0


def test_links_preserve_atlas_source_record_numbers(tmp_path):
    source = tmp_path / "S1" / "logs" / "security_events.txt"
    source.parent.mkdir(parents=True)
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["header"])
        for second in (2, 1):
            writer.writerow(
                [
                    "Audit Success",
                    f"11/5/2018 8:30:0{second} PM",
                    "",
                    4663,
                    "",
                    "Process ID: 0x660\nProcess Name: reader.exe\nObject Type: File\n"
                    "Object Name: note.txt\nAccesses: ReadData",
                ]
            )
    first = next(records(source))
    links = linked_events([source], {first["actor_id"], first["object_id"]})
    assert [(r["event_id"], r["row"]) for r in links] == [
        ("S1-h1:3", 3),
        ("S1-h1:2", 2),
    ]


def test_atlas_file_access(tmp_path):
    import hashlib

    archive = tmp_path / "events.zip"
    output = tmp_path / "markers.csv"
    fields = [""] * 20
    fields[0], fields[3], fields[5] = "42", "125", "editor.exe"
    fields[17:] = ["file_readdata_(or_listdirectory)", "c:/note.txt", "-LA+"]
    make_archive(archive, [",".join(fields)])
    export_annotations([archive], output)
    with output.open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["access"] == fields[17]
    assert row["file_id"] == hashlib.sha256(b"c:/note.txt").hexdigest()
    assert row["process_id"] == hashlib.sha256(b"125:editor.exe").hexdigest()


def test_theia_absent_second_operand_only(tmp_path):
    source = tmp_path / "events.json"
    zero = "00000000-0000-0000-0000-000000000000"
    event = dict(
        uuid="ev",
        type="EVENT_READ",
        timestampNanos=42,
        subject={"UUID": "server"},
        predicateObject={"UUID": "file"},
        predicateObject2={"UUID": zero},
    )
    events = [
        event,
        dict(
            event,
            uuid="real",
            predicateObject=None,
            predicateObject2={"UUID": "client"},
        ),
        dict(event, uuid="kernel", subject={"UUID": zero}),
    ]
    source.write_text(
        "".join(
            json.dumps(dict(source="SOURCE_LINUX_THEIA", datum={"cdm20.Event": e}))
            + "\n"
            for e in events
        )
    )
    for rows in (
        normalize([source]),
        linked_events([source], {"file", "server", "client", zero}),
    ):
        assert [(r["event_id"], r["object_id"]) for r in rows] == [
            ("ev", "file"),
            ("real:2", "client"),
            ("kernel", "file"),
        ]


def test_cross_file_conflicting_uuid(tmp_path):
    files = [tmp_path / name for name in ("a.json", "b.json")]
    for i, path in enumerate(files):
        path.write_text(
            json.dumps(
                dict(
                    event_id="same",
                    actor_id="a",
                    object_id="b",
                    relation="OPEN",
                    timestamp=i,
                )
            )
        )
    assert len(list(normalize([files[0]] * 2))) == 1
    for rows in (normalize(files), linked_events(files, {"a", "b"})):
        with pytest.raises(ValueError, match="Conflicting records for event ID same"):
            list(rows)
