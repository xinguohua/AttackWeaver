"""Source event identities for report-based provenance analysis."""

import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile, BadZipFile

from .ingest import cdm_objects, first_event, nanos, records, unwrap

ATLAS_REVISION = "e46096d1947e4f059e73a0ac2b9a9707812fd4bc"


def _file_access(fields):
    """Resolve the process and file for a Windows object-access record."""
    if len(fields) != 20 or not fields[17].startswith("file_"):
        return "", "", ""
    pid, image, path = fields[3], fields[5], fields[18]
    if not pid or not image or image == "-" or not path:
        return "", "", ""
    actor = hashlib.sha256(f"{pid}:{image}".encode()).hexdigest()
    obj = hashlib.sha256(path.encode()).hexdigest()
    return actor, obj, fields[17]


def atlas_events(archive):
    """Read ground-truth event markers from the ATLAS host traces."""
    try:
        with ZipFile(archive) as z:
            members = {}
            for name in sorted(z.namelist()):
                if not re.search(r"/output/eval_seq_.*\.dot\.txt\.json$", name):
                    continue
                host = re.search(r"_(h\d+)\.dot\.txt\.json$", name)
                host = host[1] if host else "h1"
                directory = re.search(r"/(h\d+)/output/", name)
                if directory and directory[1] != host:
                    continue
                if host in members:
                    if z.getinfo(name).CRC != z.getinfo(members[host]).CRC:
                        raise ValueError(f"Conflicting ATLAS traces for {host}")
                    continue
                members[host] = name
            if not members:
                raise ValueError("Missing ATLAS host traces")
            for host, name in members.items():
                with z.open(name) as stream:
                    payload = json.load(stream)
                if len(payload) != 8 or not isinstance(payload[6], list):
                    raise ValueError("Invalid ATLAS event array")
                for row, line in enumerate(payload[6], 1):
                    fields = line.strip().split(",")
                    mark = fields[-1][-4:]
                    if not re.fullmatch(r"-L[ABD][+-]", mark):
                        raise ValueError(
                            f"Invalid ATLAS source marker at {name} row {row}"
                        )
                    process, file_id, access = _file_access(fields)
                    yield dict(
                        process_id=process,
                        file_id=file_id,
                        access=access,
                        host=host,
                        member=name,
                        row=row,
                        clock_seconds=int(fields[0]),
                        marker=mark,
                        record_sha256=hashlib.sha256(line.encode()).hexdigest(),
                    )
    except BadZipFile as exc:
        raise ValueError("Invalid ATLAS archive") from exc


def linked_events(paths, nodes):
    """Link listed endpoints using the same event IDs as the graph reader."""
    seen = {}
    for path in paths:
        name = Path(path).name
        atlas = name in ("security_events.txt", "security_events.txt.gz")
        for i, row in enumerate(records(path), 1):
            if "datum" in row:
                key, e = next(iter(row["datum"].items()))
                if not key.endswith(".Event"):
                    continue
                a = unwrap(e.get("subject"))
                objects = cdm_objects(row, e)
                uid = e.get("uuid")
                t, relation = e.get("timestampNanos"), e.get("type")
            else:
                a = row.get("actorID", row.get("actor_id"))
                objects = (row.get("objectID", row.get("object_id")),)
                uid = row.get("event_id", row.get("id"))
                t = row.get("timestamp", row.get("timestamp_ns"))
                relation = row.get("action") or row.get("relation")
            if (
                not a
                or str(a) not in nodes
                or uid in (None, "")
                or t is None
                or not relation
            ):
                continue
            for index, obj in enumerate(objects):
                if not obj or str(obj) not in nodes or str(a) == str(obj):
                    continue
                event_id = str(uid) + (":2" if index else "")
                if not first_event(seen, event_id, row):
                    continue
                # ATLAS records are reordered chronologically by the reader.
                source_row = int(event_id.rsplit(":", 1)[1]) if atlas else i
                yield dict(
                    event_id=event_id,
                    actor_id=str(a),
                    relation=relation,
                    object_id=str(obj),
                    timestamp_ns=nanos(t),
                    file=name,
                    row=source_row,
                )


def export_annotations(inputs, output, node_file=None):
    if node_file:
        with Path(node_file).open() as source:
            nodes = {r["node_id"] for r in csv.DictReader(source)}
        rows = linked_events(inputs, nodes)
    else:
        if len(inputs) != 1:
            raise ValueError("Expected one ATLAS scenario archive")
        rows = (e for e in atlas_events(inputs[0]) if e["marker"].endswith("+"))
    first = next(rows, None)
    if first is None:
        raise ValueError("No matching source events")
    opener = gzip.open if output.suffix == ".gz" else open
    stream = opener(output, "xt", newline="")
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
            writer.writeheader()
            writer.writerow(first)
            count = 1
            for row in rows:
                writer.writerow(row)
                count += 1
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return {"events": count}
