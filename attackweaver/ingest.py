"""Streaming audit readers. Canonical events use integer Unix nanoseconds."""

import csv
import gzip
import codecs
import hashlib
import json
import re
import tarfile
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from .graph import (
    canonical_entity_type,
    canonical_relation,
    default_relation_directions,
)

DIRECTIONS = default_relation_directions()

# READ, WRITE and CLOSE can refer to sockets even with an absolute pathname.
_CDM_FILE_OPERATIONS = {
    "CHMOD",
    "EXEC",
    "EXECUTE",
    "LINK",
    "LOAD",
    "MMAP",
    "OPEN",
    "PREAD",
    "PWRITE",
    "RENAME",
    "TRUNCATE",
    "UNLINK",
}


def json_records(stream):
    """Read JSONL or a top-level array without materializing a multi-GB array."""
    first = stream.read(1)
    while first.isspace():
        first = stream.read(1)
    if not first:
        return
    if first != "[":
        yield json.loads(first + stream.readline())
        for line in stream:
            if line.strip():
                yield json.loads(line)
        return
    decoder = json.JSONDecoder()
    buf, eof, sep = "", False, False
    while True:
        buf = buf.lstrip()
        if buf.startswith("]"):
            if buf[1:].strip() or any(
                b.strip() for b in iter(lambda: stream.read(65536), "")
            ):
                raise ValueError("trailing data after event array")
            return
        if buf:
            try:
                if sep and buf[0] != ",":
                    raise ValueError("expected array separator")
                obj, end = decoder.raw_decode(
                    buf, len(buf) - len(buf[1:].lstrip()) if sep else 0
                )
                if not isinstance(obj, dict):
                    raise ValueError("expected an event object")
                yield obj
                buf, sep = buf[end:], True
                continue
            except json.JSONDecodeError:
                if eof:
                    raise
        if eof or len(buf) > 16 * 1024**2:
            raise ValueError("incomplete or oversized event")
        chunk = stream.read(65536)
        buf += chunk
        eof = not chunk


def records(path):
    path = Path(path)
    if path.name.startswith("._") or not path.stat().st_size:
        return
    if path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, "r|gz") as archive:
            for item in archive:
                name = Path(item.name).name
                if item.isfile() and not name.startswith("._") and ".json" in name:
                    with archive.extractfile(item) as stream:
                        with codecs.getreader("utf-8-sig")(stream) as text:
                            yield from json_records(text)
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        if path.name in ("security_events.txt", "security_events.txt.gz"):
            folder = path.resolve().parents[1]
            host = (
                folder.parent.name + "-" + folder.name
                if re.fullmatch(r"h\d+", folder.name)
                else folder.name + "-h1"
            )
            yield from atlas_records(stream, host)
        elif ".csv" in path.suffixes:
            yield from csv.DictReader(stream)
        elif ".dot" in path.suffixes:
            yield from dot_records(stream)
        else:
            yield from json_records(stream)


def dot_records(stream):
    """ATLAS directed DOT, one node or edge statement per line."""
    kinds = {}
    for n, line in enumerate(stream, 1):
        if "[" not in line:
            continue
        head, attrs = line.split("[", 1)
        fields = dict(re.findall(r'(\w+)\s*=\s*"?([^",\]]+)', attrs))
        ids = [x.strip(' "\t') for x in head.split("->")]
        if len(ids) == 1:
            kinds[ids[0]] = fields.get(
                "type",
                {"box": "process", "ellipse": "file", "diamond": "socket"}.get(
                    fields.get("shape"), "other"
                ),
            )
            continue
        a, b = ids
        relation = fields.get(
            "relation", fields.get("type", fields.get("label", ""))
        ).strip()
        if "type" in fields:
            # ATLAS encodes dependencies from effect to cause.
            relation = {"executed": "execute", "sock_send": "send"}.get(
                relation, relation
            )
            if relation.upper() in {
                "FORK",
                "CONNECT",
                "BIND",
                "WRITE",
                "DELETE",
                "SEND",
            }:
                a, b = b, a
        yield dict(
            id=fields.get("id", str(n)),
            actor_id=a,
            object_id=b,
            actor_type=kinds.get(a, "other"),
            object_type=kinds.get(b, "other"),
            relation=relation,
            timestamp=fields.get("timestamp", fields.get("time")),
        )


def nanos(t):
    if isinstance(t, str) and not t.isdigit():
        fraction = re.search(r"\.(\d+)(?=[+-]|Z|$)", t)
        submicro = int(fraction[1][:9].ljust(9, "0")[6:]) if fraction else 0
        t = re.sub(r"\.(\d+)(?=[+-]|Z|$)", lambda m: "." + m[1][:6].ljust(6, "0"), t)
        dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
        if not dt.tzinfo:
            raise ValueError("time zone required")
        delta = dt.astimezone(timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return (
            (delta.days * 86400 + delta.seconds) * 10**9
            + delta.microseconds * 1000
            + submicro
        )
    return int(t)


def unwrap(value):
    return next(iter(value.values())) if isinstance(value, dict) else value


def cdm_objects(row, event):
    """Keep object positions stable for the :2 suffix, including a missing first object."""
    first = unwrap(event.get("predicateObject"))
    second = unwrap(event.get("predicateObject2"))
    # Theia uses the zero UUID for an absent second operand. It can also
    # identify PID 0 in other roles, so never drop it globally.
    if (
        row.get("source") == "SOURCE_LINUX_THEIA"
        and second == "00000000-0000-0000-0000-000000000000"
    ):
        second = None
    return first, second


def first_event(seen, event_id, row):
    """Ignore transport notes, but reject conflicting records sharing an ID."""
    if "note" in row:
        row = {key: value for key, value in row.items() if key != "note"}
    digest = hashlib.sha256(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    ).digest()
    if event_id not in seen:
        seen[event_id] = digest
        return True
    if seen[event_id] != digest:
        raise ValueError(f"Conflicting records for event ID {event_id}")
    return False


def _cdm_attributes(item, kind):
    """Collect semantic fields, excluding per-instance PIDs and start times."""
    base = item.get("baseObject") or {}
    props = base.get("properties") or item.get("properties") or {}
    props = props.get("map", props)
    keys = {
        "Subject": ("cmdLine", "path", "exec", "exe", "image", "name", "args"),
        "FileObject": ("filename", "path", "filePath"),
        "NetFlowObject": (
            "localAddress",
            "localPort",
            "remoteAddress",
            "remotePort",
            "ipProtocol",
        ),
        "Event": (
            "size",
            "offset",
            "flags",
            "mode",
            "protection",
            "parameters",
            "names",
        ),
    }.get(kind, ())
    fields = {}
    for key in keys:
        value = item.get(key)
        if value is None:
            value = props.get(key)
        if isinstance(value, dict) and len(value) == 1:
            value = unwrap(value)
        if value is not None and value != "":
            fields[key] = value
    return fields


def _cdm_text(value):
    if isinstance(value, dict):
        value = value.get("string")
    if isinstance(value, str) and value.strip() and value != "<unknown>":
        return value
    return None


def _cdm_actor_attributes(event, kind, attributes):
    if kind != "process" or any(
        k in attributes for k in ("name", "image", "exe", "exec", "path")
    ):
        return attributes
    props = event.get("properties") or {}
    executable = _cdm_text(props.get("map", props).get("exec"))
    return {**attributes, "exec": executable} if executable else attributes


def _cdm_object(event, position, relation, declared, attributes):
    """Resolve one operand without changing declarations or other events."""
    field = "predicateObject2Path" if position else "predicateObjectPath"
    path = _cdm_text(event.get(field))
    if not path or not path.startswith("/"):
        return declared or "other", attributes
    if declared is None:
        if relation not in _CDM_FILE_OPERATIONS or path.startswith("/dev/socket/"):
            return "other", {"path": path}
        declared = "file"
    if declared == "file" and not attributes:
        attributes = {"filePath": path}
    return declared, attributes


def _optc_attributes(row):
    """Map native OpTC fields according to their actor, object or event role."""
    props = row.get("properties") or {}
    kind = row["object"].upper()

    def fields(**mapping):
        return {
            key: props[src]
            for key, src in mapping.items()
            if props.get(src) not in (None, "")
        }

    # PROCESS OPEN describes the caller, whereas CREATE describes the child.
    child = kind == "PROCESS" and row.get("action") == "CREATE"
    actor = fields(image="parent_image_path" if child else "image_path")
    if child:
        obj = fields(image="image_path", cmdLine="command_line")
    elif kind == "FLOW":
        local, remote = (
            ("dest", "src")
            if str(props.get("direction")).lower() == "inbound"
            else ("src", "dest")
        )
        obj = fields(
            localAddress=local + "_ip",
            localPort=local + "_port",
            remoteAddress=remote + "_ip",
            remotePort=remote + "_port",
            ipProtocol="l4protocol",
        )
        if not all(
            k in obj
            for k in ("remoteAddress", "localAddress", "remotePort", "localPort")
        ):
            obj["unresolved"] = row["objectID"]
    elif kind == "FILE":
        obj = fields(filePath="file_path")
    elif kind == "MODULE":
        obj = fields(filePath="module_path")
    else:
        obj = {}
    # Unresolved objects must not become interchangeable through empty attributes.
    if not obj:
        obj = {"unresolved": row["objectID"]}
    if not actor:
        actor = {"unresolved": row["actorID"]}
    event = {
        key: value
        for key, value in props.items()
        if key
        not in {
            "acuity_level",
            "image_path",
            "parent_image_path",
            "file_path",
            "command_line",
            "module_path",
        }
    }
    return dict(actor_attributes=actor, object_attributes=obj, event_attributes=event)


def optc_source(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    if (
        sha.hexdigest()
        == "10f39600a32f0937453b57314eac3ccbf134ee044ee12aa19e7c1858d004ebf0"
    ):
        return (
            "https://huggingface.co/datasets/equalNull/testing-optc-sep23/resolve/"
            "4491201fa95adb3ec12f6ee84c5a6c0f9688e792/data_flush/"
            "AIA-201-225.ecar-2019-09-23-sysclient0201.parquet"
        )
    return Path(path).name


def _optc_parquet(path, after, before):
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError("OpTC Parquet requires attackweaver[optc]") from exc
    fields = {
        "action",
        "actorID",
        "hostname",
        "id",
        "object",
        "objectID",
        "pid",
        "ppid",
        "principal",
        "tid",
        "timestamp",
    }
    bounds = [
        after if after is not None else -(2**63),
        before if before is not None else 2**63 - 1,
    ]
    try:
        with duckdb.connect() as db:
            rows = db.execute(
                "SELECT * FROM read_parquet(?) "
                "WHERE epoch_ns(CAST(timestamp AS TIMESTAMPTZ)) >= ? "
                "AND epoch_ns(CAST(timestamp AS TIMESTAMPTZ)) < ? "
                "ORDER BY CAST(timestamp AS TIMESTAMPTZ), id",
                [str(Path(path).resolve(strict=True)), *bounds],
            )
            names = [c[0] for c in rows.description]
            if not {"action", "actorID", "id", "object", "objectID"} <= set(names):
                raise ValueError("Missing OpTC event columns")
            while batch := rows.fetchmany(2048):
                for row in batch:
                    event = {"properties": {}}
                    for k, value in zip(names, row):
                        if value is None:
                            continue
                        if k in fields:
                            event[k] = (
                                str(value) if k.endswith("ID") or k == "id" else value
                            )
                        else:
                            event["properties"][k] = str(value)
                    yield event
    except duckdb.Error as exc:
        raise ValueError(str(exc)) from exc


def normalize(paths, limit=None, before=None, after=None):
    """Resolve CDM references across files before converting directed events."""
    paths = tuple(paths)
    types = {}
    semantic = {}

    def raw(*, index_only=False):
        for path in paths:
            if Path(path).suffix.lower() == ".parquet":
                if not index_only:
                    yield from islice(_optc_parquet(path, after, before), limit)
                continue
            if index_only and Path(path).name in (
                "security_events.txt",
                "security_events.txt.gz",
            ):
                continue
            yield from islice(records(path), limit)

    for row in raw(index_only=True):
        if "datum" not in row:
            continue
        key, item = next(iter(row["datum"].items()))
        kind = key.rsplit(".", 1)[-1]
        if kind != "Event" and item.get("uuid"):
            typ = {
                "FileObject": "file",
                "Subject": "process",
                "NetFlowObject": "socket",
            }.get(kind, kind)
            if kind in ("SrcSinkObject", "IpcObject") or (
                kind == "FileObject" and item.get("type") == "FILE_OBJECT_UNIX_SOCKET"
            ):
                typ = item.get("type", kind)
            types[item["uuid"]] = canonical_entity_type(typ).value
            values = _cdm_attributes(item, kind)
            if values:
                semantic[item["uuid"]] = values
    seen = {}
    for row in raw():
        if "datum" in row:
            key, e = next(iter(row["datum"].items()))
            if not key.endswith(".Event"):
                continue
            a = unwrap(e.get("subject"))
            objects = cdm_objects(row, e)
            rel = canonical_relation(e["type"])
            t, uid = e["timestampNanos"], e["uuid"]
            at = types.get(a, "process")
        else:
            a = row.get("actorID", row.get("actor_id"))
            objects = [row.get("objectID", row.get("object_id"))]
            if not (row.get("action") or row.get("relation")):
                continue
            rel = canonical_relation(row.get("action") or row["relation"])
            if rel == "CREATE" and row.get("object") == "PROCESS" and "actorID" in row:
                rel = "SPAWN"
            t, uid = row.get("timestamp"), row.get("event_id", row.get("id"))
            at = canonical_entity_type(row.get("actor_type", "process")).value
            bt = canonical_entity_type(
                row.get("object_type", row.get("object", "other"))
            ).value
        if not a or uid is None or str(uid) == "" or t is None or rel not in DIRECTIONS:
            continue
        t = nanos(t)
        if (before is not None and t >= before) or (after is not None and t < after):
            continue
        for i, b in enumerate(objects):
            if not b or a == b:
                continue
            eid = str(uid) + (":2" if i else "")
            if not first_event(seen, eid, row):
                continue
            if "datum" in row:
                # Fallbacks belong only to this event. A UUID can recur with a
                # different path or executable in a different time window.
                bt, obj = _cdm_object(e, i, rel, types.get(b), semantic.get(b, {}))
                extra = {
                    "actor_attributes": _cdm_actor_attributes(
                        e, at, semantic.get(a, {})
                    ),
                    "object_attributes": obj,
                    "event_attributes": _cdm_attributes(e, "Event"),
                }
            elif (
                "actorID" in row
                and "objectID" in row
                and isinstance(row.get("object"), str)
                and ("properties" in row or row["object"].isupper())
                and not any(
                    k in row
                    for k in (
                        "actor_attributes",
                        "object_attributes",
                        "event_attributes",
                    )
                )
            ):
                extra = _optc_attributes(row)
            else:
                extra = {
                    k: row.get(k)
                    for k in (
                        "actor_attributes",
                        "object_attributes",
                        "event_attributes",
                    )
                }
            yield dict(
                **{k: v for k, v in extra.items() if v},
                event_id=eid,
                actor_id=str(a),
                actor_type=at,
                object_id=str(b),
                object_type=types.get(b, bt),
                relation=rel,
                timestamp=t,
            )


def _atlas_pid(value):
    """Normalize the hex audit fields and decimal WFP process IDs."""
    if not value or value == "-":
        return None
    return int(value, 16 if value.lower().startswith("0x") else 10)


def _atlas_path(value):
    return value.replace("\\", "/").lower()


def _atlas_image(path):
    # WFP records device paths, whereas process creation uses drive letters.
    return re.sub(
        r"^(?:[a-z]:|/device/harddiskvolume[0-9]+)(?=/)", "", _atlas_path(path)
    )


def _atlas_rows(stream):
    """Keep only the fields needed for chronological process resolution."""
    from functools import lru_cache

    @lru_cache(maxsize=4096)
    def timestamp(raw):
        dt = datetime.strptime(raw, "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=timezone.utc)
        return int(dt.timestamp()) * 10**9

    for n, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
        if len(row) < 6 or row[3] not in ("4608", "4663", "4688", "4689", "5156"):
            continue
        fields = {
            k.strip(): v.strip()
            for k, _, v in (
                line.partition(":") for line in row[5].splitlines() if ":" in line
            )
        }
        pid = _atlas_pid(fields.get("Process ID"))
        image = fields.get("Process Name", "")
        if row[3] == "4608":
            yield timestamp(row[1]), n, "BOOT", None, "", None, ""
            continue
        if row[3] == "4689":
            yield timestamp(row[1]), n, "EXIT", pid, image, None, ""
            continue
        if row[3] == "4663":
            if fields.get("Object Type") != "File":
                continue
            obj = _atlas_path(fields.get("Object Name", ""))
            access = fields.get("Accesses", "")
            rel = next(
                (
                    r
                    for prefix, r in [
                        ("ReadData", "READ"),
                        ("WriteData", "WRITE"),
                        ("AppendData", "WRITE"),
                        ("Execute", "EXECUTE"),
                        ("DELETE", "DELETE"),
                    ]
                    if access.startswith(prefix)
                ),
                None,
            )
            kind = "file"
        elif row[3] == "4688":
            pid = _atlas_pid(fields.get("Creator Process ID"))
            image = fields.get("Creator Process Name", "")
            obj = _atlas_pid(fields.get("New Process ID"))
            if obj is not None:
                yield timestamp(row[1]), n, "SPAWN", pid, image, obj, fields.get(
                    "New Process Name", ""
                )
            continue
        else:
            image = fields.get("Application Name", "")
            rel = {"Inbound": "ACCEPT", "Outbound": "CONNECT"}.get(
                fields.get("Direction")
            )
            remote = "Source" if rel == "ACCEPT" else "Destination"
            obj = tuple(
                fields.get(remote + " " + k, "").lower() for k in ("Address", "Port")
            )
            if not obj[0]:
                continue
            kind = "socket"
        if rel and obj and pid is not None:
            yield timestamp(row[1]), n, rel, pid, image, obj, kind


def atlas_records(stream, host):
    """Resolve host-local process lifetimes in Windows security event exports."""

    def token(s):
        return hashlib.sha256(s.encode()).hexdigest()

    # ATLAS exports are newest first. Restore event order, including row order
    # within a second. Preserve the original row number in the event ID.
    rows = list(_atlas_rows(stream))
    if rows and rows[0][0] > rows[-1][0]:
        rows.reverse()
    rows.sort(key=lambda row: row[0])
    active = {}

    def process(pid, image, event_id):
        path = _atlas_image(image)
        key, old_path = active.get(pid, ("", ""))
        if not key or (path and old_path and path != old_path):
            key = "p-" + token(f"{host}:{pid}:{event_id}")
        path = path or old_path
        active[pid] = key, path
        return key, {"image": path} if path else {}

    for time, n, rel, pid, image, obj, kind in rows:
        if rel == "BOOT":
            active.clear()
            continue
        if rel == "EXIT":
            active.pop(pid, None)
            continue
        eid = f"{host}:{n}"
        if pid is not None:
            actor, attrs = process(pid, image, eid)
        if rel == "SPAWN":
            active.pop(obj, None)
            target, values = process(obj, kind, eid)
            if pid is None:
                continue
            kind = "process"
        elif kind == "socket":
            target = token(":".join(obj))
            values = {"remoteAddress": obj[0], "remotePort": obj[1]}
        else:
            target, values = token(obj), {"path": obj}
        yield dict(
            event_id=eid,
            actor_id=actor,
            object_id=target,
            actor_type="process",
            object_type=kind,
            actor_attributes=attrs,
            object_attributes=values,
            relation=rel,
            timestamp=time,
        )
