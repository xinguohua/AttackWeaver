"""Windows events from the same process must meet at a single graph node."""

import csv
import io

from attackweaver.ingest import atlas_records


def windows_log(*events, host="S1-h1"):
    data = io.StringIO()
    writer = csv.writer(data, delimiter="\t")
    for second, kind, fields in events:
        writer.writerow(
            ["Audit Success", f"11/5/2018 8:30:{second:02d} PM", "", kind, "", fields]
        )
    data.seek(0)
    return list(atlas_records(data, host))


CREATE = (
    "Creator Process ID: 0x42\nNew Process ID: 0x660\n"
    "New Process Name: C:\\Windows\\System32\\MMC.EXE"
)
READ = (
    "Process ID: 0x660\nProcess Name: C:\\Windows\\System32\\mmc.exe\n"
    "Object Type: File\nObject Name: C:\\Users\\note.txt\nAccesses: ReadData"
)
FLOW = (
    "Process ID: 1632\nApplication Name: \\device\\harddiskvolume1\\windows\\system32\\mmc.exe\n"
    "Direction: Outbound\nSource Address: 192.0.2.1\nSource Port: 12345\n"
    "Destination Address: 192.0.2.2\nDestination Port: 443"
)


def test_reverse_chronological_rows_link_pid_across_event_types():
    events = windows_log(
        (3, 5156, FLOW),
        (2, 4663, READ),
        (2, 4688, CREATE),
    )
    birth, read, flow = events
    assert [e["event_id"] for e in events] == ["S1-h1:3", "S1-h1:2", "S1-h1:1"]
    assert birth["object_id"] == read["actor_id"] == flow["actor_id"]
    assert (
        birth["object_attributes"]
        == read["actor_attributes"]
        == flow["actor_attributes"]
    )
    assert read["object_attributes"]["path"] == "c:/users/note.txt"
    assert flow["object_attributes"] == {
        "remoteAddress": "192.0.2.2",
        "remotePort": "443",
    }


def test_exit_creation_boot_and_cross_host_pid_reuse():
    events = windows_log(
        (1, 4663, READ),
        (2, 4689, "Process ID: 0x660"),
        (3, 5156, FLOW),
        (4, 4688, CREATE),
        (5, 4663, READ),
        (6, 4608, "Windows is starting"),
        (7, 4663, READ),
    )
    assert events[2]["object_id"] == events[3]["actor_id"]
    assert len({e["actor_id"] for e in events if e["relation"] != "SPAWN"}) == 4
    other = windows_log((1, 4663, READ), host="S1-h2")
    assert events[0]["actor_id"] != other[0]["actor_id"]


def test_pid_collision_and_inbound_remote_endpoint():
    events = windows_log(
        (1, 4663, READ),
        (2, 4663, READ.replace("0x660", "0x661")),
        (3, 4663, READ.replace("mmc.exe", "another.exe")),
        (4, 5156, FLOW.replace("Outbound", "Inbound")),
    )
    assert len({e["actor_id"] for e in events}) == 4
    assert events[-1]["relation"] == "ACCEPT"
    assert events[-1]["object_attributes"] == {
        "remoteAddress": "192.0.2.1",
        "remotePort": "12345",
    }
