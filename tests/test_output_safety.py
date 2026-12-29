"""Regression tests for publishing pairs, training outputs and compressed events."""

import gzip
import json
from pathlib import Path
import sys

import pytest

from attackweaver import cli
from attackweaver._output import staged_directory
from attackweaver.ingest import normalize, records
from attackweaver.pairs import build_pairs, build_report_pairs, graph_from_events


EXAMPLE = Path(__file__).resolve().parents[1] / "data/examples/events.csv"


@pytest.fixture
def command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def run(*args, error=None):
        monkeypatch.setattr(sys, "argv", ["attackweaver", *map(str, args)])
        if error is None:
            assert cli.main() == 0
            return json.loads(capsys.readouterr().out)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        assert error in capsys.readouterr().err

    return run


def snapshot(folder):
    return {p.name: p.read_bytes() for p in Path(folder).iterdir()}


def test_prepare_gzip_round_trip_and_build(command):
    output = Path("events.jsonl.gz")
    graph = Path("graph.json")
    args = ("prepare", EXAMPLE, "--output", output)
    expected = list(normalize([EXAMPLE]))
    assert command(*args, "--graph", graph) == {"events": len(expected)}
    assert output.read_bytes().startswith(b"\x1f\x8b")
    with gzip.open(output, "rt") as stream:
        assert list(map(json.loads, stream)) == expected
    assert list(records(output)) == expected
    assert json.loads(graph.read_text()) == graph_from_events(expected)
    original = output.read_bytes()
    command(*args, error="File exists")
    assert output.read_bytes() == original
    index = command(
        "build-pairs",
        "--events",
        output,
        "--dataset",
        "demo",
        "--size",
        3,
        "--limit",
        30,
        "--output",
        "pairs",
    )
    assert [s["count"] for s in index["splits"].values()] == [24, 3, 3]


def test_failed_prepare_removes_incomplete_gzip(command):
    path = Path("bad.jsonl")
    path.write_text(
        '{"id":"one","timestamp":1,"actorID":"p","objectID":"f",'
        '"object":"file","action":"READ"}\n{broken'
    )
    command("prepare", path, "--output", "bad.jsonl.gz", error="error:")
    assert not Path("bad.jsonl.gz").exists()


def test_empty_default_split_fails_without_outputs(command):
    command("prepare", EXAMPLE, "--output", "events.jsonl")
    command(
        "build-pairs",
        "--events",
        "events.jsonl",
        "--dataset",
        "demo",
        "--limit",
        30,
        "--output",
        "pairs",
        error="train split with --size 20",
    )
    assert not Path("pairs").exists()


@pytest.mark.parametrize("split,start", [("validation", 80), ("test", 90)])
def test_empty_later_split_rolls_back_all_shards(tmp_path, split, start):
    events = list(normalize([EXAMPLE]))
    for event in events[start : start + 10]:
        event["object_id"] = "only-one-file"
    output = tmp_path / "pairs"
    output.mkdir()
    with pytest.raises(ValueError, match=f"{split} split"):
        build_pairs(events, output, "demo", limit=30, size=3)
    assert list(tmp_path.iterdir()) == [output]
    assert not list(output.iterdir())


def test_reruns_preserve_pairs_and_checkpoints(command):
    command("prepare", EXAMPLE, "--output", "events.jsonl")
    build = (
        "build-pairs",
        "--events",
        "events.jsonl",
        "--dataset",
        "demo",
        "--limit",
        30,
        "--output",
        "pairs",
    )
    command(*build, "--size", 3)
    before = snapshot("pairs")
    command(*build, "--size", 4, error="Refusing to overwrite")
    command(*build, error="Refusing to overwrite")
    assert snapshot("pairs") == before
    train = ("train", "--pairs", "pairs", "--epochs", 1, "--output", "weights")
    assert command(*train, "--steps", 1)["directory"] == "weights"
    before = snapshot("weights")
    assert set(before) == {"transe.pt", "matcher.pt"}
    command(*train, "--steps", 2, error="Refusing to overwrite")
    assert snapshot("weights") == before


def test_failed_training_does_not_publish_partial_weights(command, monkeypatch):
    build_pairs(normalize([EXAMPLE]), "pairs", "demo", limit=30, size=3)

    def fail_save(self, path):
        assert path.with_name("transe.pt").is_file()
        raise OSError("checkpoint save failed")

    monkeypatch.setattr(cli.MatchingTrainer, "save_checkpoint", fail_save)
    command(
        "train",
        "--pairs",
        "pairs",
        "--steps",
        1,
        "--epochs",
        1,
        "--output",
        "weights",
        error="checkpoint save failed",
    )
    assert not Path("weights").exists()
    assert not list(Path.cwd().glob(".attackweaver-*"))


def test_lora_refuses_existing_output_before_loading_model(command):
    output = Path("adapter")
    output.mkdir()
    (output / "adapter_model.safetensors").write_bytes(b"saved")
    command(
        "train",
        "--model",
        "unused",
        "--lora-samples",
        "unused.jsonl",
        "--output",
        output,
        error="Refusing to overwrite",
    )
    assert snapshot(output) == {"adapter_model.safetensors": b"saved"}


def test_report_pair_rerun_keeps_previous_run(tmp_path):
    query = dict(
        dataset="demo",
        scenario_id="s",
        nodes={"p": "process", "f": "file"},
        edges=[["p", "WRITE", "f"]],
    )
    behavior = dict(
        scenario_id="s", event_ids=["event-1"], node_ids=["editor", "note-1"]
    )
    args = (list(normalize([EXAMPLE]))[:5], tmp_path, "demo", query, behavior)
    build_report_pairs(*args, size=2)
    before = snapshot(tmp_path)
    with pytest.raises(FileExistsError):
        build_report_pairs(*args, size=3)
    assert snapshot(tmp_path) == before


def test_competing_writer_keeps_its_files(tmp_path):
    output = tmp_path / "results"
    with pytest.raises(FileExistsError):
        with staged_directory(output) as work:
            (work / "index.json").write_text("pending")
            output.mkdir()
            (output / "index.json").write_text("other run")
    assert snapshot(output) == {"index.json": b"other run"}
    assert list(tmp_path.iterdir()) == [output]
