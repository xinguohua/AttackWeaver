"""Local model integration without network access or pretrained weights."""

import json
import math
from pathlib import Path
import sys

import pytest
import torch

from attackweaver.backends import LocalBackend
from attackweaver.cli import main
from attackweaver.lora import training_text
from attackweaver.reasoning import (
    GroundedReasoner,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningConfig,
    ReasoningPath,
    select_in_batches,
)


def test_selection_honors_local_context():
    class ShortContext:
        selection_input_tokens = 32

        def selection_tokens(self, messages):
            return 33

        def select_candidates(self, *args):
            pytest.fail("An overlong prompt reached generation")

    observed = ObservedTriple("e", "editor", "WRITE", "note", 1, 0.9)
    path = ReasoningPath("editor")
    traversal = GroundedReasoner((observed,)).discover_candidates(path)[0]
    with pytest.raises(ValueError, match="exceed the input budget"):
        select_in_batches(
            ShortContext(),
            "report",
            (path,),
            (PathExtensionCandidate(path, traversal),),
            ReasoningConfig(),
        )


def test_local_lora_train_and_reload(tmp_path, monkeypatch, capsys):
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers

    base, adapter = tmp_path / "base", tmp_path / "adapter"
    vocab = {"[UNK]": 0, "[EOS]": 1, "A": 2, "B": 3, "report": 4, "user": 5}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.save_pretrained(base)
    config = hf.Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=2048,
        bos_token_id=0,
        eos_token_id=1,
    )
    hf.Qwen2ForCausalLM(config).save_pretrained(base)
    samples = Path(__file__).resolve().parents[1] / "data/examples/instructions.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "attackweaver",
            "train",
            "--model",
            str(base),
            "--lora-samples",
            str(samples),
            "--output",
            str(adapter),
            "--epochs",
            "1",
        ],
    )
    assert main() == 0
    stats = json.loads(capsys.readouterr().out)
    import hashlib

    saved = json.loads((adapter / "training_stats.json").read_text())
    assert (
        saved["samples_sha256"]
        == stats["samples_sha256"]
        == hashlib.sha256(samples.read_bytes()).hexdigest()
    )
    assert stats["steps"] == len(samples.read_text().splitlines())
    assert stats["epochs"] == 1 and math.isfinite(stats["last_loss"])
    backend = LocalBackend(base, adapter)
    messages = [
        {"role": "system", "content": "select"},
        {"role": "user", "content": "report"},
    ]
    prefix, _ = training_text(
        {"messages": messages + [{"role": "assistant", "content": "{}"}]}, tokenizer
    )
    encoded = backend._encode(messages)
    assert encoded.input_ids.tolist() == [
        tokenizer.encode(prefix, add_special_tokens=False)
    ]
    with torch.no_grad():
        tuned = backend.model(**encoded).logits
        with backend.model.disable_adapter():
            original = backend.model(**encoded).logits
    assert torch.isfinite(tuned).all() and not torch.equal(tuned, original)


def test_report_to_observed_paths(tmp_path, monkeypatch, capsys):
    examples = Path(__file__).resolve().parents[1] / "data/examples"
    monkeypatch.chdir(tmp_path)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["attackweaver", *map(str, args)])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    report = examples / "report.txt"
    run(
        "prepare",
        examples / "events.csv",
        "--output",
        "events.jsonl",
        "--graph",
        "graph.json",
    )
    pairs = run(
        "build-pairs",
        "--events",
        "events.jsonl",
        "--dataset",
        "example",
        "--size",
        3,
        "--limit",
        30,
        "--output",
        "pairs",
    )
    assert pairs["splits"]["train"]["count"] > 0
    stats = run(
        "train",
        "--pairs",
        "pairs",
        "--steps",
        1,
        "--epochs",
        1,
        "--output",
        "weights",
    )
    assert stats["steps"] == 1
    result = run(
        "hunt",
        "--events",
        "events.jsonl",
        "--report",
        report,
        "--weights",
        "weights",
        "--allow-partial",
        "--offline",
    )
    events = {
        r["event_id"]
        for r in map(json.loads, Path("events.jsonl").read_text().splitlines())
    }
    assert result["mode"] == "offline" and not result["rejections"]
    assert any(result["paths"])
    assert all(set(path) <= events for path in result["paths"])


def test_train_is_strictly_isolated_and_deployment_is_read_only(
    tmp_path, monkeypatch, capsys
):
    from attackweaver.embedding import TransEEmbedder, semantic_id
    from attackweaver.graph import stable_entity_id
    from attackweaver.pairs import load_pairs
    from attackweaver.pipeline import (
        build_grounded_graph,
        IdentifiedAuditEvent,
        induced_community_subgraph,
        tensorize_graph,
    )

    monkeypatch.chdir(tmp_path)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["attackweaver", *map(str, args)])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    rows = [
        dict(
            actor_id="editor-1",
            actor_type="process",
            object_id=f"file-{i}",
            object_type="file",
            relation="WRITE" if i < 80 else "DELETE",
            timestamp=i,
            event_id=f"event-{i}",
            actor_attributes={"image": "/bin/editor" if i < 80 else "/bin/held-out"},
            object_attributes={"path": f"/private/{i}"},
        )
        for i in range(100)
    ]
    Path("events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in rows))
    idx = run(
        "build-pairs",
        "--events",
        "events.jsonl",
        "--dataset",
        "example",
        "--size",
        4,
        "--query-min",
        2,
        "--limit",
        30,
        "--output",
        "pairs",
    )
    assert not any(
        "entity_aliases" in idx["splits"][part] for part in ("validation", "test")
    )
    assert "/private" not in Path("pairs/index.json").read_text()
    sampled = set()
    for row, query, candidate in load_pairs("pairs"):
        for g in (query, candidate):
            sampled.update(stable_entity_id(k, v) for k, v in g["nodes"].items())
    aliases = idx["splits"]["train"]["entity_aliases"]
    assert set(aliases) == sampled
    assert aliases["process:editor-1"] == semantic_id("process", {"name": "editor"})
    assert not any(f"file:file-{i}" in aliases for i in range(80, 100))
    run("train", "--pairs", "pairs", "--steps", 1, "--epochs", 1, "--output", "weights")
    embedder = TransEEmbedder.load("weights/transe.pt")
    assert set(embedder.entity_ids) == set(aliases.values())
    assert embedder.relation_ids == ("WRITE",)
    before = embedder.entity_vectors()
    deployment = build_grounded_graph(
        [
            IdentifiedAuditEvent(
                "event",
                "other-pid",
                "PROCESS",
                "same-path",
                "FILE",
                "WRITE",
                200,
                actor_attributes={"image": "/opt/bin/editor"},
                object_attributes={
                    "path": "/private/"
                    + next(
                        key.rsplit("-", 1)[-1]
                        for key in aliases
                        if key.startswith("file:")
                    )
                },
            )
        ]
    )
    community = induced_community_subgraph(deployment, deployment.graph.node_map)
    assert tensorize_graph(community, embedder).oov_entities == 0
    # The report namespace must not prevent lookup by process name.
    Path("report.txt").write_text("Triple: process:editor CONNECT socket:unseen")
    Path("deployment.jsonl").write_text(json.dumps(rows[-1]) + "\n")
    result = run(
        "hunt",
        "--events",
        "deployment.jsonl",
        "--report",
        "report.txt",
        "--weights",
        "weights",
        "--allow-partial",
        "--offline",
    )
    assert result["oov"]["query"] == {"nodes": 1, "edges": 1}
    assert result["oov"]["communities"] == {"nodes": 2, "edges": 1}
    assert torch.equal(
        embedder.entity_vectors(["process:editor-1"]),
        embedder.entity_vectors([aliases["process:editor-1"]]),
    )
    reloaded = TransEEmbedder.load("weights/transe.pt")
    assert reloaded.training_triples == embedder.training_triples
    assert torch.equal(before, reloaded.entity_vectors())
    for option in ("--vocabulary", "--query", "--report"):
        with pytest.raises(SystemExit, match="2"):
            run(
                "train",
                "--pairs",
                "pairs",
                "--output",
                "bad",
                option,
                "deployment.jsonl",
            )
    assert not Path("bad").exists()
