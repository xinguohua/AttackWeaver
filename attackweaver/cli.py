"""Command line for preparing data, learning graph correspondences and hunting."""

import argparse
from contextlib import ExitStack
import gzip
import hashlib
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import torch

from ._output import staged_directory
from .backends import DeterministicScoreBackend, LocalBackend
from .config import MatchingConfig, PartitionConfig, ReasoningConfig
from .embedding import TransEConfig, TransEEmbedder, semantic_id, semantic_name
from .graph import stable_entity_id
from .ingest import normalize, records, nanos, optc_source
from .matching import AttackWeaverMatcher, GraphTensor
from .pairs import (
    canonical,
    build_report_pairs,
    build_pairs,
    load_pairs,
    read_rows,
    graph_from_events,
)
from .partition import partition_graph
from .reasoning import GroundedReasoner
from .pipeline import (
    IdentifiedAuditEvent,
    build_grounded_graph,
    simplify_grounded_graph,
    iter_community_subgraphs,
    tensorize_graph,
    execute_match,
    ground_reasoning_inputs,
)
from .query import QueryGraphArtifact
from .report_extractor import (
    DeterministicReportExtractor,
    ExtractionArtifact,
    extractor_query,
)
from .training import (
    MatchingBatch,
    MatchingTrainer,
    MatchingTrainingConfig,
    load_matcher_checkpoint,
)


def collate(tensors):
    indices, batches, offset = [], [], 0
    for i, t in enumerate(tensors):
        indices.append(t.edge_index + offset)
        batches.append(torch.full_like(t.batch, i))
        offset += t.num_nodes
    return GraphTensor(
        torch.cat([t.node_features for t in tensors]),
        torch.cat(indices, dim=1),
        torch.cat([t.edge_features for t in tensors]),
        torch.cat([t.node_types for t in tensors]),
        torch.cat(batches),
    )


def load_query(path, report=None):
    """Accept a typed graph or a report-bound extraction or consensus artifact."""
    if path.suffix.lower() in {".dot", ".gv"}:
        return canonical(extractor_query(path.read_text()))
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("Expected a query graph object")
    if "format_version" not in payload:
        return canonical(payload)
    formats = {
        ExtractionArtifact.FORMAT_VERSION: ExtractionArtifact,
        QueryGraphArtifact.FORMAT_VERSION: QueryGraphArtifact,
    }
    cls = formats.get(payload["format_version"])
    if cls is None:
        raise ValueError("Unsupported query artifact version")
    artifact = cls.from_dict(payload)
    if (
        report is not None
        and hashlib.sha256(report.encode("utf-8")).hexdigest() != artifact.report_sha256
    ):
        raise ValueError("Query and report hashes do not match")
    return artifact.graph


def add_training_aliases(index, folder, events):
    """Record identities only for nodes in sampled training pairs."""
    split = index["splits"]["train"]
    sampled = {
        raw: kind
        for graph in read_rows(Path(folder), split["graphs"])
        for raw, kind in graph["nodes"].items()
    }
    aliases, ambiguous = {}, set()
    for event in events:
        if not split["start"] <= event["timestamp"] <= split["end"]:
            continue
        for side in ("actor", "object"):
            attrs = event.get(side + "_attributes")
            if not attrs:
                continue
            kind = event[side + "_type"]
            raw = event[side + "_id"]
            if kind == "other" and sampled.get(raw) == "file":
                kind = "file"
            if sampled.get(raw) != kind:
                continue
            value = semantic_id(kind, attrs)
            if not value:
                continue
            key = stable_entity_id(raw, kind)
            if aliases.setdefault(key, value) != value:
                ambiguous.add(key)
    kept = {k: aliases[k] for k in sorted(aliases.keys() - ambiguous)}
    if kept or "entity_aliases" in split:
        if kept:
            split["entity_aliases"] = kept
        else:
            del split["entity_aliases"]
    return index


def train(args):
    if args.lora_samples:
        from .lora import train_lora

        if not args.model:
            raise ValueError("Provide --model for LoRA")
        stats = train_lora(
            args.model,
            args.lora_samples,
            args.output,
            args.device,
            epochs=5 if args.epochs is None else args.epochs,
        )
        return {"adapter": str(args.output), **stats}
    if not args.pairs or args.steps < 1 or args.steps > 500000:
        raise ValueError("Provide --pairs and 1 to 500000 steps")
    with staged_directory(args.output) as directory:
        return _train_matcher(args, directory)


def _train_matcher(args, directory):
    index = json.loads((Path(args.pairs) / "index.json").read_text())
    if index.get("scenario_id") is not None or "train" not in index["splits"]:
        raise ValueError("Training requires benign training pairs")
    split = index["splits"]["train"]
    triples = set()
    pairs = []
    for row, q, c in load_pairs(args.pairs):
        if row["split"] != "train" or row["scenario_id"] is not None:
            raise ValueError("Training requires benign training pairs")
        pairs.append((q, c, row["label"]))
        for graph in (q, c):
            triples.update(canonical(graph).triples)
    if not pairs:
        raise ValueError("Empty training split")
    embedder = fit_embeddings(
        triples,
        100 if args.epochs is None else args.epochs,
        args.device,
        entity_aliases=split.get("entity_aliases"),
    )
    embedder.save(directory / "transe.pt")
    torch.manual_seed(2026)
    matcher = AttackWeaverMatcher(32, 32, MatchingConfig(gumbel_temperature=0.5)).to(
        args.device
    )
    trainer = MatchingTrainer(matcher, MatchingTrainingConfig(seed=2026))
    rng = random.Random(2026)

    def tensor(g):
        return tensorize_graph(canonical(g), embedder, device=args.device).tensor

    for _ in range(args.steps):
        batch = rng.choices(pairs, k=20)
        x, y, labels = zip(*batch)
        trainer._train_one_step(
            MatchingBatch(
                collate([tensor(g) for g in x]),
                collate([tensor(g) for g in y]),
                torch.tensor(labels, dtype=torch.float32, device=args.device),
            )
        )
    trainer.save_checkpoint(directory / "matcher.pt")
    return {"steps": trainer.current_step, "directory": str(args.output)}


def fit_embeddings(triples, epochs, device, *, entity_aliases=None):
    config = TransEConfig(
        embedding_dim=32,
        learning_rate=0.001,
        epochs=epochs,
        batch_size=1024,
        margin=1.0,
        negatives_per_positive=1,
        p_norm=1,
        seed=2026,
        weight_decay=0.0,
        normalize_entities=True,
        corrupt_head_probability=0.5,
        init_bound=1.0606601717798212,
        device=device,
    )
    embedder = TransEEmbedder(config)
    embedder.fit(sorted(set(triples)), entity_aliases=entity_aliases)
    return embedder


def hunt(report, query, events, embedder, matcher, backend, device="cpu"):
    if not query.edges:
        raise ValueError("No query edges. Provide explicit report triples or --query.")
    evidence = build_grounded_graph(IdentifiedAuditEvent(**e) for e in events)
    names = {
        node.id: semantic_name(node.type.value, evidence.node_attributes[node.id])
        for node in evidence.graph.nodes
        if node.id in evidence.node_attributes
    }
    evidence, _ = simplify_grounded_graph(evidence)
    partition = partition_graph(evidence.graph, PartitionConfig(seed=2026))
    q = tensorize_graph(query, embedder, device=device)
    results = []
    oov_entities = oov_relations = 0
    anchors, node_scores, edge_scores = [], {}, {}
    groups = (group for group in partition.communities if len(group) >= 2)
    for community in iter_community_subgraphs(evidence, groups):
        if not community.graph.edges:
            continue
        c = tensorize_graph(community, embedder, device=device)
        oov_entities += c.oov_entities
        oov_relations += c.oov_relations
        prediction = execute_match(matcher, q, c)
        item = {
            "score": prediction.probabilities.item(),
            "matched": prediction.matched.item(),
            "node_scores": dict(
                zip(c.node_ids, prediction.node_anchor_scores.tolist())
            ),
            "edge_scores": {
                event_id: score
                for score, ids in zip(
                    prediction.edge_probabilities.tolist(), community.edge_event_ids
                )
                for event_id in ids
            },
        }
        if item["matched"]:
            anchors.extend(ground_reasoning_inputs(prediction, q, c).anchors)
            node_scores.update(item["node_scores"])
            edge_scores.update(item["edge_scores"])
        results.append(item)
    output = {
        "communities": results,
        "paths": [],
        "oov": {
            "query": {"nodes": q.oov_entities, "edges": q.oov_relations},
            "communities": {"nodes": oov_entities, "edges": oov_relations},
        },
    }
    if not anchors:
        output["termination"] = "no_match"
        return output
    # T_{n+1} includes every incident event, including edges between communities.
    # Names follow the original event. Scores follow its matching-graph endpoints.
    observed = (
        replace(
            e,
            source_name=names.get(e.event_endpoints[0]),
            target_name=names.get(e.event_endpoints[1]),
            relation_importance_score=edge_scores.get(e.edge_id, 0.0),
            source_entity_importance_score=node_scores.get(e.source, 0.0),
            target_entity_importance_score=node_scores.get(e.target, 0.0),
        )
        for e in evidence.observed_triples
    )
    result = GroundedReasoner(
        observed, backend=backend, config=ReasoningConfig()
    ).reason(report, anchors)
    output.update(
        paths=[
            list(ids)
            for ids in dict.fromkeys(p.edge_ids for p in result.paths if p.steps)
        ],
        termination=result.termination,
        coverage=asdict(result.coverage),
        rejections=result.backend_rejections,
    )
    return output


def demo():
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
    query = canonical(graph_from_events(rows[:2]))
    embedder = fit_embeddings(canonical(graph_from_events(rows)).triples, 2, "cpu")
    torch.manual_seed(101)
    model = AttackWeaverMatcher(32, 32, MatchingConfig()).eval()
    return {
        "mode": "offline example with untrained matcher and deterministic reasoning",
        **hunt(
            "Editor starts a helper that writes a note.",
            query,
            rows,
            embedder,
            model,
            DeterministicScoreBackend(["SPAWN", "WRITE"]),
        ),
    }


def run(args):
    if args.command == "demo":
        return demo()
    if args.command == "prepare":
        if args.output.resolve() in [p.resolve() for p in args.inputs]:
            raise ValueError("Output would overwrite input")
        if args.atlas_annotations or args.link_nodes:
            from .annotations import export_annotations

            if any(
                x is not None for x in (args.graph, args.limit, args.before, args.after)
            ):
                raise ValueError("Annotation export reads complete source records")
            return export_annotations(args.inputs, args.output, args.link_nodes)
        before = nanos(args.before) if args.before else None
        after = nanos(args.after) if args.after else None
        if args.graph and (
            args.graph.exists() or args.graph.resolve() == args.output.resolve()
        ):
            raise ValueError("Choose a new graph output path")
        if before is not None and after is not None and before <= after:
            raise ValueError("Invalid time range")
        # Roll back only outputs opened exclusively by this call.
        with ExitStack() as rollback:
            opener = gzip.open if args.output.suffix == ".gz" else open
            with opener(args.output, "xt", encoding="utf-8") as f:
                rollback.callback(args.output.unlink, missing_ok=True)
                count = 0
                for row in normalize(args.inputs, args.limit, before, after):
                    print(json.dumps(row), file=f)
                    count += 1
            if not count:
                raise ValueError("No supported events in window")
            if args.graph:
                with args.graph.open("x") as stream:
                    rollback.callback(args.graph.unlink, missing_ok=True)
                    json.dump(graph_from_events(records(args.output)), stream)
            rollback.pop_all()
        return {"events": count}
    if args.command == "build-pairs":
        parquet = args.events.suffix.lower() == ".parquet"
        if parquet and args.dataset != "optc":
            raise ValueError("OpTC Parquet requires --dataset optc")
        if args.query or args.annotation:
            if args.query_min is not None:
                raise ValueError("--query-min is only available for benign pairs")
            if not (args.query and args.annotation):
                raise ValueError("Provide --query and --annotation together")
            annotation = json.loads(args.annotation.read_text())
            if args.query.suffix.lower() in {".dot", ".gv"}:
                query = extractor_query(args.query.read_text())
                query.update(
                    dataset=args.dataset, scenario_id=annotation["scenario_id"]
                )
            else:
                query = json.loads(args.query.read_text())
            events = (
                normalize(
                    [args.events],
                    after=annotation.get("start"),
                    before=annotation.get("end_exclusive"),
                )
                if parquet
                else records(args.events)
            )
            return build_report_pairs(
                events,
                args.output,
                args.dataset,
                query,
                annotation,
                1000 if args.limit is None else args.limit,
                args.size,
                one_hop=args.one_hop,
                pair_offset=args.pair_offset,
                sources=[optc_source(args.events)] if parquet else (),
            )
        if args.one_hop or args.pair_offset or parquet:
            raise ValueError("Provide --query and --annotation together")
        return build_pairs(
            records(args.events),
            args.output,
            args.dataset,
            10000 if args.limit is None else args.limit,
            args.size,
            query_min=args.query_min,
            annotate_training=add_training_aliases,
        )
    if args.command == "train":
        return train(args)
    report = args.report.read_text()
    query = (
        load_query(args.query, report)
        if args.query
        else DeterministicReportExtractor().extract(report).graph
    )
    embedder = TransEEmbedder.load(args.weights / "transe.pt", device=args.device)
    model = load_matcher_checkpoint(
        args.weights / "matcher.pt",
        require_complete=not args.allow_partial,
        device=args.device,
    )
    backend = (
        LocalBackend(
            args.model,
            args.adapter,
            args.llm_device or args.device,
            constrained=args.constrained,
        )
        if args.model
        else DeterministicScoreBackend()
    )
    if args.constrained and not args.model:
        raise ValueError("Provide --model with --constrained")
    if args.adapter and not args.model:
        raise ValueError("Provide --model with --adapter")
    return {
        "mode": "offline" if args.offline else "local",
        **hunt(
            report,
            query,
            records(args.events),
            embedder,
            model.eval(),
            backend,
            args.device,
        ),
    }


def main():
    parser = argparse.ArgumentParser(prog="attackweaver")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="run a small offline pipeline")
    p = commands.add_parser(
        "prepare", help="normalize CDM, OpTC or ATLAS into directed event inputs"
    )
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument(
        "--output", type=Path, required=True, help="new output file (.gz for gzip)"
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--atlas-annotations",
        action="store_true",
        help="export ATLAS source event markers to CSV",
    )
    source.add_argument(
        "--link-nodes",
        type=Path,
        help="export observed events between node IDs in a CSV",
    )
    p.add_argument("--graph", type=Path, help="optional directed graph JSON")
    p.add_argument("--limit", type=int, help="maximum source records per file")
    p.add_argument("--before", help="exclusive ISO time with offset or epoch ns")
    p.add_argument("--after", help="inclusive ISO time with offset or epoch ns")
    p = commands.add_parser("build-pairs", help="build benign or report-derived pairs")
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--size", type=int, default=20)
    p.add_argument(
        "--query-min",
        type=int,
        help="sample benign BFS queries from this size up to --size",
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--query", type=Path)
    p.add_argument("--annotation", type=Path)
    p.add_argument("--one-hop", action="store_true")
    p.add_argument("--pair-offset", type=int, default=0)
    p.add_argument("--output", type=Path, required=True, help="new or empty directory")
    p = commands.add_parser(
        "train", help="train TransE and the matcher, or a local LoRA adapter"
    )
    p.add_argument("--pairs", type=Path)
    p.add_argument("--output", required=True, type=Path, help="new or empty directory")
    p.add_argument("--steps", default=500000, type=int)
    p.add_argument("--epochs", type=int, help="epochs (TransE 100, LoRA 5)")
    p.add_argument("--lora-samples", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="cpu")
    p = commands.add_parser(
        "hunt", help="match a report and reconstruct observed paths"
    )
    for name in ("events", "report", "weights"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--query", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--llm-device", help="language model device (defaults to --device)")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path)
    group.add_argument(
        "--offline",
        action="store_true",
        help="check the pipeline without semantic coverage",
    )
    p.add_argument("--adapter", type=Path)
    p.add_argument(
        "--constrained",
        action="store_true",
        help="restrict local generation to observed IDs and a coverage boolean",
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="allow incomplete training checkpoints for testing",
    )
    try:
        result = run(parser.parse_args())
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, TypeError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2))
    return int(result.get("termination") in {"context_error", "backend_error"})


if __name__ == "__main__":
    raise SystemExit(main())
