"""Chronological graph pairs and independent, directed containment labels."""

import gzip
import hashlib
import json
import random
import zlib
from collections import Counter, defaultdict, deque
from pathlib import Path

import igraph as ig
from ._output import staged_directory
from .graph import (
    CanonicalGraph,
    CanonicalNode,
    CanonicalEdge,
    EntityType,
    stable_entity_id,
)
from .ingest import DIRECTIONS


def canonical(g):
    ids = {k: stable_entity_id(k, v) for k, v in g["nodes"].items()}
    return CanonicalGraph(
        tuple(
            CanonicalNode(ids[k], EntityType(v), k)
            for k, v in sorted(g["nodes"].items())
        ),
        tuple(CanonicalEdge(ids[a], r, ids[b]) for a, r, b, *_ in g["edges"]),
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def graph_from_events(events):
    nodes, edges = {}, {}
    for row in events:
        a, b, r = row["actor_id"], row["object_id"], row["relation"]
        if a == b:
            continue
        for node, kind in ((a, row["actor_type"]), (b, row["object_type"])):
            if kind != "other" or node not in nodes:
                nodes[node] = kind
        if DIRECTIONS[r].value == "object_to_actor":
            a, b = b, a
        edges.setdefault((a, r, b), [a, r, b, row["timestamp"], row["event_id"]])
    return dict(nodes=nodes, edges=list(edges.values()))


def _vf2_graph(g):
    index = {v: i for i, v in enumerate(g["nodes"])}
    edges = defaultdict(set)
    for a, r, b, *_ in g["edges"]:
        edges[index[a], index[b]].add(r)
    result = ig.Graph(n=len(index), edges=list(edges), directed=True)
    result.es["relations"] = list(edges.values())
    return result


def vf2_label(query, candidate):
    """Subgraph monomorphism, allowing extra relations in the candidate."""

    def ordered(g):
        deg = Counter(n for a, _, b, *rest in g["edges"] for n in (a, b))
        return dict(
            nodes={
                n: g["nodes"][n] for n in sorted(g["nodes"], key=lambda v: (-deg[v], v))
            },
            edges=g["edges"],
        )

    query, candidate = ordered(query), ordered(candidate)

    def signature(g):
        nodes = g["nodes"]
        return (
            Counter(nodes.values()),
            Counter((nodes[a], r, nodes[b]) for a, r, b, *_ in g["edges"]),
        )

    if any(a - b for a, b in zip(signature(query), signature(candidate))):
        return False

    # A feasible injective map of typed incident edges is a necessary condition.
    # This prunes symmetric fan-out graphs before the VF2 search.
    def profiles(graph):
        result = {k: Counter() for k in graph["nodes"]}
        for a, r, b, *_ in graph["edges"]:
            result[a][("out", r, graph["nodes"][b])] += 1
            result[b][("in", r, graph["nodes"][a])] += 1
        return result

    qp, cp = profiles(query), profiles(candidate)
    domains = [
        [
            j
            for j, (v, counts) in enumerate(cp.items())
            if query["nodes"][u] == candidate["nodes"][v] and not (sig - counts)
        ]
        for u, sig in qp.items()
    ]
    owner = {}

    def assign(i, visited):
        for j in domains[i]:
            if j not in visited:
                visited.add(j)
                if j not in owner or assign(owner[j], visited):
                    owner[j] = i
                    return True
        return False

    order = sorted(range(len(domains)), key=lambda i: len(domains[i]))
    if not all(assign(i, set()) for i in order):
        return False
    # Prioritize high-degree vertices, then constrain by possible neighbors.
    q, c = _vf2_graph(query), _vf2_graph(candidate)
    visits = 0

    def feasible(x, y, i, j):
        nonlocal visits
        visits += 1
        if visits > 12000:
            return False
        return i in domains[j]

    colors = {t: i for i, t in enumerate(sorted(set(candidate["nodes"].values())))}

    def compatible(x, y, i, j):
        return x.es[i]["relations"].issuperset(y.es[j]["relations"])

    result = c.subisomorphic_vf2(
        q,
        color1=[colors[t] for t in candidate["nodes"].values()],
        color2=[colors[t] for t in query["nodes"].values()],
        edge_compat_fn=compatible,
        node_compat_fn=feasible,
    )
    if visits > 12000:
        raise TimeoutError("VF2 search budget exceeded")
    return result


def report_label(candidate, nodes, edges):
    if not nodes or not edges:
        raise ValueError("A nonempty node and edge set is required")
    return set(nodes).issubset(candidate["nodes"]) and {
        tuple(e[:3]) for e in edges
    }.issubset(tuple(e[:3]) for e in candidate["edges"])


class Sampler:
    """Weak BFS with an independent seeded choice of root and neighbors."""

    def __init__(self, graph, size=20):
        self.nodes = graph["nodes"]
        self.size = size
        adj = defaultdict(set)
        self.by_pair = defaultdict(list)
        for edge in graph["edges"]:
            a, _, b = edge[:3]
            adj[a].add(b)
            adj[b].add(a)
            self.by_pair[a, b].append(edge)
        self.adj = {a: sorted(nb) for a, nb in adj.items()}
        self.roots = sorted(self.adj)

    def sample(self, rng, size=None):
        size = self.size if size is None else size
        if not self.roots:
            return None
        root = rng.choice(self.roots)
        selected, queue = {root}, deque([root])
        while queue and len(selected) < size:
            a = queue.popleft()
            ns = self.adj[a]
            need = size - len(selected)
            # Only selected neighbors can be skipped, at most size-need of them.
            for b in rng.sample(ns, min(len(ns), size)):
                if b not in selected:
                    selected.add(b)
                    queue.append(b)
                    if len(selected) == size:
                        break
        if len(selected) != size:
            return None
        ids = sorted(selected, key=lambda a: (-len(self.adj[a]), a))
        edges = [
            e
            for a in ids
            for b in (self.adj[a] if len(self.adj[a]) < size else ids)
            if b in selected
            for e in self.by_pair.get((a, b), ())
        ]
        return dict(nodes={k: self.nodes[k] for k in ids}, edges=edges)


def split_benign(events):
    ordered = sorted(events, key=lambda x: (x["timestamp"], x["event_id"]))
    if len(ordered) < 10 or len({x["event_id"] for x in ordered}) != len(ordered):
        raise ValueError("At least ten distinct events are required")
    cuts = [len(ordered) * p // 10 for p in (8, 9)]
    for k, i in enumerate(cuts):
        while (
            i < len(ordered) and ordered[i]["timestamp"] == ordered[i - 1]["timestamp"]
        ):
            i += 1
        cuts[k] = i
    a, b = cuts
    if not a < b < len(ordered):
        raise ValueError("Insufficient distinct timestamps for chronological split")
    return dict(train=ordered[:a], validation=ordered[a:b], test=ordered[b:])


def write_shards(folder, name, rows):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    data = bytearray()

    def flush():
        compressor = zlib.compressobj(level=5, wbits=16 + zlib.MAX_WBITS)
        blob = compressor.compress(data) + compressor.flush()
        path = folder / f"{name}-{len(parts):03}.jsonl.gz"
        with path.open("xb") as stream:
            stream.write(blob)
        parts.append(
            {
                "path": path.name,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "rows": data.count(b"\n"),
            }
        )
        data.clear()

    for row in rows:
        line = json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        if len(line) > 45 * 1024**2:
            raise ValueError("Oversized graph record")
        if len(data) + len(line) > 45 * 1024**2:
            flush()
        data.extend(line)
    if data:
        flush()
    return parts


def build_pairs(
    events,
    folder,
    dataset,
    limit=10000,
    size=20,
    seed=2026,
    query_min=None,
    *,
    annotate_training=None,
):
    if limit < 10 or limit > 10000 or size < 2:
        raise ValueError("Invalid pair limit or graph size")
    if query_min is not None and not 2 <= query_min <= size:
        raise ValueError("Query minimum must be between two and the candidate size")
    with staged_directory(folder) as work:
        parts = split_benign(events)
        index = _sample_splits(parts, work, dataset, limit, size, seed, query_min)
        if annotate_training is not None:
            annotate_training(index, work, parts["train"])
        (work / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def _sample_splits(parts, folder, dataset, limit, size, seed, query_min):
    index = {"dataset": dataset, "seed": seed, "size": size, "splits": {}}
    if query_min is not None:
        index["query_min"] = query_min
    for pos, (split, items) in enumerate(parts.items()):
        sampler = Sampler(graph_from_events(items), size)
        r1, r2 = random.Random(seed + pos * 2), random.Random(seed + pos * 2 + 1)
        cap = limit * (8 if pos == 0 else 1) // 10
        pairs, graphs, seen = [], {}, set()
        for _ in range(cap * 10):
            if len(pairs) == cap:
                break
            length = size if query_min is None else r1.randint(query_min, size)
            q, c = sampler.sample(r1, length), sampler.sample(r2)
            if q is None or c is None:
                continue
            x, y = digest(q), digest(c)
            if x == y or (x, y) in seen:
                continue
            seen.add((x, y))
            try:
                label = int(vf2_label(q, c))
            except TimeoutError:
                continue
            graphs[x] = q
            graphs[y] = c
            pairs.append(
                dict(
                    pair_id=f"{dataset}-{split}-{len(pairs):05}",
                    dataset=dataset,
                    scenario_id=None,
                    split=split,
                    query_graph_id=x,
                    candidate_graph_id=y,
                    label=label,
                )
            )
        if not pairs:
            raise ValueError(
                f"No eligible pairs in the {split} split with --size {size}. "
                "Use a smaller --size or provide more events."
            )
        graph_files = write_shards(
            folder,
            split + "-graphs",
            (dict(graph_id=k, **g) for k, g in graphs.items()),
        )
        pair_files = write_shards(folder, split + "-pairs", pairs)
        index["splits"][split] = dict(
            events=len(items),
            start=items[0]["timestamp"],
            end=items[-1]["timestamp"],
            graphs=graph_files,
            pairs=pair_files,
            positive=sum(p["label"] for p in pairs),
            count=len(pairs),
        )
    return index


def read_rows(folder, files):
    for item in files:
        path = folder / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"File digest mismatch: {path}")
        count = 0
        with gzip.open(path, "rt") as stream:
            for count, line in enumerate(stream, 1):
                yield json.loads(line)
        if count != item["rows"]:
            raise ValueError(f"Row count mismatch: {path}")


def load_pairs(folder, split="train"):
    folder = Path(folder)
    index = json.loads((folder / "index.json").read_text())
    part = index["splits"][split]
    graphs = {}
    for g in read_rows(folder, part["graphs"]):
        key = g.pop("graph_id")
        if key != digest(g):
            raise ValueError("Invalid graph ID")
        if key in graphs:
            raise ValueError("Duplicate graph ID")
        graphs[key] = g
    seen = set()
    for row in read_rows(folder, part["pairs"]):
        if (
            row["split"] != split
            or row["label"] not in (0, 1)
            or row["dataset"] != index["dataset"]
            or row["pair_id"] in seen
            or row["scenario_id"] != index.get("scenario_id")
        ):
            raise ValueError("Invalid graph pair")
        seen.add(row["pair_id"])
        yield row, graphs[row["query_graph_id"]], graphs[row["candidate_graph_id"]]
    if len(seen) != part["count"]:
        raise ValueError("Split count mismatch")


def community_graphs(graph, records, seed):
    """Partition the simplified graph, then recover the original event endpoints."""
    from .partition import partition_graph
    from .config import PartitionConfig
    from .pipeline import (
        IdentifiedAuditEvent,
        build_grounded_graph,
        simplify_grounded_graph,
    )

    source = build_grounded_graph(IdentifiedAuditEvent(**row) for row in records)
    simplified, manifest = simplify_grounded_graph(source)
    partition = partition_graph(simplified.graph, PartitionConfig(seed=seed))
    membership = {n: i for i, group in enumerate(partition.communities) for n in group}
    representatives = manifest.representative_by_node
    groups = {
        n.raw_id: membership.get(representatives.get(n.id, n.id))
        for n in source.graph.nodes
        if n.type.value == graph["nodes"].get(n.raw_id)
    }
    subgraphs = defaultdict(lambda: dict(nodes={}, edges=[]))
    for edge in graph["edges"]:
        a, _, b = edge[:3]
        if groups.get(a) is not None and groups[a] == groups.get(b):
            sub = subgraphs[groups[a]]
            sub["nodes"].update((v, graph["nodes"][v]) for v in (a, b))
            sub["edges"].append(edge)
    return [subgraphs[i] for i in sorted(subgraphs)]


def _one_hop_graphs(graph, groups):
    incident = defaultdict(list)
    for i, edge in enumerate(graph["edges"]):
        src, dst = edge[0], edge[2]
        incident[src].append(i)
        incident[dst].append(i)

    def induced(nodes):
        indices = {i for node in nodes for i in incident[node]}
        edges = []
        for i in sorted(indices):
            edge = graph["edges"][i]
            if edge[0] in nodes and edge[2] in nodes:
                edges.append(edge)
        return dict(nodes={n: graph["nodes"][n] for n in sorted(nodes)}, edges=edges)

    # Recover cross-community edges and branches sharing a single attachment.
    branches = defaultdict(list)
    for group in groups:
        core = group["nodes"]
        neighbors = set()
        for node in core:
            for i in incident[node]:
                src, _, dst = graph["edges"][i][:3]
                neighbors.update((src, dst))
        neighbors.difference_update(core)
        if not neighbors:
            continue
        if len(neighbors) == 1:
            branches[next(iter(neighbors))].append(core)
        yield induced(neighbors.union(core))

    for anchor, cores in sorted(branches.items()):
        if len(cores) > 1:
            yield induced({anchor}.union(*cores))


def build_report_pairs(
    events,
    folder,
    dataset,
    query,
    annotation,
    limit=1000,
    size=20,
    seed=2026,
    *,
    one_hop=False,
    pair_offset=0,
    sources=(),
):
    """Label independently sampled attack-log subgraphs by annotated behavior containment."""
    folder = Path(folder)
    scenario = query["scenario_id"]
    if (
        not scenario
        or scenario != annotation["scenario_id"]
        or dataset != query["dataset"]
    ):
        raise ValueError("Inconsistent report and annotation identifiers")
    if not 1 <= limit <= 1000 or size < 2 or not query["edges"]:
        raise ValueError("Invalid sample size or empty report query")
    if type(pair_offset) is not int or pair_offset < 0:
        raise ValueError("Expected a nonnegative pair offset")
    q = {k: query[k] for k in ("nodes", "edges")}
    canonical(q)
    required = set(annotation["event_ids"])
    nodes = set(annotation["node_ids"])
    if not nodes or not required:
        raise ValueError("Missing annotations")
    matched = {}

    def evidence():
        for e in events:
            if (
                not annotation.get("start", float("-inf"))
                <= e["timestamp"]
                < annotation.get("end_exclusive", float("inf"))
            ):
                continue
            if e["event_id"] in required:
                matched[e["event_id"]] = e
            yield e

    records = list(evidence())
    graph = graph_from_events(records)
    behavior = graph_from_events(matched.values())
    if matched.keys() != required or not report_label(graph, nodes, behavior["edges"]):
        raise ValueError("The source window does not cover the annotation")
    groups = community_graphs(graph, records, seed)
    del records
    rng = random.Random(seed)
    rng.shuffle(groups)
    # Sample by scale without inspecting the answer key. Keep complete
    # communities for structures that cannot fit in the BFS view.
    whole_budget = min(len(groups), (limit + 1) // 2)

    def candidates():
        yield from groups[:whole_budget]
        if one_hop:
            yield from _one_hop_graphs(graph, groups)
        samplers = [Sampler(g, size) for g in groups if len(g["nodes"]) >= size]
        if samplers:
            for _ in range(limit * 10):
                yield rng.choice(samplers).sample(rng)
        yield from groups[whole_budget:]

    qid = digest(q)
    pairs, graphs = [], {qid: q}
    seen_nodes = set()
    for c in candidates():
        if c is None:
            continue
        key = frozenset(c["nodes"])
        if key in seen_nodes:
            continue
        seen_nodes.add(key)
        cid = digest(c)
        graphs[cid] = c
        pairs.append(
            dict(
                pair_id=f"{scenario}-{pair_offset + len(pairs):04}",
                dataset=dataset,
                scenario_id=scenario,
                split="report",
                query_graph_id=qid,
                candidate_graph_id=cid,
                label=int(report_label(c, nodes, behavior["edges"])),
            )
        )
        if len(pairs) == limit:
            break
    if not pairs:
        raise ValueError("No eligible report candidates")
    with staged_directory(folder) as work:
        part = dict(
            graphs=write_shards(
                work,
                "report-graphs",
                (dict(graph_id=k, **g) for k, g in graphs.items()),
            ),
            pairs=write_shards(work, "report-pairs", pairs),
            positive=sum(p["label"] for p in pairs),
            count=len(pairs),
        )
        index = dict(
            dataset=dataset,
            scenario_id=scenario,
            query_graph_id=qid,
            seed=seed,
            sampling=(
                "Leiden communities, one-hop induced neighborhoods and within-community BFS"
                if one_hop
                else "Leiden communities and within-community BFS"
            ),
            limit=limit,
            size=size,
            annotation=annotation,
            behavior=behavior,
            splits={"report": part},
        )
        if sources:
            index["sources"] = list(sources)
        (work / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index
