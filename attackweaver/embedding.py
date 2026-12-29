"""Deterministic native-PyTorch TransE for canonical provenance triples."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import cached_property
from hashlib import sha256
import unicodedata
import re
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as functional

from .graph import CanonicalGraph, CanonicalTriple, canonical_relation, stable_entity_id


TripleLike = Union[CanonicalTriple, Tuple[str, str, str]]


def semantic_name(kind, attrs, raw=None):
    """Normalize an executable basename, file path or remote endpoint."""
    if kind == "process":
        value = next(
            (
                attrs.get(k)
                for k in ("name", "image", "exe", "exec", "path")
                if attrs.get(k)
            ),
            raw,
        )
    elif kind == "file":
        value = next(
            (attrs.get(k) for k in ("filePath", "path", "filename") if attrs.get(k)),
            raw,
        )
    elif kind == "socket":
        address = attrs.get("remoteAddress")
        port = attrs.get("remotePort")
        value = f"{address}:{port}" if address and port is not None else raw
    else:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    value = unicodedata.normalize("NFC", value.strip()).replace(chr(92), "/")
    if kind == "process":
        value = value.rsplit("/", 1)[-1]
    return value or None


def semantic_id(kind, attrs, raw=None):
    """Use typed names, paths or endpoints without exporting clear-text attributes."""
    value = semantic_name(kind, attrs, raw)
    if value is None:
        return None
    return f"{kind}:sha256-{sha256(value.encode()).hexdigest()}"


@dataclass(frozen=True)
class TransEConfig:
    """TransE optimization and negative sampling."""

    embedding_dim: int
    learning_rate: float
    epochs: int
    batch_size: int
    margin: float
    negatives_per_positive: int
    p_norm: int
    seed: int
    weight_decay: float
    normalize_entities: bool
    corrupt_head_probability: float
    init_bound: float
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.margin <= 0:
            raise ValueError("margin must be positive")
        if self.negatives_per_positive <= 0:
            raise ValueError("negatives_per_positive must be positive")
        if self.p_norm not in {1, 2}:
            raise ValueError("p_norm must be 1 or 2")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if not 0.0 <= self.corrupt_head_probability <= 1.0:
            raise ValueError("corrupt_head_probability must lie in [0, 1]")
        if self.init_bound <= 0:
            raise ValueError("init_bound must be positive")
        device = torch.device(self.device)
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("TransE supports cpu or cuda devices")


class _TransEModel(nn.Module):
    def __init__(
        self,
        entity_count: int,
        relation_count: int,
        config: TransEConfig,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.entities = nn.Embedding(entity_count, config.embedding_dim)
        self.relations = nn.Embedding(relation_count, config.embedding_dim)
        with torch.no_grad():
            entity_values = torch.empty(
                (entity_count, config.embedding_dim), dtype=torch.float32
            ).uniform_(-config.init_bound, config.init_bound, generator=generator)
            relation_values = torch.empty(
                (relation_count, config.embedding_dim), dtype=torch.float32
            ).uniform_(-config.init_bound, config.init_bound, generator=generator)
            self.entities.weight.copy_(entity_values)
            self.relations.weight.copy_(relation_values)
            if config.normalize_entities:
                self.entities.weight.copy_(
                    functional.normalize(self.entities.weight, p=2, dim=1)
                )

    def scores(self, indexed_triples: Tensor, p_norm: int) -> Tensor:
        heads = self.entities(indexed_triples[:, 0])
        relations = self.relations(indexed_triples[:, 1])
        tails = self.entities(indexed_triples[:, 2])
        return torch.linalg.vector_norm(heads + relations - tails, ord=p_norm, dim=1)


def _coerce_triples(
    triples_or_graph: Union[CanonicalGraph, Iterable[TripleLike]],
) -> Tuple[CanonicalTriple, ...]:
    source: Iterable[TripleLike]
    if isinstance(triples_or_graph, CanonicalGraph):
        source = triples_or_graph.triples
    else:
        source = triples_or_graph
    triples = set()
    for item in source:
        if isinstance(item, CanonicalTriple):
            head, relation, tail = item.head, item.relation, item.tail
        else:
            try:
                head, relation, tail = item
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "each TransE item must be a three-field triple"
                ) from error
        head_text, tail_text = str(head).strip(), str(tail).strip()
        if not head_text or not tail_text:
            raise ValueError("TransE entity IDs must be non-empty")
        triples.add(
            CanonicalTriple(
                head=head_text,
                relation=canonical_relation(relation),
                tail=tail_text,
            )
        )
    if not triples:
        raise ValueError("at least one training triple is required")
    return tuple(sorted(triples))


class TransEEmbedder:
    """Fit TransE once on training triples, then transform without refitting."""

    STATE_VERSION = 1

    def __init__(self, config: TransEConfig) -> None:
        self.config = config
        self._aliases: Dict[str, str] = {}
        self._entity_ids: Tuple[str, ...] = tuple()
        self._relation_ids: Tuple[str, ...] = tuple()
        self._entity_to_index: Mapping[str, int] = MappingProxyType({})
        self._relation_to_index: Mapping[str, int] = MappingProxyType({})
        self._model: Optional[_TransEModel] = None
        self._training_triples: Tuple[CanonicalTriple, ...] = tuple()
        self._loss_history: Tuple[float, ...] = tuple()

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    @property
    def entity_ids(self) -> Tuple[str, ...]:
        return self._entity_ids

    @property
    def relation_ids(self) -> Tuple[str, ...]:
        return self._relation_ids

    @property
    def loss_history(self) -> Tuple[float, ...]:
        return self._loss_history

    @property
    def training_triples(self) -> Tuple[CanonicalTriple, ...]:
        return self._training_triples

    def _require_fitted(self) -> _TransEModel:
        if self._model is None:
            raise RuntimeError("fit or load the TransE model before embedding")
        return self._model

    def _indexed_training_triples(self, triples: Sequence[CanonicalTriple]) -> Tensor:
        return torch.tensor(
            [
                (
                    self._entity_to_index[self._aliases.get(triple.head, triple.head)],
                    self._relation_to_index[triple.relation],
                    self._entity_to_index[self._aliases.get(triple.tail, triple.tail)],
                )
                for triple in triples
            ],
            dtype=torch.long,
        )

    def _sample_negative(
        self,
        positive: Tuple[int, int, int],
        known: set,
        generator: torch.Generator,
    ) -> Tuple[int, int, int]:
        entity_count = len(self._entity_ids)
        if entity_count < 2:
            raise ValueError("negative sampling requires at least two entities")
        head, relation, tail = positive
        corrupt_head = bool(
            torch.rand((), generator=generator).item()
            < self.config.corrupt_head_probability
        )
        sides = (True, False) if corrupt_head else (False, True)
        for use_head in sides:
            # Drawing a full permutation per triple is quadratic for sparse logs.
            # Try uniform proposals first, then exhaust the vocabulary if dense.
            def candidates():
                if entity_count > 1024:
                    yield from torch.randint(
                        entity_count, (8,), generator=generator
                    ).tolist()
                yield from torch.randperm(entity_count, generator=generator).tolist()

            for candidate in candidates():
                proposal = (
                    (candidate, relation, tail)
                    if use_head
                    else (head, relation, candidate)
                )
                if proposal not in known:
                    return proposal
        raise ValueError("no valid negative triple exists for the training vocabulary")

    def fit(
        self,
        training_triples: Union[CanonicalGraph, Iterable[TripleLike]],
        *,
        entity_aliases: Optional[Mapping[str, str]] = None,
    ) -> Tuple[float, ...]:
        """Fit on the supplied training triples exactly once.

        A second call is rejected so evaluation code cannot accidentally learn
        a new vocabulary or coordinate system from test data.
        """

        if self.is_fitted:
            raise RuntimeError(
                "TransEEmbedder is already fitted; create a new instance"
            )
        triples = _coerce_triples(training_triples)
        if entity_aliases:
            train_ids = {v for triple in triples for v in (triple.head, triple.tail)}
            if not train_ids.issuperset(entity_aliases):
                raise ValueError("Entity aliases must refer to training nodes")
            for key, alias in entity_aliases.items():
                if (
                    not isinstance(alias, str)
                    or not re.fullmatch(
                        r"(process|file|socket):sha256-[0-9a-f]{64}", alias
                    )
                    or alias.split(":", 1)[0] != key.split(":", 1)[0]
                ):
                    raise ValueError("Invalid training entity alias")
            self._aliases = dict(entity_aliases)
            triples = _coerce_triples(
                (
                    self._aliases.get(t.head, t.head),
                    t.relation,
                    self._aliases.get(t.tail, t.tail),
                )
                for t in triples
            )
        entities = sorted(
            {triple.head for triple in triples} | {triple.tail for triple in triples}
        )
        relations = sorted({triple.relation for triple in triples})
        self._entity_ids = tuple(entities)
        self._relation_ids = tuple(relations)
        self._entity_to_index = MappingProxyType(
            {entity: index for index, entity in enumerate(entities)}
        )
        self._relation_to_index = MappingProxyType(
            {relation: index for index, relation in enumerate(relations)}
        )
        self._training_triples = triples

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        device = torch.device(self.config.device)
        # Embedding constructors touch the global RNG. fork_rng contains that
        # effect; explicit tensors above still use the task-local generator.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            model = _TransEModel(
                len(entities), len(relations), self.config, generator
            ).to(device)
        indexed_cpu = self._indexed_training_triples(triples)
        known = {tuple(row) for row in indexed_cpu.tolist()}
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        history = []
        for _epoch in range(self.config.epochs):
            permutation = torch.randperm(len(triples), generator=generator)
            epoch_loss = 0.0
            epoch_examples = 0
            for offset in range(0, len(triples), self.config.batch_size):
                selection = permutation[offset : offset + self.config.batch_size]
                positives_cpu = indexed_cpu[selection]
                negatives = [
                    self._sample_negative(tuple(positive), known, generator)
                    for positive in positives_cpu.tolist()
                    for _ in range(self.config.negatives_per_positive)
                ]
                positive_batch = positives_cpu.repeat_interleave(
                    self.config.negatives_per_positive, dim=0
                ).to(device)
                negative_batch = torch.tensor(
                    negatives, dtype=torch.long, device=device
                )
                optimizer.zero_grad(set_to_none=True)
                positive_scores = model.scores(positive_batch, self.config.p_norm)
                negative_scores = model.scores(negative_batch, self.config.p_norm)
                loss = functional.relu(
                    self.config.margin + positive_scores - negative_scores
                ).mean()
                loss.backward()
                optimizer.step()
                if self.config.normalize_entities:
                    with torch.no_grad():
                        model.entities.weight.copy_(
                            functional.normalize(model.entities.weight, p=2, dim=1)
                        )
                examples = len(positive_batch)
                epoch_loss += float(loss.detach().cpu()) * examples
                epoch_examples += examples
            history.append(epoch_loss / epoch_examples)
        model.requires_grad_(False).eval()
        self._model = model
        self._loss_history = tuple(history)
        return self._loss_history

    def lookup_entity(self, node, attributes):
        """Resolve a node to a frozen row without merging its graph identity."""
        # An explicit name/path takes precedence if a source reuses a raw ID.
        if node.id in self._aliases and attributes:
            semantic = semantic_id(node.type.value, attributes)
            if semantic and semantic != self._aliases[node.id]:
                return semantic if semantic in self._entity_to_index else None
        key = self._aliases.get(node.id, node.id)
        if key in self._entity_to_index:
            return key
        key = semantic_id(node.type.value, attributes, node.raw_id)
        if key in self._entity_to_index:
            return key
        # Report node IDs have their own namespace even for a known name.
        raw = stable_entity_id(node.raw_id, node.type)
        return raw if raw in self._entity_to_index else None

    @cached_property
    def _centroids(self):
        model = self._require_fitted()
        groups = {}
        for idx, key in enumerate(self.entity_ids):
            groups.setdefault(key.split(":")[-2] if ":" in key else "", []).append(idx)
        values = model.entities.weight.detach().cpu()
        centroids = {kind: values[indices].mean(0) for kind, indices in groups.items()}
        return centroids, values.mean(0), model.relations.weight.detach().cpu().mean(0)

    def unseen_entity(self, kind: str) -> Tensor:
        """No fitting at inference. Fall back to the training type or overall mean."""
        types, mean, _ = self._centroids
        return types.get(kind, mean).clone()

    def unseen_relation(self) -> Tensor:
        return self._centroids[2].clone()

    def entity_vectors(self, entity_ids: Optional[Iterable[str]] = None) -> Tensor:
        model = self._require_fitted()
        requested = self._entity_ids if entity_ids is None else tuple(entity_ids)
        try:
            indices = [
                self._entity_to_index[self._aliases.get(str(entity), str(entity))]
                for entity in requested
            ]
        except KeyError as error:
            raise KeyError(
                f"entity was not present in training: {error.args[0]!r}"
            ) from error
        with torch.no_grad():
            return model.entities.weight[indices].detach().cpu().clone()

    def relation_vectors(self, relation_ids: Optional[Iterable[str]] = None) -> Tensor:
        model = self._require_fitted()
        requested = (
            self._relation_ids
            if relation_ids is None
            else tuple(canonical_relation(item) for item in relation_ids)
        )
        try:
            indices = [self._relation_to_index[relation] for relation in requested]
        except KeyError as error:
            raise KeyError(
                f"relation was not present in training: {error.args[0]!r}"
            ) from error
        with torch.no_grad():
            return model.relations.weight[indices].detach().cpu().clone()

    def embed_nodes(self) -> Mapping[str, Tensor]:
        vectors = self.entity_vectors()
        return MappingProxyType(
            {entity: vectors[index] for index, entity in enumerate(self._entity_ids)}
        )

    def embed_edges(self) -> Mapping[str, Tensor]:
        vectors = self.relation_vectors()
        return MappingProxyType(
            {
                relation: vectors[index]
                for index, relation in enumerate(self._relation_ids)
            }
        )

    def score(self, triples: Iterable[TripleLike]) -> Tensor:
        model = self._require_fitted()
        normalized = _coerce_triples(triples)
        try:
            indexed = torch.tensor(
                [
                    (
                        self._entity_to_index[
                            self._aliases.get(triple.head, triple.head)
                        ],
                        self._relation_to_index[triple.relation],
                        self._entity_to_index[
                            self._aliases.get(triple.tail, triple.tail)
                        ],
                    )
                    for triple in normalized
                ],
                dtype=torch.long,
                device=torch.device(self.config.device),
            )
        except KeyError as error:
            raise KeyError(
                f"score input contains an item absent from training: {error.args[0]!r}"
            ) from error
        with torch.no_grad():
            return model.scores(indexed, self.config.p_norm).detach().cpu()

    def save(self, path: Union[str, Path]) -> None:
        model = self._require_fitted()
        state = {
            "version": self.STATE_VERSION,
            "config": asdict(self.config),
            "entity_ids": self._entity_ids,
            "aliases": self._aliases,
            "relation_ids": self._relation_ids,
            "training_triples": [
                (triple.head, triple.relation, triple.tail)
                for triple in self._training_triples
            ],
            "loss_history": self._loss_history,
            "model_state": {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            },
        }
        torch.save(state, Path(path))

    @classmethod
    def load(
        cls, path: Union[str, Path], *, device: Optional[str] = None
    ) -> "TransEEmbedder":
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        if state.get("version") != cls.STATE_VERSION:
            raise ValueError("unsupported TransE state version")
        config = TransEConfig(**state["config"])
        if device is not None:
            config = replace(config, device=device)
        instance = cls(config)
        instance._entity_ids = tuple(state["entity_ids"])
        instance._aliases = dict(state.get("aliases", {}))
        instance._relation_ids = tuple(state["relation_ids"])
        instance._entity_to_index = MappingProxyType(
            {value: index for index, value in enumerate(instance._entity_ids)}
        )
        instance._relation_to_index = MappingProxyType(
            {value: index for index, value in enumerate(instance._relation_ids)}
        )
        instance._training_triples = tuple(
            CanonicalTriple(*triple) for triple in state["training_triples"]
        )
        instance._loss_history = tuple(float(value) for value in state["loss_history"])
        generator = torch.Generator(device="cpu")
        generator.manual_seed(config.seed)
        with torch.random.fork_rng(devices=[]):
            model = _TransEModel(
                len(instance._entity_ids),
                len(instance._relation_ids),
                config,
                generator,
            )
        model.load_state_dict(state["model_state"])
        instance._model = (
            model.to(torch.device(config.device)).requires_grad_(False).eval()
        )
        return instance


__all__ = ["TransEConfig", "TransEEmbedder"]
