"""Offline demonstration and local structured generation."""

from __future__ import annotations
import json
import sys
import torch
from pathlib import Path
from typing import Mapping, Sequence, Tuple
from .json_protocol import parse_strict_json_object, response_tokens
from .prompts import build_coverage_messages, build_selection_messages, chat_prefix
from .reasoning import (
    CoverageDecision,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningContextError,
    ReasoningPath,
)


class BackendResponseError(ValueError):
    """A model response did not match the candidate or coverage schema."""


class DeterministicScoreBackend:
    """Offline backend that deterministically prioritizes evidence scores.

    ``required_relations`` is a small test/offline coverage contract: each item
    is considered a report step and is covered when at least one returned path
    contains an observed edge with that relation.  With no requirements the
    backend never claims semantic coverage.
    """

    uses_prompt = False

    def __init__(self, required_relations: Sequence[str] = ()) -> None:
        relations = tuple(required_relations)
        if not all(isinstance(relation, str) and relation for relation in relations):
            raise ValueError("required_relations must contain non-empty strings")
        if len(set(relations)) != len(relations):
            raise ValueError("required_relations must be unique")
        self.required_relations = relations

    def select_candidates(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        candidates: Sequence[PathExtensionCandidate],
        limit: int,
    ) -> Sequence[str]:
        del report, paths

        def rank(
            candidate: PathExtensionCandidate,
        ) -> Tuple[float, int, float, str, str, Tuple[str, ...], str, str]:
            triple = candidate.traversal.triple
            missing_timestamp = 1 if triple.timestamp is None else 0
            timestamp = 0.0 if triple.timestamp is None else triple.timestamp
            return (
                -float(triple.score),
                missing_timestamp,
                timestamp,
                triple.edge_id,
                candidate.parent_path.anchor_id,
                candidate.parent_path.edge_ids,
                candidate.traversal.traverse_to,
                candidate.traversal.direction,
            )

        selected = []
        seen = set()
        for candidate in sorted(candidates, key=rank):
            if candidate.edge_id in seen:
                continue
            seen.add(candidate.edge_id)
            selected.append(candidate.edge_id)
            if len(selected) == limit:
                break
        return tuple(selected)

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        del report
        if not self.required_relations:
            return CoverageDecision(False)
        present_relations = {
            observed[edge_id].relation for path in paths for edge_id in path.edge_ids
        }
        covered_steps = tuple(
            relation
            for relation in self.required_relations
            if relation in present_relations
        )
        missing_steps = tuple(
            relation
            for relation in self.required_relations
            if relation not in present_relations
        )
        return CoverageDecision(
            covered=not missing_steps,
            covered_steps=covered_steps,
            missing_steps=missing_steps,
        )


def load_local_model(model_path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    # Older Metal backends cannot load Qwen BF16 tensors.
    options = (
        {"torch_dtype": torch.float32, "attn_implementation": "eager"}
        if torch.device(device).type == "mps"
        else {"torch_dtype": "auto"}
    )
    if sys.platform == "darwin" and torch.device(device).type == "cpu":
        options["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, **options
    )
    return tokenizer, model


class LocalBackend:
    """Lazy local Qwen generation, optionally with a PEFT adapter."""

    def __init__(self, model_path, adapter=None, device="cpu", constrained=False):
        if not Path(model_path).is_dir():
            raise FileNotFoundError(f"Local model directory missing: {model_path}")
        if adapter and not Path(adapter).is_dir():
            raise FileNotFoundError(f"Local LoRA adapter missing: {adapter}")
        self.tokenizer, model = load_local_model(model_path, device)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        self.model = model.to(device).eval()
        self.constrained = constrained
        self.device = device
        self.selection_input_tokens = self.model.config.max_position_embeddings - 1024

    def _encode(self, messages):
        text = chat_prefix(self.tokenizer, messages)
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt")

    def selection_tokens(self, messages):
        return self._encode(messages)["input_ids"].shape[-1]

    @torch.inference_mode()
    def _complete(self, messages):
        encoded = self._encode(messages).to(self.device)
        n = encoded["input_ids"].shape[-1]
        if n + 1024 > self.model.config.max_position_embeddings:
            raise ReasoningContextError("Evidence exceeds local model context")
        constraint = (
            response_tokens(self.tokenizer, json.loads(messages[-1]["content"]), n)
            if self.constrained
            else None
        )
        result = self.model.generate(
            prefix_allowed_tokens_fn=constraint,
            **encoded,
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            max_new_tokens=1024,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return parse_strict_json_object(
            self.tokenizer.decode(result[0, n:], skip_special_tokens=True)
        )

    def select_candidates(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        candidates: Sequence[PathExtensionCandidate],
        limit: int,
    ) -> Sequence[str]:
        payload = self._complete(
            build_selection_messages(report, paths, candidates, limit)
        )
        if set(payload) != {"selected_edge_ids"}:
            raise BackendResponseError("selection response has an invalid schema")
        edge_ids = payload["selected_edge_ids"]
        if not isinstance(edge_ids, list) or not all(
            isinstance(edge_id, str) and edge_id for edge_id in edge_ids
        ):
            raise BackendResponseError("selected_edge_ids must be a JSON string array")
        if len(edge_ids) != len(set(edge_ids)):
            raise BackendResponseError("selected_edge_ids must be unique")
        if len(edge_ids) > limit:
            raise BackendResponseError("selection exceeds the requested global limit")
        allowed = {candidate.edge_id for candidate in candidates}
        if not set(edge_ids).issubset(allowed):
            raise BackendResponseError(
                "selection contains an unknown candidate edge ID"
            )
        return edge_ids

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        payload = self._complete(build_coverage_messages(report, paths, observed))
        if set(payload) != {"covered", "covered_steps", "missing_steps"}:
            raise BackendResponseError("coverage response has an invalid schema")
        if not isinstance(payload["covered"], bool):
            raise BackendResponseError("covered must be a JSON boolean")
        if not isinstance(payload["covered_steps"], list) or not isinstance(
            payload["missing_steps"], list
        ):
            raise BackendResponseError("coverage step fields must be JSON arrays")
        if not all(
            isinstance(item, str)
            for item in payload["covered_steps"] + payload["missing_steps"]
        ):
            raise BackendResponseError("coverage steps must contain text")
        return CoverageDecision(
            covered=payload["covered"],
            covered_steps=tuple(payload["covered_steps"]),
            missing_steps=tuple(payload["missing_steps"]),
        )
