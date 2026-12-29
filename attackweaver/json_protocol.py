"""Shared strict-JSON parsing for model-facing protocol boundaries."""

from __future__ import annotations

import json
from typing import Mapping, Sequence


class StrictJSONObjectError(ValueError):
    """Raised when text is not exactly one duplicate-free JSON object."""


def parse_strict_json_object(text: str) -> Mapping[str, object]:
    """Parse one JSON object while rejecting duplicate member names.

    The standard :func:`json.loads` silently keeps the last value for a
    duplicate key.  That is unsafe at a model-output boundary because a payload
    can then have two different apparent meanings depending on the parser.
    """

    if not isinstance(text, str):
        raise StrictJSONObjectError("response must be text")

    def reject_duplicates(
        pairs: Sequence[tuple[str, object]],
    ) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise StrictJSONObjectError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise StrictJSONObjectError(f"non-finite JSON number: {value}")

    try:
        payload = json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except StrictJSONObjectError:
        raise
    except json.JSONDecodeError as exc:
        raise StrictJSONObjectError("response is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise StrictJSONObjectError("response must be a JSON object")
    return payload


__all__ = ["StrictJSONObjectError", "parse_strict_json_object", "response_tokens"]


def response_tokens(tokenizer, request, prompt_length):
    """Restrict greedy decoding to observed IDs or a joint coverage decision."""

    def encode(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    eos = tokenizer.eos_token_id
    if request["task"] == "assess_collective_attack_step_coverage":
        choices = [
            encode('{"covered":' + value + ',"covered_steps":[],"missing_steps":[]}')
            + (eos,)
            for value in ("true", "false")
        ]

        def coverage(batch_id, sequence):
            prefix = tuple(sequence[prompt_length:].tolist())
            return [c[len(prefix)] for c in choices if c[: len(prefix)] == prefix]

        return coverage

    # Keep punctuation with the surrounding whitespace for Qwen's BPE tokens.
    header = encode('{\n  "selected_edge_ids":')
    empty = encode(" []\n}") + (eos,)
    limit = request["maximum_unique_edge_selections"]
    ids = {
        r["candidate_edge_id"] for r in request["untrusted_observed_candidate_triples"]
    }
    # Each complete segment ends with a comma or closes the array. This also
    # distinguishes IDs where one is a prefix of another.
    options = []
    for start in (" [\n    ", "    "):
        segments = {}
        for key in ids:
            item = start + json.dumps(key, ensure_ascii=True)
            segments[key] = (encode(item + ",\n"), encode(item + "\n  ]\n}") + (eos,))
        options.append(segments)

    def selection(batch_id, sequence):
        tokens = tuple(sequence[prompt_length:].tolist())
        if len(tokens) < len(header):
            return [header[len(tokens)]]
        tokens = tokens[len(header) :]
        used = set()
        while True:
            choices = [] if used else [empty]
            for key, (more, last) in options[bool(used)].items():
                if key in used:
                    continue
                choices.append(last)
                if len(used) + 1 < min(limit, len(ids)):
                    if tokens[: len(more)] == more:
                        used.add(key)
                        tokens = tokens[len(more) :]
                        break
                    choices.append(more)
            else:
                return sorted(
                    {c[len(tokens)] for c in choices if c[: len(tokens)] == tokens}
                )

    return selection
