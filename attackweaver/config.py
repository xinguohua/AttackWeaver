"""AttackWeaver model, partition and search parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PartitionConfig:
    """Leiden resolution γ and base weight for process collaboration."""

    seed: int
    gamma: float = 1.0
    base_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.gamma <= 0:
            raise ValueError("gamma must be positive")
        if self.base_weight <= 0:
            raise ValueError("base_weight must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an explicit integer")


@dataclass(frozen=True)
class MatchingConfig:
    layers: int = 5
    node_state_dim: int = 32
    edge_state_dim: int = 16
    selection_weight: float = 0.3
    match_threshold: float = 0.4
    gumbel_temperature: Optional[float] = None
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.layers != 5:
            raise ValueError("the encoder uses five layers")
        if self.node_state_dim != 32 or self.edge_state_dim != 16:
            raise ValueError("state dimensions must be node=32, edge=16")
        if self.selection_weight < 0:
            raise ValueError("selection_weight must be non-negative")
        if not 0 < self.match_threshold < 1:
            raise ValueError("match_threshold must lie in (0, 1)")
        if self.gumbel_temperature is not None and self.gumbel_temperature <= 0:
            raise ValueError("gumbel_temperature must be positive when specified")

    def require_training_temperature(self) -> float:
        if self.gumbel_temperature is None:
            raise ValueError("For training, set gumbel_temperature explicitly.")
        return self.gumbel_temperature


@dataclass(frozen=True)
class ReasoningConfig:
    top_k: int = 7
    max_depth: int = 6
    selection_input_tokens: int = 30_720  # net of reserved generation space

    def __post_init__(self) -> None:
        if (
            type(self.selection_input_tokens) is not int
            or self.selection_input_tokens <= 0
        ):
            raise ValueError("selection_input_tokens must be a positive integer")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or self.max_depth <= 0
        ):
            raise ValueError("max_depth must be a positive integer")
