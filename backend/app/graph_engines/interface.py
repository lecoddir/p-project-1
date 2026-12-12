"""Input-only, immutable graph contract. No dataset paths or scoring labels."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol


def freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class Turn:
    session_id: str
    turn_id: str
    question: str
    answer: str
    title: str = ""
    summary: str = ""


@dataclass(frozen=True)
class EngineRequest:
    session_id: str
    turn_id: str
    question: str
    answer: str
    prefix: tuple[Turn, ...] = ()
    previous_graph: tuple[Mapping, ...] = ()
    metadata: Mapping | None = None
    metadata_mode: str = "replay"
    quote: Mapping | None = None
    config: Mapping = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "prefix", tuple(self.prefix))
        for name in ("previous_graph", "metadata", "quote", "config"):
            object.__setattr__(self, name, freeze(getattr(self, name)))
        if not all(type(x) is str for x in (self.session_id, self.turn_id, self.question, self.answer)):
            raise TypeError("graph input requires string identifiers and Q/A")
        ids = [t.turn_id for t in self.prefix]
        if any(t.session_id != self.session_id for t in self.prefix) or len(set(ids)) != len(ids) or self.turn_id in ids:
            raise ValueError("prefix must contain distinct preceding turns of this session")
        if self.metadata_mode not in ("replay", "service", "import"):
            raise ValueError("unknown metadata mode")


class GraphEngine(Protocol):
    engine_id: str

    async def predict(self, request: EngineRequest) -> dict: ...
