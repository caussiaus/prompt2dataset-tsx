"""FindingNode — what the wonder resolver writes back to the graph.

A FindingNode is a thin reference: doc_id + field_id + a list of block IDs
the resolver located + a short note. The originating FieldChatState reads
it on its next invocation as `finding_block_ids`. The resolver does NOT
write a value into the FindingNode; the agent decides what the value is
in its second invocation, with the new evidence in scope.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from dataclasses import asdict, dataclass, field


def _now() -> str:
    return _dt.datetime.utcnow().isoformat() + "Z"


def _content_hash(parts: tuple[object, ...]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class FindingNode:
    id: str
    doc_id: str
    field_id: str
    run_id: str
    block_ids: tuple[str, ...]
    note: str = ""
    created_at: str = field(default_factory=_now)

    @staticmethod
    def make_id(doc_id: str, field_id: str, run_id: str, block_ids: tuple[str, ...]) -> str:
        return _content_hash((doc_id, field_id, run_id, tuple(block_ids)))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["block_ids"] = list(d["block_ids"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FindingNode":
        """Round-trip from `to_dict` output. Coerces `block_ids` back to tuple."""
        d = dict(d)
        d["block_ids"] = tuple(d.get("block_ids", ()))
        return cls(**d)
