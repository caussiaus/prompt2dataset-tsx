"""FieldSlot — the per-(doc, field) extraction unit.

Evidence is preserved as references (block IDs + trace pointers). Optionally
reports ``precision`` / ``recall`` with exported ``confidence`` as their geometric
mean when both are calibrated; otherwise callers may mirror legacy semantics by
keeping ``confidence`` authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, Literal

SlotStatus = Literal["filled", "null_inferred", "null_unresolved", "external_needed"]


def geometric_confidence(precision: float, recall: float) -> float:
    return sqrt(max(1e-9, float(precision)) * max(1e-9, float(recall)))  # structural-const: geo-mean epsilon


@dataclass(frozen=True)
class FieldSlot:
    doc_id: str
    field_id: str
    value: Any
    confidence: float
    status: SlotStatus
    evidence_block_ids: tuple[str, ...] = ()
    reasoning_trace_id: str = ""
    hop_count: int = 0
    wonder_round: int = 0
    extracted_at: str = ""
    precision: float = 1.0
    recall: float = 1.0
    policy_hop_radius: int = 0
    wonder_triggered_post_round0: bool = False
    mesh_final_role: str = "contributor"
    salvage_flags: tuple[str, ...] = ()
    finalize_downgraded: bool = False
    promoted_null_inferred_to_wonder: bool = False

    def is_filled(self) -> bool:
        return self.status == "filled"

    def needs_wonder(self) -> bool:
        return self.status == "null_unresolved"

    def is_null(self) -> bool:
        return self.status in ("null_inferred", "null_unresolved", "external_needed")

    def confidence_geometric(self) -> float:
        return geometric_confidence(self.precision, self.recall)
