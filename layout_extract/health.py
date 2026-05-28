"""Per-field population health.

Computes the FieldPopulationReport for each field in the corpus and routes
`null_unresolved` cells to either `PARSE_FAILURE` (when the field is
required) or `CORPUS_GAP` (when the field is nullable AND the corpus-wide
fill rate is at or below the policy's `gap_floor` for that field).

`gap_floor` is read from the per-field extract_policy. Never hardcoded here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Protocol

from field_schema.contract import SchemaContract
from layout_extract.corpus_graph import CorpusGraph
from layout_extract.slot import FieldSlot


class GapFloorLookup(Protocol):
    def gap_floor_for(self, field_id: str) -> float: ...


@dataclass(frozen=True)
class FieldPopulationReport:
    field_id: str
    nullable: bool
    required: bool
    n_total: int
    n_filled: int
    n_null_inferred: int
    n_null_unresolved: int
    n_external_needed: int
    fill_rate: float
    gap_floor_used: float
    routed_status_counts: dict[str, int] = field(default_factory=dict)


def _route_unresolved(
    slot: FieldSlot,
    *,
    nullable: bool,
    required: bool,
    fill_rate: float,
    gap_floor: float,
) -> str:
    """Route a `null_unresolved` slot to a population-aware bucket.

      - required or non-nullable + unresolved → PARSE_FAILURE (we MUST have it)
      - nullable + corpus-wide low fill        → CORPUS_GAP   (the corpus mostly
                                                              doesn't disclose this)
      - nullable + corpus-wide high fill       → DOCUMENT_GAP (this specific
                                                              doc just doesn't
                                                              disclose it; not a
                                                              parse failure)
    """
    if slot.status != "null_unresolved":
        return slot.status
    if not nullable or required:
        return "PARSE_FAILURE"
    if fill_rate <= gap_floor:
        return "CORPUS_GAP"
    return "DOCUMENT_GAP"


def compute_field_health(
    corpus: CorpusGraph,
    *,
    gap_floor_lookup: GapFloorLookup,
) -> list[FieldPopulationReport]:
    reports: list[FieldPopulationReport] = []
    for fid in corpus.field_ids():
        try:
            sf = corpus.schema.by_name(fid)
        except KeyError:
            continue
        slots = corpus.slots_for(fid)
        if not slots:
            continue
        counts = Counter(s.status for s in slots)
        n_total = len(slots)
        n_filled = counts.get("filled", 0)
        fill_rate = n_filled / n_total if n_total else 0.0
        gap_floor = float(gap_floor_lookup.gap_floor_for(fid))
        routed: Counter = Counter()
        for s in slots:
            routed[_route_unresolved(
                s,
                nullable=sf.nullable,
                required=sf.required,
                fill_rate=fill_rate,
                gap_floor=gap_floor,
            )] += 1
        reports.append(
            FieldPopulationReport(
                field_id=fid,
                nullable=sf.nullable,
                required=sf.required,
                n_total=n_total,
                n_filled=n_filled,
                n_null_inferred=counts.get("null_inferred", 0),
                n_null_unresolved=counts.get("null_unresolved", 0),
                n_external_needed=counts.get("external_needed", 0),
                fill_rate=fill_rate,
                gap_floor_used=gap_floor,
                routed_status_counts=dict(routed),
            )
        )
    return reports
