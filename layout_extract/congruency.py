"""Emergent congruency scoring.

For each (field_id, doc_a, doc_b) pair where both slots are filled, write a
graph edge with type:
  - CORROBORATES  if values agree (enums/booleans/numbers within the
                  per-field policy tolerance, or text reasoning-trace
                  embeddings cross the policy threshold)
  - CONTRADICTS   if values are present and disagree
  - UNRESOLVED    if the comparison is too ambiguous (text similarity
                  between the agreement and disagreement bands)

Additional typed sub-edges are written for numeric fields:
  - MAGNITUDE_CONTRADICTION   if both values are numeric but differ by >10x
                              — strong signal of unit mismatch (t vs kt vs Mt)
                              or picking up different rows in the same table

All thresholds — including the numeric relative tolerance — are READ from
the per-field `FieldPolicy` via the `PolicyLookup` protocol. Nothing in
this module is a decision boundary.
"""

from __future__ import annotations

import math
from typing import Callable, Protocol

from field_schema.contract import SchemaField
from layout_extract.corpus_graph import CorpusGraph
from layout_extract.slot import FieldSlot

# structural-const: log10 ratio above which a numeric pair is a magnitude contradiction
# log10(10) = 1.0, so this means values differ by more than 10x
_MAGNITUDE_CONTRADICTION_LOG10_THRESHOLD: float = 1.0


class PolicyLookup(Protocol):
    """Subset of `dataset_studio.extract_policy.PolicyStore` that this module reads."""

    def threshold_for(self, field_id: str) -> float: ...
    def numeric_tolerance_for(self, field_id: str) -> float: ...


def _numbers_close(a: object, b: object, *, rel_tol: float) -> bool | None:
    """True/False if both values are numeric (within `rel_tol`); None otherwise.

    `rel_tol` is supplied by the per-field policy, never hardcoded here.
    """
    try:
        fa, fb = float(a), float(b)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if fa == fb:
        return True
    largest = max(abs(fa), abs(fb))
    if largest == 0:
        return False
    return abs(fa - fb) / largest <= rel_tol


def _is_magnitude_contradiction(a: object, b: object) -> bool:
    """True if both are numeric and differ by more than _MAGNITUDE_CONTRADICTION_LOG10_THRESHOLD.

    Catches unit-prefix errors (t vs kt, kt vs Mt) that fall through the
    normal CONTRADICTS classification but indicate a structural traversal problem:
    the system is reading from different scales of the same underlying table.
    """
    try:
        fa, fb = float(a), float(b)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if fa == 0 or fb == 0:
        return False
    log_ratio = abs(math.log10(abs(fa)) - math.log10(abs(fb)))
    return log_ratio >= _MAGNITUDE_CONTRADICTION_LOG10_THRESHOLD


def _enum_or_bool_compare(a: object, b: object) -> bool:
    return str(a).strip().lower() == str(b).strip().lower()


def _text_similarity_default(a: str, b: str) -> float:
    """Naive Jaccard fallback for when no embedding function is supplied."""
    ta = {t for t in a.lower().split() if len(t) >= 3}
    tb = {t for t in b.lower().split() if len(t) >= 3}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _classify_pair(
    field: SchemaField,
    a: FieldSlot,
    b: FieldSlot,
    *,
    threshold: float,
    numeric_tolerance: float,
    text_similarity: Callable[[str, str], float],
) -> str:
    """Classify a slot pair as CORROBORATES, CONTRADICTS, MAGNITUDE_CONTRADICTION, or UNRESOLVED.

    MAGNITUDE_CONTRADICTION is a sub-type of CONTRADICTS for numeric fields where
    both values are present but differ by >10x — strongly suggesting a unit-prefix
    error or different-scale table selection (the graph traversal went wrong in
    a patterned, diagnosable way).
    """
    if not (a.is_filled() and b.is_filled()):
        return "UNRESOLVED"

    if field.has_enum() or field.physical_type == "bool":
        return "CORROBORATES" if _enum_or_bool_compare(a.value, b.value) else "CONTRADICTS"

    num = _numbers_close(a.value, b.value, rel_tol=numeric_tolerance)
    if num is not None:
        if num:
            return "CORROBORATES"
        # Both numeric but not close — check if it's a magnitude contradiction
        if _is_magnitude_contradiction(a.value, b.value):
            return "MAGNITUDE_CONTRADICTION"
        return "CONTRADICTS"

    sim = text_similarity(str(a.value), str(b.value))
    if sim >= threshold:
        return "CORROBORATES"
    if sim <= threshold * threshold:  # quadratic falloff defines the lower band
        return "CONTRADICTS"
    return "UNRESOLVED"


def write_congruency_edges(
    corpus: CorpusGraph,
    *,
    policy_lookup: PolicyLookup,
    text_similarity: Callable[[str, str], float] | None = None,
) -> int:
    """Write CORROBORATES / CONTRADICTS / UNRESOLVED edges between slot nodes.

    Returns the number of edges written.
    """
    sim_fn = text_similarity or _text_similarity_default
    written = 0
    for fid in corpus.field_ids():
        try:
            field = corpus.schema.by_name(fid)
        except KeyError:
            continue
        threshold = float(policy_lookup.threshold_for(fid))
        numeric_tolerance = float(policy_lookup.numeric_tolerance_for(fid))
        slots = corpus.slots_for(fid)
        for i, a in enumerate(slots):
            for b in slots[i + 1 :]:
                edge_type = _classify_pair(
                    field, a, b,
                    threshold=threshold,
                    numeric_tolerance=numeric_tolerance,
                    text_similarity=sim_fn,
                )
                a_id = f"slot::{a.doc_id}::{a.field_id}"
                b_id = f"slot::{b.doc_id}::{b.field_id}"
                corpus.graph.add_edge(a_id, b_id, type=edge_type)
                corpus.graph.add_edge(b_id, a_id, type=edge_type)
                written += 2
    return written
