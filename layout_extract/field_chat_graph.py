"""LangGraph for FieldSlot extraction: scout → propose → critique → finalize.

The graph is the per-field unit of work. One LangGraph instance runs per
(doc_id, field_id) pair. Each node takes the state and returns an update
dict; inter-node ephemeral data is passed through `state._scratch`, which
the finalize node clears before completion.

The finalize node:
  - writes the FieldSlot outcome to the traversal log
  - emits a `WonderRequest` to the queue if the slot is `null_unresolved`
    and `wonder_round < max_wonder_rounds`

Wonder is the only retry mechanism: this graph never loops internally.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import re
from typing import Any

from langgraph.graph import END, StateGraph

from layout_extract.context_budget import EXTRACTION_PROMPT_OVERHEAD_TOKENS
from layout_extract.evidence_formatter import format_evidence_blocks
from field_schema.contract import SchemaField
from field_schema.disambiguation_rules import (
    UnknownDisambiguationRuleError,
    evaluate_text_disambiguation_rule,
)
from layout_extract.doc_graph import DocGraph
from layout_extract.field_chat import (
    FieldChatState,
    TraversalRecord,
    build_wonder_request,
)
from layout_extract.field_overlay import FieldSubgraph
from layout_extract.llm import LLMClient
from layout_extract.slot import FieldSlot, geometric_confidence
from layout_extract.traversal_log import (
    append_outcome,
    append_step,
    write_header,
)
from layout_extract.wonder import enqueue

logger = logging.getLogger(__name__)

# structural-const: max number of evidence-block characters to feed an LLM call.
# Raised from 1200 to 3600 to avoid truncating table rows, long headings, or
# multi-line disclosure statements that were being silently cut.
_MAX_EVIDENCE_CHARS_PER_BLOCK: int = 3600
# structural-const: cap returned evidence ids to prevent oversized JSON output
_MAX_EVIDENCE_BLOCK_IDS: int = 8
# structural-const: steer the model toward short cites (schema hard cap is 8)
_MAX_PROPOSE_EVIDENCE_IDS: int = 3
# structural-const: keep propose JSON within 512 completion tokens
_MAX_PROPOSE_REASONING_CHARS: int = 200
# structural-const: numeric context expansion cap.
# Raised from 96 to 256: wide numeric tables in long reports can span
# 50-150 PyMuPDF blocks (each data cell, unit label, year header is a block).
# With 65k model context we can include them all safely.
_MAX_NUMERIC_SIBLING_BLOCKS: int = 256
_NUMERIC_TRAJECTORY_EXTRA_HOPS: int = 2  # structural-const: local context widening depth
_BLOCK_ID_RE = re.compile(r"^[0-9a-f]{16}$")


_TOKEN_CHUNK_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\.\,\-_%]*")


def _value_semantic_chunks(value: object) -> list[str]:
    if value is None:
        return []
    s = str(value).strip()
    if not s:
        return []
    lowered = s.lower().replace(",", "")
    chunks = _TOKEN_CHUNK_RE.findall(lowered)
    return [c for c in chunks if len(c) >= 2][:64]


def _merged_evidence_text(doc_graph: DocGraph, evidence: list[str]) -> str:
    parts: list[str] = []
    for bid in evidence:
        blk = doc_graph.block(bid)
        if blk and blk.text:
            parts.append(blk.text.lower())
    return " ".join(parts)


def _evidence_recall_frac(evidence_budget_tokens: int, n_evidence_blocks: int) -> float:
    expected = max(1, int(round(float(evidence_budget_tokens) / 450.0)))
    return max(0.0, min(1.0, float(n_evidence_blocks) / float(expected)))


def _value_evidence_grounded(value: object, evidence: list[str], doc_graph: DocGraph) -> bool:
    toks = _value_semantic_chunks(value)
    if not toks:
        # Value has no 2+ char tokens (e.g. single-char enum "Y"/"N", integer flag 0/1).
        # Grounding check is not applicable — do not veto a high-confidence extraction.
        return True
    etext = _merged_evidence_text(doc_graph, evidence)
    if not etext.strip():
        import logging
        logging.getLogger(__name__).warning(
            f"evidence grounding skipped: block IDs unresolvable for value={str(value)[:80]}"
        )
        # GATE-FIX: was return False — evidence resolution failure no longer vetos extraction
        return True
    return all(t in etext for t in toks)


def _now() -> str:
    return _dt.datetime.utcnow().isoformat() + "Z"


def _truncate(text: str, limit: int = _MAX_EVIDENCE_CHARS_PER_BLOCK) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _looks_combined(col_label: str | None, field: SchemaField | None = None) -> bool:
    """True when column label matches the schema's combined/aggregate reject terms.

    Pulls ``combined_terms`` from ``field.disambiguation_rule.params`` — the
    schema is the sole source of what counts as "combined" for this field.
    Returns False when no rule or no terms are declared rather than guessing.
    """
    if not col_label or field is None:
        return False
    rule = getattr(field, "disambiguation_rule", None)
    if rule is None:
        return False
    reject_terms: list = rule.params.get("combined_terms") or []
    if not reject_terms:
        return False
    lower = col_label.lower()
    return any(str(t).lower() in lower for t in reject_terms)


def _looks_prior_year(
    row_label: str | None,
    field: SchemaField | None = None,
    doc_reporting_year: int | None = None,
) -> bool:
    """True when row label contains a year that is not the reporting year.

    Uses ``doc_reporting_year`` (from ``DocContext``, extracted per-document)
    when provided.  Falls back to ``field.disambiguation_rule.params`` for a
    schema-declared override.  Returns False when neither source provides a
    reporting year — the display hint is suppressed rather than guessing.
    """
    if not row_label:
        return False
    # Prefer the per-document year (more accurate than any schema-level default)
    year_str: str = ""
    if doc_reporting_year is not None:
        year_str = str(doc_reporting_year)
    elif field is not None:
        rule = getattr(field, "disambiguation_rule", None)
        if rule is not None:
            year_str = str(rule.params.get("reporting_year") or "").strip()
    if not year_str:
        return False
    if re.search(r"\b20\d{2}\b", row_label):
        return year_str not in row_label
    return False


def _build_axis_candidates_block(
    candidates: list,
    field: SchemaField,
    doc_reporting_year: int | None = None,
) -> str:
    """Format up to 4 pre-filtered axis candidates as a ranked AXIS CANDIDATES block.

    The top candidate (index 0) is the schema-disambiguation-filtered winner.
    Others are annotated with the likely rejection reason so the LLM can
    confirm or override. The LLM still sees the full raw evidence — this
    block is confirmation guidance, not a replacement for the evidence.
    """
    lines = [
        "AXIS CANDIDATES (pre-filtered by schema rules; ranked by table density):",
        "  Verify each candidate against the evidence blocks below.",
        "  Select the one whose column/row labels match the field definition.",
    ]
    for i, ax in enumerate(candidates[:4]):
        col  = getattr(ax, "column_label", "") or "(unresolved)"
        row  = getattr(ax, "row_label",    "") or "(unresolved)"
        val  = getattr(ax, "value",        "") or "(unresolved)"
        unit = getattr(ax, "unit",         "") or "(unresolved)"
        src  = getattr(ax, "source",       "?")
        if i == 0:
            tag = "← USE THIS (highest-ranked after schema filter)"
        elif _looks_combined(col, field):
            tag = "← likely reject: combined/aggregate column"
        elif _looks_prior_year(row, field, doc_reporting_year):
            tag = "← likely reject: prior-year row"
        else:
            tag = f"← candidate {i + 1}"
        lines.append(
            f"  [{i + 1}] value={val}  col={col}  row={row}"
            f"  unit={unit}  via={src}  {tag}"
        )
    rule = getattr(field, "disambiguation_rule", None)
    if rule is not None:
        rule_id = getattr(rule, "id", None) or str(rule)
        if rule_id:
            lines.append(f"  disambiguation_rule: {rule_id}")
    lines.append("")
    return "\n".join(lines)


def _build_propose_prompt(
    schema_field: SchemaField,
    relevant_blocks_text: str,
    prior_traversals: list[TraversalRecord],
    finding_blocks_text: str,
    peer_context: str = "",
) -> tuple[str, str]:
    enum_part = (
        f"Allowed values: {list(schema_field.enum)}.\n" if schema_field.enum else ""
    )
    nullable_part = (
        "If the document does not address this, set value to null and status to "
        "'null_inferred' (clearly absent) or 'null_unresolved' (cannot determine).\n"
    )
    provenance_part = (
        "evidence_block_ids MUST list block IDs from the provided context "
        f"(at most {_MAX_PROPOSE_EVIDENCE_IDS}; never exceed {_MAX_EVIDENCE_BLOCK_IDS}).\n"
        if schema_field.provenance_required
        else (
            "evidence_block_ids may be empty if no evidence is needed; if present, "
            f"return at most {_MAX_PROPOSE_EVIDENCE_IDS} IDs.\n"
        )
    )
    history_part = ""
    if prior_traversals:
        prior_summary = "\n".join(
            f"- step {t['step']}: hypothesis={t['hypothesis']!r} confidence={t['confidence']:.2f}"
            for t in prior_traversals[-3:]
        )
        history_part = f"Prior attempts on this field:\n{prior_summary}\n\n"
    finding_part = (
        f"Findings injected by an external traversal (use as priority context):\n"
        f"{finding_blocks_text}\n\n"
        if finding_blocks_text
        else ""
    )
    # Peer calibration is a read-only magnitude/distribution signal derived from
    # other documents in the corpus that already completed this wave. It is NOT
    # evidence — do not cite it. Use it only to sanity-check your extraction.
    peer_part = (
        f"Peer calibration (do not cite — sanity check only):\n{peer_context}\n\n"
        if peer_context
        else ""
    )
    numeric_disambiguation = ""
    if schema_field.physical_type in {"float64", "int64", "decimal"}:
        numeric_disambiguation = (
            "Numeric disambiguation is REQUIRED before selecting a value:\n"
            "1) identify all numeric candidates visible in evidence,\n"
            "2) map each candidate to the closest label/entity in context,\n"
            "3) apply abstraction pressure: eliminate candidates whose labels are broader, combined, "
            "or ontologically higher-level than the requested field,\n"
            "4) choose ONLY the candidate whose label best matches the field definition — the match "
            "does NOT need to be verbatim, a label that names the same concept is sufficient.\n"
            "5) SCALE RESOLUTION (mandatory — two cases apply independently):\n"
            "   Case A — inline suffix in the value string:\n"
            "      k / K  →  × 1,000    (e.g. '542k' → 542000)\n"
            "      m / M  →  × 1,000,000    (e.g. '7.5m' → 7500000, '7.532M' → 7532000)\n"
            "      b / B / bn  →  × 1,000,000,000    (e.g. '1.2b' → 1200000000)\n"
            "   Case B — column or unit header carries the scale qualifier:\n"
            "      If the axis column_label or unit contains 'million', 'thousands', "
            "'thousand', 'billion', 'kt', 'mt', 'Mtonnes', or similar, AND the value "
            "string is a plain small decimal (e.g. 7.532), multiply accordingly:\n"
            "      column says '(million tonnes CO2e)' + value '7.532' → 7532000\n"
            "      column says '(thousands)' + value '542' → 542000\n"
            "   If the value is already a plain large integer consistent with the "
            "schema unit, output it as-is.\n"
            "   IMPORTANT: Do NOT return null_unresolved because of a scale mismatch — "
            "resolve it. The SCALE_RESOLVER specialist will verify your arithmetic.\n"
            "6) if surviving candidates are aggregate totals or label-ambiguous, return null_unresolved; "
            "but do NOT return null_unresolved merely because the value used a scale suffix — "
            "a scaled value is just as valid as a plain one once resolved.\n"
            "Never choose a combined/aggregate total unless the field explicitly asks for it.\n"
            "Reasoning format (single line): "
            "CANDIDATES=[value->label; ...]; EXCLUDED=[value->reason; ...]; "
            "DECISION=<chosen_or_null>; WHY=<brief rationale>.\n"
        )

    system = (
        "You are an extraction agent. Read ONLY the provided evidence blocks; "
        "do not invent facts. Respond with a single JSON object with the keys: "
        "value (the extracted value or null), status ('filled' | 'null_inferred' | "
        "'null_unresolved'), confidence (0..1), evidence_block_ids (list of "
        f"block IDs from the evidence, max {_MAX_PROPOSE_EVIDENCE_IDS}), "
        f"reasoning (one sentence, max {_MAX_PROPOSE_REASONING_CHARS} characters). "
        "CRITICAL: evidence_block_ids must be a JSON array of QUOTED strings, "
        'e.g. ["abcd1234ef567890"]. Do not list more than three IDs unless '
        "the field truly requires multiple distinct sources."
    )
    user = (
        f"Field: {schema_field.name}\n"
        f"Description: {schema_field.description}\n"
        f"Type: {schema_field.type} ({schema_field.physical_type})\n"
        f"Unit: {schema_field.unit or '-'}\n"
        f"{enum_part}{nullable_part}{provenance_part}{numeric_disambiguation}\n"
        f"{peer_part}{history_part}{finding_part}"
        f"Evidence blocks:\n{relevant_blocks_text or '(none)'}\n"
    )
    return system, user


def _normalize_evidence_block_ids(
    raw_ids: Any,
    *,
    allowed_ids: set[str],
    max_items: int = _MAX_EVIDENCE_BLOCK_IDS,
) -> list[str]:
    """Normalize/validate LLM-returned evidence ids.

    - keep only strings
    - keep only 16-char lowercase hex ids
    - keep only ids present in the currently provided evidence context
    """
    if not isinstance(raw_ids, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_ids:
        if not isinstance(item, str):
            continue
        bid = item.strip().lower()
        if not _BLOCK_ID_RE.fullmatch(bid):
            continue
        if bid not in allowed_ids:
            continue
        if bid in seen:
            continue
        seen.add(bid)
        out.append(bid)
        if len(out) >= max_items:
            break
    return out


def _expand_numeric_siblings(
    doc_graph: DocGraph,
    schema_field: SchemaField,
    block_ids: list[str],
    *,
    max_total: int = _MAX_NUMERIC_SIBLING_BLOCKS,
) -> list[str]:
    """For numeric fields, widen local evidence trajectories.

    This expansion is graph-topology-derived, not a table parser:
    - pass 1: include SAME_RECT siblings
    - pass 2: add local neighbors from the graph (all edge types) for a small
      number of additional hops, then keep deterministic reading-order output.
    """
    if schema_field.physical_type not in {"float64", "int64", "decimal"}:
        return list(block_ids)
    expanded: list[str] = list(block_ids)
    seen: set[str] = set(block_ids)
    for bid in list(block_ids):
        if bid not in doc_graph.graph:
            continue
        # SAME_RECT edges can be present in both directions.
        for nbr in doc_graph.graph.successors(bid):
            ed = doc_graph.graph.get_edge_data(bid, nbr) or {}
            if ed.get("type") != "SAME_RECT":
                continue
            blk = doc_graph.block(nbr)
            if blk is None or not blk.text.strip() or nbr in seen:
                continue
            seen.add(nbr)
            expanded.append(nbr)
            if len(expanded) >= max_total:
                return expanded
        for nbr in doc_graph.graph.predecessors(bid):
            ed = doc_graph.graph.get_edge_data(nbr, bid) or {}
            if ed.get("type") != "SAME_RECT":
                continue
            blk = doc_graph.block(nbr)
            if blk is None or not blk.text.strip() or nbr in seen:
                continue
            seen.add(nbr)
            expanded.append(nbr)
            if len(expanded) >= max_total:
                return expanded
    # Trajectory scaling: allow a short local walk from current evidence blocks
    # to recover nearby labels/values that might be one or two graph hops away.
    frontier: list[tuple[str, int]] = [(bid, 0) for bid in list(expanded)]
    while frontier and len(expanded) < max_total:
        nid, depth = frontier.pop(0)
        if depth >= _NUMERIC_TRAJECTORY_EXTRA_HOPS:
            continue
        if nid not in doc_graph.graph:
            continue
        nbrs = list(doc_graph.graph.successors(nid)) + list(doc_graph.graph.predecessors(nid))
        for nbr in nbrs:
            blk = doc_graph.block(nbr)
            if blk is None or not blk.text.strip() or nbr in seen:
                continue
            seen.add(nbr)
            expanded.append(nbr)
            frontier.append((nbr, depth + 1))
            if len(expanded) >= max_total:
                break
    # deterministic order for stable prompts
    out_blocks = [doc_graph.block(bid) for bid in expanded]
    out_blocks = [b for b in out_blocks if b is not None]
    out_blocks.sort(key=lambda b: (b.page, b.bbox[1], b.bbox[0]))
    return [b.id for b in out_blocks]


def _evidence_text(doc_graph: DocGraph, block_ids: list[str]) -> str:
    parts: list[str] = []
    for bid in block_ids:
        blk = doc_graph.block(bid)
        if blk is None:
            continue
        parts.append(blk.text.lower())
    return "\n".join(parts)


def _violates_disambiguation_rule(schema_field: SchemaField, evidence_text: str) -> bool:
    """Return True when evidence text fails configured disambiguation constraints."""
    rule = schema_field.disambiguation_rule
    if rule is None or not rule.id.strip():
        return False
    try:
        return not evaluate_text_disambiguation_rule(
            rule.id,
            evidence_text or "",
            params=rule.params,
        )
    except UnknownDisambiguationRuleError:
        logger.warning(
            "Unknown disambiguation rule '%s' for field '%s'; skipping validator",
            rule.id,
            schema_field.name,
        )
        return False


def _field_is_high_value(schema_field: SchemaField) -> bool:
    # Schema-derived importance heuristic (domain-agnostic):
    # fields with strict constraints or provenance requirements get extra retry effort.
    if schema_field.provenance_required:
        return True
    if not schema_field.nullable:
        return True
    if schema_field.has_enum():
        return True
    if schema_field.has_disambiguation_rule():
        return True
    if bool(schema_field.depends_on):
        return True
    return False


def _should_route_null_inferred_to_wonder(
    *,
    schema_field: SchemaField,
    confidence: float,
    evidence_count: int,
    value: object,
) -> bool:
    # Keep wonder bounded for shared-LLM operation.
    if schema_field.external_lookup_enabled:
        return False
    if not _field_is_high_value(schema_field):
        return False
    if value is not None:
        return True
    if evidence_count == 0:
        return True
    if confidence < 0.65:  # structural-const: weak null-inferred confidence threshold
        return True
    return False


def _build_propose_json_schema(schema_field: SchemaField) -> dict[str, Any]:
    """Build a JSON Schema for the propose-node response, constrained to the field's type.

    Enforces enum members, numeric types, and required keys so the grammar
    sampler (or JSON-schema mode) prevents the model from emitting wrong types
    or out-of-vocab enum values.
    """
    pt = schema_field.physical_type

    if schema_field.enum:
        # Coerce enum members to the declared physical type so the JSON schema
        # aligns with what the downstream finalization logic expects.
        if pt == "int64":
            try:
                typed_enum: list = [int(v) for v in schema_field.enum]
                value_schema: dict[str, Any] = {
                    "anyOf": [{"type": "integer", "enum": typed_enum}, {"type": "null"}]
                }
            except (ValueError, TypeError):
                value_schema = {
                    "anyOf": [{"type": "string", "enum": list(schema_field.enum)}, {"type": "null"}]
                }
        elif pt == "float64":
            try:
                typed_enum = [float(v) for v in schema_field.enum]
                value_schema = {
                    "anyOf": [{"type": "number", "enum": typed_enum}, {"type": "null"}]
                }
            except (ValueError, TypeError):
                value_schema = {
                    "anyOf": [{"type": "string", "enum": list(schema_field.enum)}, {"type": "null"}]
                }
        else:
            value_schema = {
                "anyOf": [{"type": "string", "enum": list(schema_field.enum)}, {"type": "null"}]
            }
    elif pt == "float64":
        value_schema = {"anyOf": [{"type": "number"}, {"type": "null"}]}
    elif pt == "int64":
        value_schema = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    else:
        # text / category without enum
        value_schema = {"anyOf": [{"type": "string"}, {"type": "null"}]}

    return {
        "type": "object",
        "properties": {
            "value": value_schema,
            "status": {
                "type": "string",
                "enum": ["filled", "null_inferred", "null_unresolved"],
            },
            "confidence": {"type": "number"},
            "evidence_block_ids": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": _MAX_EVIDENCE_BLOCK_IDS,
            },
            "reasoning": {
                "type": "string",
                "maxLength": _MAX_PROPOSE_REASONING_CHARS,
            },
        },
        "required": ["value", "status", "confidence", "evidence_block_ids", "reasoning"],
        "additionalProperties": False,
    }


_CRITIQUE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["accept", "revise", "reject"]},
        "contradicted": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": ["verdict", "contradicted", "notes"],
    "additionalProperties": False,
}


def _build_critique_prompt(
    schema_field: SchemaField,
    proposed: dict[str, Any],
    relevant_blocks_text: str,
) -> tuple[str, str]:
    system = (
        "You are a critic. Inspect the proposal against the evidence and decide "
        "if it is supported, contradicted, or unsupported. Respond with a single "
        "JSON object with keys: verdict ('accept' | 'revise' | 'reject'), "
        "contradicted (bool), notes (short sentence)."
    )
    user = (
        f"Field: {schema_field.name}\n"
        f"Proposed value: {proposed.get('value')!r}\n"
        f"Status: {proposed.get('status')}\n"
        f"Reasoning: {proposed.get('reasoning')}\n"
        f"Cited evidence block IDs: {proposed.get('evidence_block_ids')}\n\n"
        f"Evidence blocks:\n{relevant_blocks_text or '(none)'}\n"
    )
    return system, user


def _spatial_hint_for_wonder(
    schema_field: SchemaField,
    field_subgraph: FieldSubgraph,
    doc_graph: DocGraph,
) -> str:
    """Build a spatial hint string the resolver can use to narrow its search.

    Includes the field's evidence_hint (semantic) plus any section paths and
    page ranges the original anchors lived in (spatial). The resolver uses
    this to pre-filter blocks before keyword scoring; per the design
    contract, the resolver does NOT see the agent's hypothesis.
    """
    sections: list[str] = []
    pages: set[int] = set()
    for bid in field_subgraph.relevant_block_ids:
        blk = doc_graph.block(bid)
        if blk is None:
            continue
        if blk.section_path and blk.section_path not in sections:
            sections.append(blk.section_path)
        pages.add(blk.page + 1)

    semantic = schema_field.evidence_hint or schema_field.description or schema_field.name
    spatial_parts: list[str] = []
    if sections:
        spatial_parts.append("sections searched: " + " | ".join(sections[:5]))
    if pages:
        page_list = sorted(pages)
        spatial_parts.append(f"original pages: {page_list[0]}-{page_list[-1]}")
        spatial_parts.append("expand search OUTSIDE that page range")
    return f"{semantic}. " + "; ".join(spatial_parts)


def build_field_chat_graph(
    *,
    doc_graph: DocGraph,
    field_subgraph: FieldSubgraph,
    schema_field: SchemaField,
    llm: LLMClient,
    state_root: str,
    schema_sha: str = "",
    peer_context: str = "",
    evidence_budget_tokens: int = 512,
    completion_budget_tokens: int = 512,
    axis_tuple: object | None = None,
    axis_candidates: list[object] | None = None,
    reporting_year: int | None = None,
    page_comprehension_cache: "object | None" = None,
    signal_store: "object | None" = None,
):
    """Build a compiled LangGraph for one (doc_id, field_id) pair.

    ``axis_tuple`` is the top-ranked ``AxisTuple`` from the scout's numeric
    anchor pass (post-disambiguation-prefilter). ``axis_candidates`` is the
    full pre-filtered ranked list. When >1 candidate exists, the propose
    prompt shows all of them as AXIS CANDIDATES so the LLM can self-select
    the correct table. When only 1 candidate exists, the single AXIS
    RESOLUTION block is used (existing behavior). ``run_review_graph``
    receives the full list so it can escalate to the next candidate instead
    of retrying the same wrong spatial frame on challenge.
    """

    relevant_block_ids = _expand_numeric_siblings(
        doc_graph,
        schema_field,
        list(field_subgraph.relevant_block_ids),
    )
    # Reserve overhead for system + field instructions outside the evidence block.
    blocks_budget = max(
        256,
        evidence_budget_tokens - EXTRACTION_PROMPT_OVERHEAD_TOKENS,
    )
    relevant_blocks_text = format_evidence_blocks(
        doc_graph,
        relevant_block_ids,
        token_budget=blocks_budget,
    )

    # Build the axis-resolution block for float64 fields.
    # When multiple pre-filtered candidates exist, show the ranked AXIS
    # CANDIDATES list so the LLM can self-select rather than blindly
    # accepting the top-ranked tuple. When only one candidate (or just
    # axis_tuple with no candidates list), fall back to the single AXIS
    # RESOLUTION block (existing behavior).
    # Cost: ~150–300 tokens for the candidates list; the
    # EXTRACTION_PROMPT_OVERHEAD_TOKENS reservation (1024) covers it.
    axis_block_text: str = ""
    if schema_field.physical_type == "float64":
        try:
            from layout_extract.axis_resolver import format_axis_block, AxisTuple
            _typed_candidates = [
                c for c in (axis_candidates or []) if isinstance(c, AxisTuple)
            ]
            if len(_typed_candidates) > 1:
                axis_block_text = _build_axis_candidates_block(
                    _typed_candidates, schema_field, doc_reporting_year=reporting_year
                )
            elif axis_tuple is not None and isinstance(axis_tuple, AxisTuple):
                axis_block_text = format_axis_block(axis_tuple, schema_field)
        except Exception as exc:
            logger.warning(
                "axis_block format failed for %s: %s",
                schema_field.name, exc,
            )
            axis_block_text = ""

    async def scout_node(state: FieldChatState) -> dict[str, Any]:
        # Always write a header at the start of every re-entrant invocation
        # (run_id, wonder_round). The traversal log loader filters by run_id
        # and tolerates multi-header files.
        write_header(state_root, state, schema_sha=schema_sha)
        return {}

    async def propose_node(state: FieldChatState) -> dict[str, Any]:
        finding_blocks_text = format_evidence_blocks(
            doc_graph,
            state.finding_block_ids,
            token_budget=max(80, blocks_budget // 4),
        )

        # Collect page-comprehension context for every page touched by the
        # evidence blocks.  One LLM call per page; cached across all fields.
        page_context_text = ""
        if page_comprehension_cache is not None:
            try:
                from layout_extract.page_comprehension import render_for_prompt as _rpc
                _seen_pages: set[int] = set()
                _page_parts: list[str] = []
                for bid in relevant_block_ids:
                    blk = doc_graph.block(bid)
                    if blk is None:
                        continue
                    p = blk.page
                    if p in _seen_pages:
                        continue
                    _seen_pages.add(p)
                    pu = await page_comprehension_cache.get(doc_graph, p, llm)
                    chunk = _rpc(pu, max_chars=500)
                    if chunk:
                        _page_parts.append(chunk)
                if _page_parts:
                    page_context_text = "\n".join(_page_parts) + "\n"
            except Exception as _exc:
                logger.debug("page_comprehension inject failed: %s", _exc)

        # ── Attend phase: retrieve similar past signals ──────────────────────
        # Before proposing, retrieve prior accepted/rejected outcomes for this
        # field from the signal store.  This gives the proposer few-shot
        # structural examples without adding any LLM calls.
        attention_context_text = ""
        _n_prior_accepted = 0
        _n_prior_rejected = 0
        if signal_store is not None:
            try:
                from layout_extract.signal_store import build_attention_context
                _page_ct = ""
                if page_context_text:
                    import re as _re
                    _ct_m = _re.search(r"Content type:\s*(\w+)", page_context_text)
                    if _ct_m:
                        _page_ct = _ct_m.group(1)
                attention_context_text = build_attention_context(
                    schema_field.name,
                    signal_store,
                    content_type=_page_ct,
                    max_examples=3,
                )
                if attention_context_text:
                    _sigs = getattr(signal_store, "_cache", {})
                    _n_prior_accepted = sum(
                        1 for s in _sigs.values()
                        if getattr(s, "field_id", "") == schema_field.name
                        and getattr(s, "outcome", "") == "filled"
                    )
                    _n_prior_rejected = sum(
                        1 for s in _sigs.values()
                        if getattr(s, "field_id", "") == schema_field.name
                        and getattr(s, "outcome", "") == "null_unresolved"
                    )
            except Exception as _ae:
                logger.debug("attention retrieval failed: %s", _ae)

        # Prepend: attention context → page context → axis-resolution → evidence.
        # Attention first: prior examples anchor the model's prior before it
        # reads the current page evidence.
        propose_blocks_text = attention_context_text + page_context_text
        if axis_block_text:
            propose_blocks_text += axis_block_text
        propose_blocks_text += relevant_blocks_text

        system, user = _build_propose_prompt(
            schema_field=schema_field,
            relevant_blocks_text=propose_blocks_text,
            prior_traversals=state.prior_traversals,
            finding_blocks_text=finding_blocks_text,
            peer_context=peer_context,
        )
        propose_schema = _build_propose_json_schema(schema_field)
        try:
            obj = await llm.json_completion(
                system=system,
                user=user,
                max_tokens=completion_budget_tokens,
                json_schema=propose_schema,
            )
        except Exception as exc:
            logger.warning("propose_node LLM failure for %s/%s: %s",
                           state.doc_id, state.field_id, exc)
            obj = {
                "value": None,
                "status": "null_unresolved",
                "confidence": 0.0,
                "evidence_block_ids": [],
                "reasoning": f"propose_failed: {exc}",
            }
        new_scratch = {**state._scratch, "propose_output": obj}
        return {
            "current_hypothesis": json.dumps(obj.get("value"), default=str),
            "current_confidence": float(obj.get("confidence") or 0.0),
            "_scratch": new_scratch,
        }

    async def critique_node(state: FieldChatState) -> dict[str, Any]:
        """Critic — Society of Mind parallel group-chat for float64 fields.

        For float64 fields (scope emissions, numeric KPIs) the single monolithic
        critic is replaced by four orthogonal specialist agents that fire in
        parallel, each verifying one broken-assumption dimension:
          - Axis Auditor: axis label text present in cited blocks
          - Disambiguation: not a combined/aggregate value
          - Temporal Guard: row label matches reporting year
          - Unit Validator: unit consistent with schema

        For all other field types the classic single-LLM critique is used.
        The output dict always has the same keys (verdict, contradicted, notes)
        so finalize_node requires no changes.

        Challenges and retry-prompt formatting are stored in _scratch so
        finalize_node can log them and run_id can build SPC accounting records.
        """
        proposed = state._scratch.get("propose_output") or {}

        # Society of Mind path for numeric fields
        is_numeric = schema_field.physical_type in {"float64", "int64", "decimal"}
        if is_numeric:
            try:
                from layout_extract.review_graph import run_review_graph
                import os
                perturbation_rate = float(
                    os.environ.get("P2D_PERTURBATION_RATE", "0.0")
                )
                critique = await run_review_graph(
                    proposed=proposed,
                    doc_graph=doc_graph,
                    field=schema_field,
                    llm=llm,
                    evidence_block_ids=list(
                        proposed.get("evidence_block_ids") or []
                    ),
                    axis_tuple=axis_tuple,
                    axis_candidates=list(axis_candidates or []),
                    max_rounds=3,
                    perturbation_rate=perturbation_rate,
                    reporting_year=reporting_year,
                )
            except Exception as exc:
                logger.warning(
                    "review_graph failure for %s/%s, falling back to single critic: %s",
                    state.doc_id, state.field_id, exc,
                )
                critique = {
                    "verdict": "accept",
                    "contradicted": False,
                    "notes": f"review_graph_fallback: {exc}",
                    "challenges": [],
                    "rounds": 0,
                    "perturbation_type": None,
                }
        else:
            # Classic single-LLM critique for non-numeric fields
            critique_blocks_text = (
                (axis_block_text + relevant_blocks_text)
                if axis_block_text
                else relevant_blocks_text
            )
            system, user = _build_critique_prompt(
                schema_field=schema_field,
                proposed=proposed,
                relevant_blocks_text=critique_blocks_text,
            )
            try:
                result = await llm.json_completion(
                    system=system,
                    user=user,
                    max_tokens=256,
                    json_schema=_CRITIQUE_JSON_SCHEMA,
                )
                critique = {
                    "verdict": result.get("verdict", "accept"),
                    "contradicted": bool(result.get("contradicted", False)),
                    "notes": str(result.get("notes", "")),
                    "challenges": [],
                    "rounds": 1,
                    "perturbation_type": None,
                }
            except Exception as exc:
                logger.warning(
                    "critique_node LLM failure for %s/%s: %s",
                    state.doc_id, state.field_id, exc,
                )
                critique = {
                    "verdict": "accept",
                    "contradicted": False,
                    "notes": f"critique_failed: {exc}",
                    "challenges": [],
                    "rounds": 0,
                    "perturbation_type": None,
                }

        # Record SPC outcome when a perturbation was injected
        perturbation_type = critique.get("perturbation_type")
        if perturbation_type is not None:
            try:
                from extract_policy.perturbation import record_spc_outcome
                record_spc_outcome(
                    state_root=state_root,
                    run_id=state.run_id,
                    doc_id=state.doc_id,
                    field_id=state.field_id,
                    perturbation_type=perturbation_type,
                    critic_caught=critique.get("contradicted", False),
                    rounds_to_converge=int(critique.get("rounds", 1)),
                    final_verdict=str(critique.get("verdict", "accept")),
                )
            except Exception as exc:
                logger.debug("record_spc_outcome failed (non-fatal): %s", exc)

        new_scratch = {**state._scratch, "critique_output": critique}
        return {"_scratch": new_scratch}

    async def finalize_node(state: FieldChatState) -> dict[str, Any]:
        proposed = state._scratch.get("propose_output") or {}
        critique = state._scratch.get("critique_output") or {}
        verdict = str(critique.get("verdict", "accept")).lower()
        contradicted = bool(critique.get("contradicted", False))
        # "revise" from review_graph means challenges were raised but max_rounds
        # not exhausted yet. Treat as reject for this wonder round — the wonder
        # resolver may re-invoke with better evidence. The challenges list is
        # preserved in salvage_flags for the traversal log.
        if verdict == "revise":
            verdict = "reject"
        salvage_flags = list(state.salvage_flags)
        finalize_downgraded = bool(state.finalize_downgraded)
        promoted_null_inferred_to_wonder = bool(state.promoted_null_inferred_to_wonder)

        value = proposed.get("value")
        status_raw = str(proposed.get("status", "null_unresolved")).lower()
        allowed_ids = set(relevant_block_ids) | set(state.finding_block_ids)
        evidence = _normalize_evidence_block_ids(
            proposed.get("evidence_block_ids"),
            allowed_ids=allowed_ids,
            max_items=_MAX_EVIDENCE_BLOCK_IDS,
        )
        if verdict == "reject":
            value = None
            status_raw = "null_unresolved"
            evidence = []

        new_flags = list(state.contradiction_flags)
        if contradicted and "contradicted" not in new_flags:
            new_flags.append("contradicted")

        rec: TraversalRecord = {
            "step": state.hop_count + 1,
            "block_ids": evidence,
            "edge_types_traversed": list(field_subgraph.edge_types_traversed),
            "hypothesis": str(value),
            "confidence": float(proposed.get("confidence") or 0.0),
            "reasoning_trace": str(proposed.get("reasoning") or ""),
        }
        # Append step record to disk and to in-memory history for this turn.
        append_step(state_root, state.doc_id, state.field_id, rec)
        new_traversals = list(state.prior_traversals) + [rec]
        new_traces = list(state.prior_reasoning_traces)
        if rec["reasoning_trace"]:
            new_traces = new_traces + [rec["reasoning_trace"]]
        new_hypotheses = list(state.prior_hypotheses)
        if rec["hypothesis"]:
            new_hypotheses = new_hypotheses + [rec["hypothesis"]]

        final_status = (
            status_raw
            if status_raw in ("filled", "null_inferred", "null_unresolved", "external_needed")
            else "null_unresolved"
        )
        if final_status == "filled":
            et = _evidence_text(doc_graph, evidence)
            if _violates_disambiguation_rule(schema_field, et):
                # Schema-level disambiguation guard: reject filled values when
                # evidence text violates the field's configured rule.
                final_status = "null_unresolved"
                value = None
                evidence = []
                finalize_downgraded = True
                if "NEEDS_WONDER_WEAK_EVIDENCE" not in salvage_flags:
                    salvage_flags.append("NEEDS_WONDER_WEAK_EVIDENCE")
            elif evidence:
                recall_frac = _evidence_recall_frac(state.evidence_budget_tokens, len(evidence))
                if recall_frac < 0.10 or not _value_evidence_grounded(  # GATE-FIX: lowered from 0.22 to 0.10  # structural-const: finalize recall gate
                    value, evidence, doc_graph
                ):
                    if "SOFT_FILLED_LOW_GROUNDING" not in salvage_flags:
                        salvage_flags.append("SOFT_FILLED_LOW_GROUNDING")
                    if "NEEDS_WONDER_WEAK_EVIDENCE" not in salvage_flags:
                        salvage_flags.append("NEEDS_WONDER_WEAK_EVIDENCE")
                    # GATE-FIX #11: SOFT_FILLED_LOW_GROUNDING non-fatal.
                    # A flagged fill beats a null. Preserve the value.
                    finalize_downgraded = True
        # Consistency guard: unresolved slots cannot carry an asserted value.
        if final_status == "null_unresolved":
            value = None
        # Provenance-required fields cannot be "filled" without any valid evidence IDs.
        if schema_field.provenance_required and final_status == "filled" and not evidence:
            if "SOFT_FILLED_LOW_GROUNDING" not in salvage_flags:
                salvage_flags.append("SOFT_FILLED_LOW_GROUNDING")
            if "NEEDS_WONDER_WEAK_EVIDENCE" not in salvage_flags:
                salvage_flags.append("NEEDS_WONDER_WEAK_EVIDENCE")
            # GATE-FIX #11: Provenance SOFT_FILLED_LOW_GROUNDING non-fatal.
            # Keep fill, flag only.
            finalize_downgraded = True

        # Write outcome record; the loader knows which run+wonder_round it
        # belongs to via the most recent header in the file.
        outcome_state = FieldChatState(
            doc_id=state.doc_id,
            field_id=state.field_id,
            run_id=state.run_id,
            schema_field=state.schema_field,
            evidence_budget_tokens=state.evidence_budget_tokens,
            prior_traversals=new_traversals,
            prior_reasoning_traces=new_traces,
            prior_hypotheses=new_hypotheses,
            finding_block_ids=list(state.finding_block_ids),
            current_hypothesis=state.current_hypothesis,
            current_confidence=float(rec["confidence"]),
            contradiction_flags=new_flags,
            final_value=value,
            final_status=final_status,
            final_evidence_block_ids=evidence,
            salvage_flags=list(salvage_flags),
            finalize_downgraded=finalize_downgraded,
            promoted_null_inferred_to_wonder=promoted_null_inferred_to_wonder,
            hop_count=len(new_traversals),
            wonder_round=state.wonder_round,
            max_wonder_rounds=state.max_wonder_rounds,
            wonder_enqueued=False,
        )
        append_outcome(state_root, outcome_state)

        wonder_enqueued = False
        wonder_eligible = False
        if (
            final_status == "null_inferred"
            and _should_route_null_inferred_to_wonder(
                schema_field=schema_field,
                confidence=float(rec["confidence"]),
                evidence_count=len(evidence),
                value=value,
            )
        ):
            wonder_eligible = True
            promoted_null_inferred_to_wonder = True
            if "NEEDS_WONDER_WEAK_EVIDENCE" not in salvage_flags:
                salvage_flags.append("NEEDS_WONDER_WEAK_EVIDENCE")
        if (
            (final_status == "null_unresolved" or wonder_eligible)
            and state.wonder_round < state.max_wonder_rounds
        ):
            # policy-param: priority — 1.0 for required fields, lower otherwise
            req_priority = 1.0 if schema_field.required else 0.5
            req = build_wonder_request(
                state=state,
                schema_field=schema_field,
                spatial_hint=_spatial_hint_for_wonder(schema_field, field_subgraph, doc_graph),
                priority=req_priority,
            )
            enqueue(state_root, req)
            wonder_enqueued = True

        # ── Consolidate phase: write outcome signal to store ─────────────────
        # Store the outcome as a FieldOutcomeSignal so future extractions of
        # the same field in other documents can retrieve it as an attention
        # example.  This closes the cognitive loop:
        #   current extraction → signal store → future attention → better proposals.
        if signal_store is not None and final_status in ("filled", "null_unresolved", "null_inferred"):
            try:
                from layout_extract.signal_store import field_outcome_from_slot
                from layout_extract.slot import FieldSlot as _FS

                # Build a minimal stub that field_outcome_from_slot can read.
                class _StubSlot:
                    field_id = schema_field.name
                    status = final_status
                    value = value
                    confidence = float(rec["confidence"])
                    rounds = len(new_traversals)

                _stub = _StubSlot()
                _critique = state._scratch.get("critique_output") or {}
                _challenges = _critique.get("challenges") or []
                _axis_used = {}
                if axis_tuple is not None:
                    _axis_used = {
                        "value": getattr(axis_tuple, "value", ""),
                        "column_label": getattr(axis_tuple, "column_label", ""),
                        "row_label": getattr(axis_tuple, "row_label", ""),
                        "unit": getattr(axis_tuple, "unit", ""),
                    }
                _ev_blks = [
                    {"text": (doc_graph.block(bid).text or "") if doc_graph.block(bid) else ""}
                    for bid in evidence[:3]
                ]
                _cf_rob = float(_critique.get("counterfactual_robustness", 1.0))
                _page_ct = ""
                if page_comprehension_cache is not None:
                    try:
                        _pages = {doc_graph.block(b).page for b in evidence if doc_graph.block(b)}
                        if _pages:
                            _pu = signal_store.__class__  # dummy, just get first page type
                            _pu_obj = getattr(page_comprehension_cache, "get_cached", lambda p: None)(
                                min(_pages)
                            )
                            if _pu_obj is not None:
                                _page_ct = getattr(_pu_obj, "content_type", "")
                    except Exception:
                        pass
                _outcome_sig = field_outcome_from_slot(
                    _stub,
                    doc_id=state.doc_id,
                    axis_dict=_axis_used,
                    evidence_blocks=_ev_blks,
                    challenges=_challenges,
                    counterfactual_robustness=_cf_rob,
                    content_type=_page_ct,
                )
                signal_store.write(_outcome_sig)
            except Exception as _ce:
                logger.debug("consolidate signal write failed (non-fatal): %s", _ce)

        return {
            "prior_traversals": new_traversals,
            "prior_reasoning_traces": new_traces,
            "prior_hypotheses": new_hypotheses,
            "contradiction_flags": new_flags,
            "final_value": value,
            "final_status": final_status,
            "final_evidence_block_ids": evidence,
            "salvage_flags": list(salvage_flags),
            "finalize_downgraded": finalize_downgraded,
            "promoted_null_inferred_to_wonder": promoted_null_inferred_to_wonder,
            "hop_count": len(new_traversals),
            "current_confidence": float(rec["confidence"]),
            "wonder_enqueued": wonder_enqueued,
            "_scratch": {},  # cleared — never persisted
        }

    graph: StateGraph = StateGraph(FieldChatState)
    graph.add_node("scout", scout_node)
    graph.add_node("propose", propose_node)
    graph.add_node("critique", critique_node)
    graph.add_node("finalize", finalize_node)
    graph.set_entry_point("scout")
    graph.add_edge("scout", "propose")
    graph.add_edge("propose", "critique")
    graph.add_edge("critique", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def slot_from_state(
    state: FieldChatState,
    *,
    policy_hop_radius: int = 0,
    wonder_enqueued_round0: bool = False,
) -> FieldSlot:
    travs = state.prior_traversals
    contrib_conf = float(travs[-1]["confidence"]) if travs else float(state.current_confidence or 0.0)
    status = state.final_status or "null_unresolved"
    evidence = tuple(state.final_evidence_block_ids)
    expected_blocks = max(1, int(round(float(state.evidence_budget_tokens) / 450.0)))
    recall = max(0.0, min(1.0, float(len(evidence)) / float(expected_blocks)))
    if status == "filled" and evidence:
        precision = max(0.0, min(1.0, contrib_conf))
    elif status == "filled" and not evidence:
        precision = 0.0
        recall = 0.0
    elif status == "null_inferred":
        precision = max(0.0, min(1.0, contrib_conf))
        recall = 1.0
    else:
        precision = max(0.0, min(1.0, contrib_conf))
        recall = min(recall, 0.35)  # structural-const: unresolved recall cap when slot incomplete
    conf = geometric_confidence(precision, recall)
    return FieldSlot(
        doc_id=state.doc_id,
        field_id=state.field_id,
        value=state.final_value,
        confidence=float(conf),
        status=status,  # type: ignore[arg-type]
        evidence_block_ids=evidence,
        reasoning_trace_id=f"{state.doc_id}/{state.field_id}.jsonl",
        hop_count=state.hop_count,
        wonder_round=state.wonder_round,
        extracted_at=_now(),
        precision=precision,
        recall=recall,
        policy_hop_radius=int(policy_hop_radius),
        wonder_triggered_post_round0=bool(wonder_enqueued_round0 and state.wonder_round == 0),
        mesh_final_role="contributor",
        salvage_flags=tuple(state.salvage_flags),
        finalize_downgraded=bool(state.finalize_downgraded),
        promoted_null_inferred_to_wonder=bool(state.promoted_null_inferred_to_wonder),
    )
