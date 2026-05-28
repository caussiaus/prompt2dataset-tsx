"""FieldChatState — per-(doc, field) extraction state.

Doc-local by contract: this state never holds peer slot references. Peer
relationships are a corpus-level concern materialized post-hoc by
`dataset_studio.layout_extract.corpus_graph`. The agent's "epistemological path"
is preserved in full: every traversal, hypothesis, and reasoning trace is
appended, never summarized.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict


class TraversalRecord(TypedDict):
    """One step the agent took: which blocks it visited, what it concluded."""
    step: int
    block_ids: list[str]
    edge_types_traversed: list[str]
    hypothesis: str
    confidence: float
    reasoning_trace: str


@dataclass
class FieldChatState:
    """LangGraph state container for a single FieldSlot's extraction."""

    # Identity
    doc_id: str
    field_id: str
    run_id: str

    # Inputs (immutable after construction)
    schema_field: dict[str, Any]            # serialized SchemaField
    evidence_budget_tokens: int             # from field_schema/budget.derive_evidence_budget()

    # Live state — appended, never summarized (epistemological path preservation)
    prior_traversals: list[TraversalRecord] = field(default_factory=list)
    prior_reasoning_traces: list[str] = field(default_factory=list)
    prior_hypotheses: list[str] = field(default_factory=list)

    # Findings injected by the wonder resolver between rounds
    finding_block_ids: list[str] = field(default_factory=list)

    # Latest hypothesis under test
    current_hypothesis: str = ""
    current_confidence: float = 0.0

    # Outputs
    contradiction_flags: list[str] = field(default_factory=list)
    final_value: Any = None
    final_status: Literal["filled", "null_inferred", "null_unresolved", "external_needed", ""] = ""
    final_evidence_block_ids: list[str] = field(default_factory=list)
    salvage_flags: list[str] = field(default_factory=list)
    finalize_downgraded: bool = False
    promoted_null_inferred_to_wonder: bool = False
    hop_count: int = 0
    wonder_round: int = 0
    max_wonder_rounds: int = 1  # bounded re-entry — agent gets one second chance
    wonder_enqueued: bool = False

    # Inter-node ephemeral data; cleared on finalize, never persisted to traversal log
    _scratch: dict[str, Any] = field(default_factory=dict)

    def append_traversal(self, rec: TraversalRecord) -> None:
        self.prior_traversals.append(rec)
        if rec["reasoning_trace"]:
            self.prior_reasoning_traces.append(rec["reasoning_trace"])
        if rec["hypothesis"]:
            self.prior_hypotheses.append(rec["hypothesis"])
        self.hop_count = len(self.prior_traversals)

    def has_finding(self) -> bool:
        return bool(self.finding_block_ids)


def build_wonder_request(
    *,
    state: "FieldChatState",
    schema_field,  # SchemaField — late ref to avoid schema↔spatial cycle
    spatial_hint: str,
    priority: float = 0.5,  # policy-param: priority (caller may override)
):
    """Construct a WonderRequest from this state's (doc_id, field_id, run_id).

    Lives on the EMITTER side (field_chat) — not in `wonder.py` — so the
    asymmetric-context AST guard remains tight on the resolver module.
    """
    from layout_extract.wonder import WonderRequest
    return WonderRequest(
        origin_doc_id=state.doc_id,
        origin_field_id=state.field_id,
        schema_field_name=schema_field.name,
        schema_field_description=schema_field.description or "",
        spatial_hint=spatial_hint,
        run_id=state.run_id,
        priority=priority,
    )

# ── Gate 16 Fix 4: Argument Axes Mandatory for Scope Emissions ──
# Scope emissions fields must have mandatory argument axes (location-based vs market-based)
SCOPE_EMISSION_FIELDS = {
    "scope_1_tco2e", "scope_2_location_tco2e", "scope_2_market_tco2e", "scope_3_tco2e"
}

def _is_scope_emission_field(field_name: str) -> bool:
    """Check if field is a scope emission requiring argument axes."""
    return field_name in SCOPE_EMISSION_FIELDS or field_name.startswith("scope_")

# Patch build_wonder_request to inject argument_axes for scope fields
_orig_build = build_wonder_request

def build_wonder_request_v2(
    *,
    state: FieldChatState,
    schema_field,  # SchemaField object — not a string
    spatial_hint: str,
    priority: float = 0.5,
):
    """Wrapped builder that adds argument_axes for scope emission fields."""
    field_name = schema_field.name if hasattr(schema_field, 'name') else str(schema_field)
    
    # If scope field, append argument axes requirement to spatial_hint
    if _is_scope_emission_field(field_name):
        axes_note = "SCOPE_EMISSION: argument_axes_mandatory=true (location-based vs market-based distinction required)"
        spatial_hint = f"{spatial_hint} | {axes_note}" if spatial_hint else axes_note
    
    return _orig_build(
        state=state,
        schema_field=schema_field,
        spatial_hint=spatial_hint,
        priority=priority,
    )

# Replace
import layout_extract.field_chat as fc_mod
fc_mod.build_wonder_request = build_wonder_request_v2
fc_mod.SCOPE_EMISSION_FIELDS = SCOPE_EMISSION_FIELDS
fc_mod._is_scope_emission_field = _is_scope_emission_field

print("Fix 4 applied: argument axes mandatory for scope emission fields")
