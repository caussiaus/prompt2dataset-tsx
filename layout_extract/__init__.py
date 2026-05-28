"""Spatial extraction public API.

Stable surface:
  - `build_doc_graph(pdf_path)`               : PDF -> DocGraph substrate
  - `run_field_chat(...)`                     : one (doc, field) extraction pass
  - `export_csv(corpus, doc_graphs, out_path)`: legacy-shaped CSV export
  - `finalize_run_csv(result, out_path)`      : run-scoped CSV terminal artifact
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from field_schema.contract import SchemaField
from layout_extract.doc_graph import DocGraph, build_doc_graph
from layout_extract.export_csv import to_legacy_csv
from layout_extract.field_chat import FieldChatState
from layout_extract.field_chat_graph import build_field_chat_graph, slot_from_state
from layout_extract.field_overlay import FieldSubgraph
from layout_extract.llm import LLMClient
from layout_extract.runner import finalize_run_csv
from layout_extract.slot import FieldSlot


async def run_field_chat(
    *,
    doc_graph: DocGraph,
    field_subgraph: FieldSubgraph,
    schema_field: SchemaField,
    state_root: str | Path,
    run_id: str,
    llm: LLMClient | None = None,
    schema_sha: str = "",
    evidence_budget_tokens: int = 512,
    wonder_round: int = 0,
    max_wonder_rounds: int = 1,
    finding_block_ids: list[str] | None = None,
) -> FieldSlot:
    """Run one field-agent LangGraph invocation and return a `FieldSlot`."""
    llm = llm or LLMClient()
    state = FieldChatState(
        doc_id=doc_graph.doc_id,
        field_id=schema_field.name,
        run_id=run_id,
        schema_field={
            "name": schema_field.name,
            "type": schema_field.type,
            "physical_type": schema_field.physical_type,
        },
        evidence_budget_tokens=int(evidence_budget_tokens),
        finding_block_ids=list(finding_block_ids or []),
        wonder_round=int(wonder_round),
        max_wonder_rounds=int(max_wonder_rounds),
    )
    graph = build_field_chat_graph(
        doc_graph=doc_graph,
        field_subgraph=field_subgraph,
        schema_field=schema_field,
        llm=llm,
        state_root=str(state_root),
        schema_sha=schema_sha,
    )
    final_state_dict: dict[str, Any] = await graph.ainvoke(state)
    final_state = FieldChatState(
        doc_id=state.doc_id,
        field_id=state.field_id,
        run_id=state.run_id,
        schema_field=state.schema_field,
        evidence_budget_tokens=state.evidence_budget_tokens,
        prior_traversals=list(final_state_dict.get("prior_traversals", state.prior_traversals)),
        prior_reasoning_traces=list(
            final_state_dict.get("prior_reasoning_traces", state.prior_reasoning_traces)
        ),
        prior_hypotheses=list(final_state_dict.get("prior_hypotheses", state.prior_hypotheses)),
        finding_block_ids=list(state.finding_block_ids),
        current_hypothesis=str(final_state_dict.get("current_hypothesis", "")),
        current_confidence=float(final_state_dict.get("current_confidence", 0.0)),
        contradiction_flags=list(
            final_state_dict.get("contradiction_flags", state.contradiction_flags)
        ),
        final_value=final_state_dict.get("final_value"),
        final_status=str(final_state_dict.get("final_status") or "null_unresolved"),
        final_evidence_block_ids=list(final_state_dict.get("final_evidence_block_ids", [])),
        hop_count=int(final_state_dict.get("hop_count", 0)),
        wonder_round=state.wonder_round,
        max_wonder_rounds=state.max_wonder_rounds,
        wonder_enqueued=bool(final_state_dict.get("wonder_enqueued", False)),
    )
    return slot_from_state(
        final_state,
        policy_hop_radius=field_subgraph.hop_radius_used,
        wonder_enqueued_round0=bool(final_state_dict.get("wonder_enqueued", False)),
    )


def export_csv(
    *,
    corpus,
    doc_graphs,
    out_path: str | Path,
    labeled_headers: bool = True,
) -> Path:
    """Export corpus results to the legacy-compatible CSV shape."""
    return to_legacy_csv(
        corpus=corpus,
        doc_graphs=doc_graphs,
        out_path=out_path,
        labeled_headers=labeled_headers,
    )


__all__ = [
    "build_doc_graph",
    "run_field_chat",
    "export_csv",
    "finalize_run_csv",
]
