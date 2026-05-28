"""Optional per-doc diagnostics for long runs (pointer-based provenance only).

Writes under ``<state_root>/diagnostics/<run_id>/`` when enabled via env
``PROMPT2DATASET_DIAG_AFTER_EACH_DOC=1`` from :func:`layout_extract.runner.run_corpus`.

Outputs are JSON sidecars for debugging — not a second provenance mechanism:
block IDs and bboxes duplicate references already in :class:`layout_extract.doc_graph.DocGraph`;
large text stays truncated previews only (invariant #7-friendly).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from layout_extract.doc_graph import DocGraph
from layout_extract.nodes import BlockNode

def _text_preview(text: str, max_len: int = 160) -> str:
    t = text.replace("\n", " ").strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 1] + "…"


def serialize_doc_graph_probe(doc_graph: DocGraph, *, edge_cap: int = 80_000) -> dict[str, Any]:
    """Compact graph topology + block bboxes for inspection / overlays."""
    nodes_out: list[dict[str, Any]] = []
    for nid, data in doc_graph.graph.nodes(data=True):
        atom = data.get("atom")
        if isinstance(atom, BlockNode):
            nodes_out.append(
                {
                    "id": nid,
                    "kind": "block",
                    "page": int(atom.page),
                    "bbox": [float(x) for x in atom.bbox],
                    "font_size": float(atom.font_size),
                    "text_preview": _text_preview(atom.text),
                }
            )
        elif atom is not None:
            nodes_out.append(
                {"id": nid, "kind": type(atom).__name__},
            )
        else:
            nodes_out.append({"id": nid, "kind": "bare"})

    edges_raw = [(u, v, str(d.get("type", "") or "")) for u, v, d in doc_graph.graph.edges(data=True)]
    truncated = len(edges_raw) > edge_cap
    edges_trim = edges_raw[:edge_cap] if truncated else edges_raw
    edges_out = [{"u": u, "v": v, "type": t} for u, v, t in edges_trim]

    return {
        "doc_id": doc_graph.doc_id,
        "pdf_path": doc_graph.pdf_path,
        "page_count": int(doc_graph.page_count),
        "node_counts_by_kind": _node_kind_histogram(doc_graph),
        "block_node_count": sum(1 for n in nodes_out if n.get("kind") == "block"),
        "edges_total": len(edges_raw),
        "edges_truncated": truncated,
        "edges": edges_out,
        "nodes": nodes_out,
    }


def _node_kind_histogram(doc_graph: DocGraph) -> dict[str, int]:
    hist: dict[str, int] = {}
    for _nid, data in doc_graph.graph.nodes(data=True):
        atom = data.get("atom")
        kind = type(atom).__name__ if atom is not None else "bare"
        hist[kind] = hist.get(kind, 0) + 1
    return hist


def serialize_round0_slots(doc_result: Any) -> list[dict[str, Any]]:
    """Slots after this doc finished round-0 field_chat (pre-wonder batch)."""
    return [asdict(s) for s in doc_result.slots]


def export_after_each_doc(*, state_root: Path, run_id: str, doc_result: Any) -> Path:
    """Write diagnostics for one completed document in the corpus loop."""
    root = state_root / "diagnostics" / run_id / doc_result.doc_id
    root.mkdir(parents=True, exist_ok=True)

    graph_path = root / "doc_graph_probe.json"
    graph_path.write_text(
        json.dumps(serialize_doc_graph_probe(doc_result.doc_graph), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    slots_path = root / "slots_round0.json"
    slots_path.write_text(
        json.dumps(
            {
                "doc_id": doc_result.doc_id,
                "pdf_path": doc_result.pdf_path,
                "run_id": run_id,
                "note": "Captured after doc pipeline; corpus-wide wonder round may revise some slots later.",
                "slots": serialize_round0_slots(doc_result),
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    binding_path = root / "bindings_summary.json"
    binding_summ = [
        {
            "field_id": fs.field_id,
            "hop_radius_used": fs.hop_radius_used,
            "anchor_block_ids": list(fs.anchor_block_ids),
            "relevant_block_count": len(fs.relevant_block_ids),
            "edge_types_traversed_sample": list(fs.edge_types_traversed[:32]),
        }
        for fs in doc_result.binding.bindings
    ]
    binding_path.write_text(json.dumps(binding_summ, indent=2, ensure_ascii=False), encoding="utf-8")

    marker = root / "EXPORTED_AT.txt"
    marker.write_text(
        "round0_export\npointer-based; use block ids with doc_graph_probe.json bboxes.\n",
        encoding="utf-8",
    )
    return root


def diagnostics_enabled() -> bool:
    v = os.environ.get("PROMPT2DATASET_DIAG_AFTER_EACH_DOC", "").strip().lower()
    return v in {"1", "true", "yes", "on"}
