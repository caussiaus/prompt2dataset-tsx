"""Doc-graph persistence as JSONL sidecars.

Designed for the dev sample (5 PDFs); a Kuzu/SQLite swap is the future
upgrade path. The on-disk format is line-oriented so partial writes during
a crash are recoverable. The first line is a header record; the rest are
node and edge records.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import networkx as nx

from layout_extract.doc_graph import DocGraph
from layout_extract.nodes import BlockNode, DrawingNode, SpanNode


def _atom_to_dict(atom: Any) -> dict[str, Any]:
    d = asdict(atom)
    d["__cls__"] = type(atom).__name__
    return d


def _atom_from_dict(d: dict[str, Any]) -> Any:
    cls_name = d.pop("__cls__")
    if cls_name == "BlockNode":
        return BlockNode(**{**d, "bbox": tuple(d["bbox"])})
    if cls_name == "SpanNode":
        return SpanNode(**{**d, "bbox": tuple(d["bbox"])})
    if cls_name == "DrawingNode":
        return DrawingNode(**{**d, "bbox": tuple(d["bbox"])})
    raise ValueError(f"unknown atom class: {cls_name}")


def dump(doc_graph: DocGraph, path: str | Path) -> Path:
    """Write the doc graph to JSONL. Returns the resolved path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        header = {
            "kind": "header",
            "doc_id": doc_graph.doc_id,
            "pdf_path": doc_graph.pdf_path,
            "page_count": doc_graph.page_count,
            "node_count": doc_graph.graph.number_of_nodes(),
            "edge_count": doc_graph.graph.number_of_edges(),
        }
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")

        for node_id, data in doc_graph.graph.nodes(data=True):
            atom = data.get("atom")
            if atom is None:
                continue
            rec = {"kind": "node", "id": node_id, "atom": _atom_to_dict(atom)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        for u, v, data in doc_graph.graph.edges(data=True):
            rec = {"kind": "edge", "u": u, "v": v, "type": data.get("type", "")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return out


def load(path: str | Path) -> DocGraph:
    p = Path(path)
    g: nx.DiGraph = nx.DiGraph()
    header: dict[str, Any] = {}
    with p.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            kind = rec.get("kind")
            if kind == "header":
                header = rec
            elif kind == "node":
                atom = _atom_from_dict(rec["atom"])
                g.add_node(rec["id"], atom=atom)
            elif kind == "edge":
                g.add_edge(rec["u"], rec["v"], type=rec.get("type", ""))

    return DocGraph(
        doc_id=header.get("doc_id", ""),
        pdf_path=header.get("pdf_path", ""),
        page_count=int(header.get("page_count", 0)),
        graph=g,
    )
