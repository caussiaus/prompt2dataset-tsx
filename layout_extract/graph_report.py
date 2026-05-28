"""Aggregate graph substrate statistics for artifact bundle."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import networkx as nx

from field_schema.contract import SchemaContract
from layout_extract.doc_graph import DocGraph
from layout_extract.field_overlay import FieldBinding
from layout_extract.wonder import iter_queue


def wonder_rate_per_field(
    state_root: str | Path, run_id: str, field_ids: list[str], *, n_docs: int
) -> dict[str, float]:
    per_field_docs: defaultdict[str, set[str]] = defaultdict(set)
    sr = Path(state_root)
    try:
        for req in iter_queue(sr, run_id):
            key = getattr(req, "origin_field_id", "") or getattr(req, "schema_field_name", "")
            if isinstance(key, str) and key in field_ids:
                doc_key = getattr(req, "origin_doc_id", "?")
                per_field_docs[key].add(str(doc_key))
    except Exception:
        return {fid: 0.0 for fid in field_ids}
    denom = max(1, int(n_docs))
    return {fid: float(len(per_field_docs[fid])) / denom for fid in field_ids}


def build_graph_report_json(
    *,
    doc_graphs: dict[str, DocGraph],
    bindings: dict[str, FieldBinding],
    state_root: str | Path,
    run_id: str,
    schema: SchemaContract,
) -> dict[str, object]:
    node_counts_by_doc: dict[str, int] = {}
    edge_counts_by_doc: dict[str, int] = {}
    edge_type_hist: defaultdict[str, int] = defaultdict(int)
    densities: list[float] = []
    avg_degrees: list[float] = []

    for doc_id, dg in doc_graphs.items():
        g = dg.graph
        nb = nx.number_of_nodes(g)
        ne = nx.number_of_edges(g)
        node_counts_by_doc[doc_id] = nb
        edge_counts_by_doc[doc_id] = ne
        if nb:
            densities.append(ne / max(1.0, nb * (nb - 1)))
            avg_degrees.append(sum(dict(g.degree()).values()) / nb)
        for _u, _v, dat in g.edges(data=True):
            et = str(dat.get("type", "")).strip()
            if et:
                edge_type_hist[et] += 1

    fids = [f.name for f in schema.fields]
    wf = wonder_rate_per_field(state_root, run_id, fids, n_docs=len(doc_graphs))

    return {
        "run_id": run_id,
        "doc_count": len(doc_graphs),
        "aggregate": {
            "total_nodes": int(sum(node_counts_by_doc.values())),
            "total_edges": int(sum(edge_counts_by_doc.values())),
            "average_density": sum(densities) / len(densities) if densities else 0.0,
            "average_degree_mean": sum(avg_degrees) / len(avg_degrees) if avg_degrees else 0.0,
            "edge_types": dict(edge_type_hist),
        },
        "per_doc": {"nodes": node_counts_by_doc, "edges": edge_counts_by_doc},
        "wonder_requests_per_field": wf,
        "bindings": {
            doc_id: {fs.field_id: len(fs.relevant_block_ids) for fs in bdg.bindings}
            for doc_id, bdg in bindings.items()
        },
    }


def write_graph_report(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
