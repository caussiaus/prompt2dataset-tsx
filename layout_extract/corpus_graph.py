"""Corpus-level graph and slot index.

Aggregates per-doc results into a single corpus structure where:
  - Each FieldSlot is a node tagged by (doc_id, field_id, value, status).
  - CorpusFieldNode aggregates all slots for a given field_id; this is the
    object the policy layer attaches to.
  - Edges between slots are written by `congruency.py`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx

from field_schema.contract import SchemaContract, SchemaField
from layout_extract.doc_graph import DocGraph
from layout_extract.slot import FieldSlot


@dataclass
class CorpusGraph:
    schema: SchemaContract
    slots: list[FieldSlot] = field(default_factory=list)
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)

    def slots_for(self, field_id: str) -> list[FieldSlot]:
        # perf-debt: index slots by field_id at construction. Currently O(n)
        # per call, called pairwise in congruency.write_congruency_edges.
        # Fine at 5–50 PDFs × 35 fields; revisit at 200+ docs × 500+ fields.
        return [s for s in self.slots if s.field_id == field_id]

    def slots_for_doc(self, doc_id: str) -> list[FieldSlot]:
        return [s for s in self.slots if s.doc_id == doc_id]

    def slot(self, doc_id: str, field_id: str) -> FieldSlot | None:
        for s in self.slots:
            if s.doc_id == doc_id and s.field_id == field_id:
                return s
        return None

    def doc_ids(self) -> list[str]:
        return sorted({s.doc_id for s in self.slots})

    def field_ids(self) -> list[str]:
        return sorted({s.field_id for s in self.slots})


def _slot_node_id(slot: FieldSlot) -> str:
    return f"slot::{slot.doc_id}::{slot.field_id}"


def _corpus_field_node_id(field_id: str) -> str:
    return f"corpus_field::{field_id}"


def merge_doc_graphs(
    schema: SchemaContract,
    slots: Iterable[FieldSlot],
) -> CorpusGraph:
    """Build a corpus graph from a flat list of FieldSlots."""
    slots_list = list(slots)
    g: nx.DiGraph = nx.DiGraph()

    field_buckets: dict[str, list[str]] = defaultdict(list)
    for s in slots_list:
        node_id = _slot_node_id(s)
        g.add_node(
            node_id,
            kind="slot",
            doc_id=s.doc_id,
            field_id=s.field_id,
            value=s.value,
            status=s.status,
            confidence=s.confidence,
            precision=float(getattr(s, "precision", s.confidence)),
            recall=float(getattr(s, "recall", s.confidence)),
            evidence_block_ids=list(s.evidence_block_ids),
            reasoning_trace_id=s.reasoning_trace_id,
            policy_hop_radius=int(getattr(s, "policy_hop_radius", 0)),
            mesh_final_role=str(getattr(s, "mesh_final_role", "")),
        )
        field_buckets[s.field_id].append(node_id)

    for fid, slot_ids in field_buckets.items():
        cnode = _corpus_field_node_id(fid)
        try:
            sf = schema.by_name(fid)
        except KeyError:
            sf = None
        g.add_node(
            cnode,
            kind="corpus_field",
            field_id=fid,
            schema={
                "physical_type": sf.physical_type if sf else "",
                "nullable": sf.nullable if sf else True,
                "required": sf.required if sf else False,
                "has_enum": sf.has_enum() if sf else False,
            },
        )
        for sid in slot_ids:
            g.add_edge(cnode, sid, type="AGGREGATES")

    return CorpusGraph(schema=schema, slots=slots_list, graph=g)
