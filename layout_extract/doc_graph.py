"""Per-document graph builder.

Composes per-page graphs into a single document graph, adds inter-page
`READING_ORDER` edges between consecutive pages' last/first blocks, and
exposes the encryption guard required by the design contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import fitz
import networkx as nx

from layout_extract.nodes import BlockNode
from layout_extract.page_graph import build_page_graph


class CorpusIngestError(RuntimeError):
    """Raised when a PDF cannot be ingested (encrypted, unreadable, zero-block)."""

    def __init__(self, path: str | Path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = str(path)
        self.reason = reason


@dataclass
class DocGraph:
    doc_id: str
    pdf_path: str
    page_count: int
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)

    def iter_blocks(self) -> Iterator[BlockNode]:
        for _id, data in self.graph.nodes(data=True):
            atom = data.get("atom")
            if isinstance(atom, BlockNode):
                yield atom

    def block(self, block_id: str) -> BlockNode | None:
        data = self.graph.nodes.get(block_id)
        if not data:
            return None
        atom = data.get("atom")
        return atom if isinstance(atom, BlockNode) else None

    def edge_types(self) -> set[str]:
        return {data.get("type", "") for _u, _v, data in self.graph.edges(data=True)}


def build_doc_graph(pdf_path: str | Path, *, doc_id: str | None = None) -> DocGraph:
    """Open a PDF and build its spatial graph.

    Raises:
        CorpusIngestError: if the PDF is encrypted, unreadable, or has zero
            text blocks (per the Phase 0a contract).
    """
    p = Path(pdf_path)
    try:
        doc = fitz.open(str(p))
    except Exception as exc:
        raise CorpusIngestError(p, f"open_failed: {exc}")

    try:
        if doc.is_encrypted:
            raise CorpusIngestError(p, "encrypted")

        did = doc_id or p.stem
        composed: nx.DiGraph = nx.DiGraph()
        last_block_per_page: dict[int, BlockNode] = {}
        first_block_per_page: dict[int, BlockNode] = {}

        for page in doc:
            sub = build_page_graph(did, page)
            composed.update(sub)

            page_blocks = sorted(
                (data["atom"] for _id, data in sub.nodes(data=True) if isinstance(data.get("atom"), BlockNode)),
                key=lambda b: (b.bbox[1], b.bbox[0]),
            )
            if page_blocks:
                first_block_per_page[page.number] = page_blocks[0]
                last_block_per_page[page.number] = page_blocks[-1]

        block_count = sum(
            1 for _id, data in composed.nodes(data=True) if isinstance(data.get("atom"), BlockNode)
        )
        if block_count == 0:
            raise CorpusIngestError(p, "zero_text_blocks")

        for page_no, last_blk in last_block_per_page.items():
            nxt = first_block_per_page.get(page_no + 1)
            if nxt is not None:
                composed.add_edge(last_blk.id, nxt.id, type="READING_ORDER")

        dg = DocGraph(
            doc_id=did,
            pdf_path=str(p),
            page_count=doc.page_count,
            graph=composed,
        )

        # Augment with relational table edges (GraphOTTER-style):
        # COLUMN_LABEL_OF / ROW_LABEL_OF / TABLE_CONTEXT_OF edges give every
        # table cell a 1-hop path to its column header, row header, and caption
        # regardless of spatial distance.
        try:
            from layout_extract.table_topology import (
                build_document_table_map,
                augment_with_relational_edges,
            )
            dtm = build_document_table_map(dg)
            augment_with_relational_edges(dg, dtm)
        except Exception:
            pass  # Relational edge augmentation is non-critical; degrade gracefully

        return dg
    finally:
        doc.close()
