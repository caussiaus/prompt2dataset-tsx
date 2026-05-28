"""Per-page graph builder.

Reads a single PyMuPDF `Page` and emits a `networkx.DiGraph` with BlockNode /
SpanNode / DrawingNode atoms and structural edges. The set of edge types
present in a graph is a property of the document, not a contract: agents
traverse whatever edges exist.

Edge types currently emitted:
  - `CONTAINS_SPAN`   : block → span (the span belongs to this block)
  - `ADJACENT_BELOW`  : block_above → block_below if vertically stacked within tolerance
  - `SAME_ROW`        : block ↔ block if horizontally aligned within tolerance
  - `BOUNDED_BY`      : block → drawing if drawing's bbox encloses block (table cell heuristic)
  - `ENCLOSED_BY`     : block → drawing if drawing's bbox encloses block
  - `SAME_RECT`       : block ↔ block if enclosed by the same drawing rect
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import fitz
import networkx as nx

from layout_extract.nodes import (
    BBOX_TOLERANCE_PT,
    LINE_ALIGN_TOLERANCE_PT,
    BlockNode,
    DrawingNode,
    SpanNode,
)


def _bbox_tuple(b: Any) -> tuple[float, float, float, float]:
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))


def _block_bbox(block: dict) -> tuple[float, float, float, float]:
    return _bbox_tuple(block.get("bbox", (0.0, 0.0, 0.0, 0.0)))


def _block_text(block: dict) -> str:
    parts: list[str] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            text = span.get("text", "")
            if text:
                parts.append(text)
        if parts and not parts[-1].endswith((" ", "\n")):
            parts.append(" ")
    return "".join(parts).strip()


def _block_font(block: dict) -> tuple[float, int]:
    sizes: list[float] = []
    flags: list[int] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            sizes.append(float(span.get("size", 0.0)))
            flags.append(int(span.get("flags", 0)))
    avg_size = sum(sizes) / len(sizes) if sizes else 0.0
    weight = max(flags) if flags else 0
    return avg_size, weight


def _build_block_node(doc_id: str, page_no: int, block: dict) -> BlockNode | None:
    if block.get("type", 0) != 0:
        return None
    text = _block_text(block)
    if not text:
        return None
    bbox = _block_bbox(block)
    avg_size, weight = _block_font(block)
    return BlockNode(
        id=BlockNode.make_id(doc_id, page_no, bbox),
        doc_id=doc_id,
        page=page_no,
        bbox=bbox,
        text=text,
        font_size=avg_size,
        font_weight=weight,
    )


def _emit_span_nodes(parent: BlockNode, block: dict) -> list[SpanNode]:
    spans: list[SpanNode] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            text = span.get("text", "")
            if not text:
                continue
            bbox = _bbox_tuple(span.get("bbox", parent.bbox))
            spans.append(
                SpanNode(
                    id=SpanNode.make_id(parent.id, bbox, text),
                    parent_block_id=parent.id,
                    bbox=bbox,
                    text=text,
                    font_name=str(span.get("font", "")),
                    font_size=float(span.get("size", 0.0)),
                    font_flags=int(span.get("flags", 0)),
                    color=int(span.get("color", 0)),
                )
            )
    return spans


def _emit_drawings(doc_id: str, page_no: int, page: fitz.Page) -> list[DrawingNode]:
    drawings: list[DrawingNode] = []
    try:
        raw = page.get_drawings()
    except Exception:
        return drawings
    for d in raw:
        rect = d.get("rect")
        if rect is None:
            continue
        bbox = _bbox_tuple(rect)
        path_type = "rect" if d.get("type") == "f" else d.get("type", "path")
        drawings.append(
            DrawingNode(
                id=DrawingNode.make_id(doc_id, page_no, bbox, str(path_type)),
                doc_id=doc_id,
                page=page_no,
                bbox=bbox,
                path_type=str(path_type),
                stroke_width=float(d.get("width") or 0.0),
            )
        )
    return drawings


def _vertically_adjacent(a: BlockNode, b: BlockNode) -> bool:
    """`b` directly below `a` within tolerance and horizontally overlapping."""
    if a.page != b.page:
        return False
    gap = b.bbox[1] - a.bbox[3]
    if gap < -BBOX_TOLERANCE_PT or gap > 5 * BBOX_TOLERANCE_PT:
        return False
    h_overlap = max(0.0, min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0]))
    return h_overlap > 0


def _same_row(a: BlockNode, b: BlockNode) -> bool:
    if a.page != b.page or a.id == b.id:
        return False
    return abs(a.bbox[1] - b.bbox[1]) <= LINE_ALIGN_TOLERANCE_PT and abs(a.bbox[3] - b.bbox[3]) <= LINE_ALIGN_TOLERANCE_PT


def _bbox_contains(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
    return (
        outer[0] <= inner[0] + BBOX_TOLERANCE_PT
        and outer[1] <= inner[1] + BBOX_TOLERANCE_PT
        and outer[2] + BBOX_TOLERANCE_PT >= inner[2]
        and outer[3] + BBOX_TOLERANCE_PT >= inner[3]
    )


def build_page_graph(doc_id: str, page: fitz.Page) -> nx.DiGraph:
    """Build the spatial subgraph for a single page."""
    g: nx.DiGraph = nx.DiGraph()
    page_no = page.number

    raw = page.get_text("dict") or {}
    blocks: list[BlockNode] = []
    for block in raw.get("blocks", []):
        node = _build_block_node(doc_id, page_no, block)
        if node is None:
            continue
        blocks.append(node)
        g.add_node(node.id, atom=node)
        for span in _emit_span_nodes(node, block):
            g.add_node(span.id, atom=span)
            g.add_edge(node.id, span.id, type="CONTAINS_SPAN")

    enclosed_by_drawing: dict[str, list[str]] = {}
    for d in _emit_drawings(doc_id, page_no, page):
        g.add_node(d.id, atom=d)
        for blk in blocks:
            if _bbox_contains(d.bbox, blk.bbox):
                g.add_edge(blk.id, d.id, type="BOUNDED_BY")
                g.add_edge(blk.id, d.id, type="ENCLOSED_BY")
                enclosed_by_drawing.setdefault(d.id, []).append(blk.id)

    for _did, enclosed_block_ids in enclosed_by_drawing.items():
        if len(enclosed_block_ids) < 2:
            continue
        for a, b in combinations(enclosed_block_ids, 2):
            if not g.has_edge(a, b):
                g.add_edge(a, b, type="SAME_RECT")
            if not g.has_edge(b, a):
                g.add_edge(b, a, type="SAME_RECT")

    blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    for i, a in enumerate(blocks):
        for b in blocks[i + 1 :]:
            if b.bbox[1] - a.bbox[3] > 5 * BBOX_TOLERANCE_PT:
                break
            if _vertically_adjacent(a, b):
                g.add_edge(a.id, b.id, type="ADJACENT_BELOW")

    for i, a in enumerate(blocks):
        for b in blocks[i + 1 :]:
            if _same_row(a, b):
                g.add_edge(a.id, b.id, type="SAME_ROW")
                g.add_edge(b.id, a.id, type="SAME_ROW")

    return g
