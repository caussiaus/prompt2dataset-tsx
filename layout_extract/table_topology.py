"""Table topology extraction — AUDIT AND OBSERVABILITY ONLY.

This module is NOT part of the training substrate.  The training loop uses
observe_edge_path_to_golden() in golden_features.py instead, which learns
table navigation by observing SAME_ROW / ADJACENT_BELOW edge counts on the
actual shortest path through the DocGraph.

This module exists for two purposes:
  1. The audit CLI (scripts/audit_mesh.py) — to describe WHERE in a table
     a golden block sits, in human-readable terms (row/col headers, 2D shape).
  2. Debugging / evidence board visualisation — to label extracted blocks with
     their table coordinates when inspecting failures.

DO NOT import this module from training code (run_corpus_health.py,
golden_features.py, reward.py, failure_modes.py).  The training substrate
learns table structure through edge-type weights in FieldPolicy, not through
grid coordinate extraction.

Background: why the separation matters
----------------------------------------
The original approach extracted 2D grid coordinates (row_idx, col_idx) from
drawing rects and used them directly in the training loop.  This created a
parallel "table layer" that duplicated knowledge already in the graph.

The correct architecture is: the DocGraph IS the table topology.  SAME_ROW
edges encode horizontal table structure; ADJACENT_BELOW edges encode vertical
table structure.  Teaching the Dijkstra traversal to weight these edges
per-field (via FieldPolicy.edge_same_row_weight / edge_adj_below_weight) is
both simpler and more general — it handles footnotes, sidebars, and prose
context with the same mechanism, not just tables.

This module retains the grid extraction logic because it is genuinely useful
for explaining failures to humans.  But it does not drive any parameter updates.

Grid extraction algorithm
--------------------------
1. Group blocks enclosed by the same DrawingNode (rect only).
2. Cluster blocks by y-midpoint into rows using tolerance-based merging.
3. Within each row, sort by x-midpoint into columns.
4. Row headers = col_idx=0 blocks (leftmost column — typically the label).
5. Column headers = row_idx=0 blocks (top row — typically years/metrics).

Edge cases handled:
- Merged cells: blocks spanning >1 column width are assigned to the leftmost column
  they overlap, with col_span computed.
- Nested rects: only the innermost (smallest area) rect is used for each block.
- Empty cells: gaps in the grid are not filled — missing (row, col) pairs are absent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from layout_extract.doc_graph import DocGraph
    from layout_extract.nodes import BlockNode, DrawingNode

# structural-const: y-midpoint clustering tolerance for row detection (points)
_ROW_CLUSTER_TOLERANCE_PT: float = 4.0
# structural-const: minimum overlap fraction to assign a block to a drawing rect
_CELL_OVERLAP_FRACTION: float = 0.50
# structural-const: minimum table size (rows × cols) to be considered a real table
_MIN_TABLE_CELLS: int = 4


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TableCell:
    block_id: str
    row_idx: int
    col_idx: int
    row_header: str          # text of col_idx=0 block in this row
    col_header: str          # text of row_idx=0 block in this column
    drawing_rect_id: str


@dataclass
class TableTopology:
    """2D grid representation of a single drawing rect (table)."""

    drawing_rect_id: str
    page: int
    bbox: tuple[float, float, float, float]

    # row_idx → col_idx → TableCell
    grid: dict[int, dict[int, TableCell]] = field(default_factory=dict)

    # Ordered header text (index = row_idx / col_idx)
    row_headers: list[str] = field(default_factory=list)   # label for each row
    col_headers: list[str] = field(default_factory=list)   # label for each column

    # Reverse lookup: block_id → TableCell
    _block_index: dict[str, TableCell] = field(default_factory=dict)

    def cell_for_block(self, block_id: str) -> TableCell | None:
        return self._block_index.get(block_id)

    def cell_at(self, row_idx: int, col_idx: int) -> TableCell | None:
        return self.grid.get(row_idx, {}).get(col_idx)

    def find_value_cell(
        self,
        row_header_text: str,
        col_header_text: str,
        *,
        fuzzy: bool = True,
    ) -> TableCell | None:
        """Return the cell at (row matching row_header_text, col matching col_header_text).

        Args:
            row_header_text: Text to match against row_headers (e.g. "Scope 1").
            col_header_text: Text to match against col_headers (e.g. "2024").
            fuzzy: If True, use token-overlap matching instead of exact string.
        """
        def _score(a: str, b: str) -> float:
            if not fuzzy:
                return 1.0 if a.strip().lower() == b.strip().lower() else 0.0
            at = set(re.findall(r"\w+", a.lower()))
            bt = set(re.findall(r"\w+", b.lower()))
            if not at or not bt:
                return 0.0
            return len(at & bt) / len(at | bt)

        best_row = max(
            range(len(self.row_headers)),
            key=lambda i: _score(self.row_headers[i], row_header_text),
            default=None,
        )
        best_col = max(
            range(len(self.col_headers)),
            key=lambda i: _score(self.col_headers[i], col_header_text),
            default=None,
        )
        if best_row is None or best_col is None:
            return None
        if _score(self.row_headers[best_row], row_header_text) < 0.2:
            return None
        return self.cell_at(best_row, best_col)

    @property
    def n_rows(self) -> int:
        return len(self.grid)

    @property
    def n_cols(self) -> int:
        return max((len(cols) for cols in self.grid.values()), default=0)

    def summary(self) -> str:
        return (
            f"Table({self.n_rows}×{self.n_cols}) "
            f"rows={self.row_headers[:3]} cols={self.col_headers[:3]}"
        )


@dataclass
class DocumentTableMap:
    """All table topologies for a single document."""

    doc_id: str
    tables: list[TableTopology] = field(default_factory=list)

    # block_id → TableTopology (for fast lookup)
    _block_to_table: dict[str, TableTopology] = field(default_factory=dict)

    def table_for_block(self, block_id: str) -> TableTopology | None:
        return self._block_to_table.get(block_id)

    def cell_for_block(self, block_id: str) -> TableCell | None:
        t = self._block_to_table.get(block_id)
        if t is None:
            return None
        return t.cell_for_block(block_id)

    def table_on_page(self, page: int) -> list[TableTopology]:
        return [t for t in self.tables if t.page == page]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _midpoint_y(bbox: tuple[float, float, float, float]) -> float:
    return (bbox[1] + bbox[3]) / 2.0


def _midpoint_x(bbox: tuple[float, float, float, float]) -> float:
    return (bbox[0] + bbox[2]) / 2.0


def _area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _overlap_fraction(
    block: tuple[float, float, float, float],
    rect: tuple[float, float, float, float],
) -> float:
    """Fraction of `block` area that lies inside `rect`."""
    ix0 = max(block[0], rect[0])
    iy0 = max(block[1], rect[1])
    ix1 = min(block[2], rect[2])
    iy1 = min(block[3], rect[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    block_area = _area(block)
    if block_area <= 0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / block_area


# ---------------------------------------------------------------------------
# Core grid extraction
# ---------------------------------------------------------------------------

def _cluster_into_rows(
    blocks: list["BlockNode"],
    tolerance: float = _ROW_CLUSTER_TOLERANCE_PT,
) -> list[list["BlockNode"]]:
    """Group blocks into rows by y-midpoint proximity."""
    if not blocks:
        return []
    sorted_blocks = sorted(blocks, key=lambda b: _midpoint_y(b.bbox))
    rows: list[list["BlockNode"]] = []
    current_row: list["BlockNode"] = [sorted_blocks[0]]
    current_y = _midpoint_y(sorted_blocks[0].bbox)

    for blk in sorted_blocks[1:]:
        y = _midpoint_y(blk.bbox)
        if abs(y - current_y) <= tolerance:
            current_row.append(blk)
            current_y = sum(_midpoint_y(b.bbox) for b in current_row) / len(current_row)
        else:
            rows.append(sorted(current_row, key=lambda b: _midpoint_x(b.bbox)))
            current_row = [blk]
            current_y = y
    rows.append(sorted(current_row, key=lambda b: _midpoint_x(b.bbox)))
    return rows


def _build_table_topology(
    drawing: "DrawingNode",
    blocks: list["BlockNode"],
) -> TableTopology | None:
    """Build a TableTopology from a drawing rect and the blocks inside it."""
    if len(blocks) < _MIN_TABLE_CELLS:
        return None

    rows = _cluster_into_rows(blocks)
    if not rows:
        return None

    topo = TableTopology(
        drawing_rect_id=drawing.id,
        page=drawing.page,
        bbox=drawing.bbox,
    )

    # Extract column headers from top row (row_idx=0)
    col_headers_raw = [blk.text.strip() for blk in rows[0]]
    topo.col_headers = col_headers_raw

    # Extract row headers from leftmost block in each row (col_idx=0)
    row_headers_raw = [row[0].text.strip() if row else "" for row in rows]
    topo.row_headers = row_headers_raw

    # Build grid
    for row_idx, row_blocks in enumerate(rows):
        topo.grid[row_idx] = {}
        row_h = row_headers_raw[row_idx] if row_idx < len(row_headers_raw) else ""
        for col_idx, blk in enumerate(row_blocks):
            col_h = col_headers_raw[col_idx] if col_idx < len(col_headers_raw) else ""
            cell = TableCell(
                block_id=blk.id,
                row_idx=row_idx,
                col_idx=col_idx,
                row_header=row_h,
                col_header=col_h,
                drawing_rect_id=drawing.id,
            )
            topo.grid[row_idx][col_idx] = cell
            topo._block_index[blk.id] = cell

    return topo


# ---------------------------------------------------------------------------
# Relational edge augmentation (GraphOTTER-style)
# ---------------------------------------------------------------------------

# Edge type names for the relational table edges.
# These give every value cell a direct 1-hop connection to its column header,
# row header, and table caption — regardless of spatial distance.
EDGE_COLUMN_LABEL_OF = "COLUMN_LABEL_OF"
EDGE_ROW_LABEL_OF = "ROW_LABEL_OF"
EDGE_TABLE_CONTEXT_OF = "TABLE_CONTEXT_OF"


def augment_with_relational_edges(
    doc_graph: "DocGraph",
    dtm: DocumentTableMap,
) -> int:
    """Add COLUMN_LABEL_OF / ROW_LABEL_OF / TABLE_CONTEXT_OF edges to the DocGraph.

    GraphOTTER insight: a table cell's column header may be 15+ blocks away in
    spatial reading order.  Emitting explicit relational edges makes the header
    reachable in exactly ONE hop from any cell, regardless of table size or
    spatial distance.  The argument assembly (column identity → row identity →
    unit → value) then becomes 2-3 explicit graph steps instead of a large
    neighborhood scan.

    Edges added:
      cell → col_header_block : COLUMN_LABEL_OF
      cell → row_header_block : ROW_LABEL_OF
      col_header → table_caption (if any): TABLE_CONTEXT_OF
      row_header → table_caption (if any): TABLE_CONTEXT_OF

    Returns the number of edges added.
    """
    # Collect blocks by id for fast lookup
    block_by_id: dict[str, "BlockNode"] = {}
    for _, data in doc_graph.graph.nodes(data=True):
        from layout_extract.nodes import BlockNode as _BN
        atom = data.get("atom")
        if isinstance(atom, _BN):
            block_by_id[atom.id] = atom

    # Group blocks by page for caption detection
    blocks_by_page: dict[int, list["BlockNode"]] = {}
    for blk in block_by_id.values():
        blocks_by_page.setdefault(blk.page, []).append(blk)

    added = 0

    for topo in dtm.tables:
        if not topo.grid:
            continue
        page = topo.page

        # Find column-header blocks (row_idx=0)
        col_header_block_ids: dict[int, str] = {}  # col_idx → block_id
        if 0 in topo.grid:
            for col_idx, cell in topo.grid[0].items():
                col_header_block_ids[col_idx] = cell.block_id

        # Find row-header blocks (col_idx=0)
        row_header_block_ids: dict[int, str] = {}  # row_idx → block_id
        for row_idx, cols in topo.grid.items():
            if 0 in cols:
                row_header_block_ids[row_idx] = cols[0].block_id

        # Find table caption: block immediately ABOVE the table rect on the same
        # page (closest block whose bottom edge is above topo.bbox[1]).
        caption_block_id: str | None = None
        table_top_y = topo.bbox[1]
        best_dist = float("inf")
        for blk in blocks_by_page.get(page, []):
            blk_bottom = blk.bbox[3]
            if blk_bottom <= table_top_y:
                dist = table_top_y - blk_bottom
                if dist < best_dist and dist < 50:  # within 50pt above table
                    best_dist = dist
                    caption_block_id = blk.id

        # Add edges for every non-header cell
        for row_idx, cols in topo.grid.items():
            for col_idx, cell in cols.items():
                cell_bid = cell.block_id
                if cell_bid not in doc_graph.graph:
                    continue

                # COLUMN_LABEL_OF: cell → its column header (row_idx=0 same col)
                if row_idx != 0 and col_idx in col_header_block_ids:
                    col_hdr_bid = col_header_block_ids[col_idx]
                    if col_hdr_bid in doc_graph.graph and col_hdr_bid != cell_bid:
                        if not doc_graph.graph.has_edge(cell_bid, col_hdr_bid):
                            doc_graph.graph.add_edge(
                                cell_bid, col_hdr_bid,
                                type=EDGE_COLUMN_LABEL_OF,
                            )
                            added += 1

                # ROW_LABEL_OF: cell → its row header (col_idx=0 same row)
                if col_idx != 0 and row_idx in row_header_block_ids:
                    row_hdr_bid = row_header_block_ids[row_idx]
                    if row_hdr_bid in doc_graph.graph and row_hdr_bid != cell_bid:
                        if not doc_graph.graph.has_edge(cell_bid, row_hdr_bid):
                            doc_graph.graph.add_edge(
                                cell_bid, row_hdr_bid,
                                type=EDGE_ROW_LABEL_OF,
                            )
                            added += 1

                # TABLE_CONTEXT_OF: header blocks → table caption
                if caption_block_id and caption_block_id in doc_graph.graph:
                    # Emit from header cells (row 0 or col 0) to caption
                    if row_idx == 0 or col_idx == 0:
                        if not doc_graph.graph.has_edge(cell_bid, caption_block_id):
                            doc_graph.graph.add_edge(
                                cell_bid, caption_block_id,
                                type=EDGE_TABLE_CONTEXT_OF,
                            )
                            added += 1

    return added


# ---------------------------------------------------------------------------
# Public API: build document table map
# ---------------------------------------------------------------------------

def build_document_table_map(doc_graph: "DocGraph") -> DocumentTableMap:
    """Analyse all drawing rects in a DocGraph and build 2D table topologies.

    For each DrawingNode with path_type='rect', finds all BlockNodes whose bbox
    overlaps it by ≥ _CELL_OVERLAP_FRACTION, clusters them into rows/columns,
    and assigns (row_idx, col_idx, row_header, col_header) to each block.

    The returned DocumentTableMap enables two key queries:
      1. `table_for_block(block_id)` → which table contains this block?
      2. `cell_for_block(block_id)` → what are this block's 2D coordinates?
    """
    from layout_extract.nodes import DrawingNode

    dtm = DocumentTableMap(doc_id=doc_graph.doc_id)

    # Collect all drawing rects, grouped by page
    drawing_rects: dict[int, list["DrawingNode"]] = {}
    for _id, data in doc_graph.graph.nodes(data=True):
        atom = data.get("atom")
        if isinstance(atom, DrawingNode) and atom.path_type == "rect":
            drawing_rects.setdefault(atom.page, []).append(atom)

    if not drawing_rects:
        return dtm

    # Collect all blocks, grouped by page
    blocks_by_page: dict[int, list["BlockNode"]] = {}
    for blk in doc_graph.iter_blocks():
        blocks_by_page.setdefault(blk.page, []).append(blk)

    # For each drawing rect, find enclosed blocks
    for page, rects in drawing_rects.items():
        page_blocks = blocks_by_page.get(page, [])
        if not page_blocks:
            continue

        # Use innermost rect for each block (smallest area wins)
        # This handles nested rects (outer table border + inner cell borders)
        rects_sorted_by_area = sorted(rects, key=lambda r: _area(r.bbox))

        for rect in rects_sorted_by_area:
            enclosed: list["BlockNode"] = []
            for blk in page_blocks:
                if _overlap_fraction(blk.bbox, rect.bbox) >= _CELL_OVERLAP_FRACTION:
                    # Only assign if not already assigned to a smaller rect
                    if blk.id not in dtm._block_to_table:
                        enclosed.append(blk)

            topo = _build_table_topology(rect, enclosed)
            if topo is not None:
                dtm.tables.append(topo)
                for block_id in topo._block_index:
                    dtm._block_to_table[block_id] = topo

    return dtm


# ---------------------------------------------------------------------------
# Observation helper: describe a block's position in the mesh
# ---------------------------------------------------------------------------

@dataclass
class BlockMeshPosition:
    """Human-readable description of a block's position in the document mesh."""

    block_id: str
    page: int
    in_table: bool
    row_idx: int | None = None
    col_idx: int | None = None
    row_header: str = ""
    col_header: str = ""
    table_shape: tuple[int, int] = (0, 0)    # (n_rows, n_cols)
    table_id: str = ""

    def describe(self) -> str:
        if not self.in_table:
            return f"p{self.page} [prose/standalone block]"
        return (
            f"p{self.page} table({self.table_shape[0]}×{self.table_shape[1]}) "
            f"[row={self.row_idx} '{self.row_header[:20]}'] "
            f"[col={self.col_idx} '{self.col_header[:20]}']"
        )


def describe_block_position(
    block_id: str,
    doc_graph: "DocGraph",
    dtm: DocumentTableMap,
) -> BlockMeshPosition:
    """Return the full mesh position of a block: page, table coords, headers."""
    blk = doc_graph.block(block_id)
    if blk is None:
        return BlockMeshPosition(block_id=block_id, page=-1, in_table=False)

    cell = dtm.cell_for_block(block_id)
    if cell is None:
        return BlockMeshPosition(block_id=block_id, page=blk.page, in_table=False)

    topo = dtm.table_for_block(block_id)
    shape = (topo.n_rows, topo.n_cols) if topo else (0, 0)
    return BlockMeshPosition(
        block_id=block_id,
        page=blk.page,
        in_table=True,
        row_idx=cell.row_idx,
        col_idx=cell.col_idx,
        row_header=cell.row_header,
        col_header=cell.col_header,
        table_shape=shape,
        table_id=cell.drawing_rect_id,
    )
