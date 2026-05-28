"""Raster scan substrate — 2D address space over BlockNode bboxes.

Two substrates coexist in this codebase:

1. **Bordered table substrate** — :mod:`layout_extract.table_topology` detects
   tables by their PyMuPDF drawing rects, builds a 2D grid keyed by the rect,
   and injects ``COLUMN_LABEL_OF`` / ``ROW_LABEL_OF`` edges into the DocGraph
   at PDF-load time (:func:`layout_extract.doc_graph.build_doc_graph`).
2. **Borderless table substrate** (this module) — for tables without ruled
   borders, no drawing rect exists, so ``table_topology`` cannot fire. The
   grid is recovered from pure spatial alignment of block bboxes: blocks whose
   y-midpoints fall in the same horizontal band form a row; blocks whose
   x0-coordinates fall in the same vertical band form a column.

Most modern ESG sustainability reports use borderless tables (typographic
spacing instead of ruled lines), so this module is essential — without it the
``COLUMN_LABEL_OF`` / ``ROW_LABEL_OF`` edges never exist and the axis tuple
cannot be assembled from graph traversal alone.

This module is **read-only** with respect to the DocGraph: it never adds
edges, never mutates blocks. It returns either a ``dict[band_idx, ...]`` for
single-axis sweeps or a ``dict[row_idx, dict[col_idx, BlockEntry]]`` 2D grid.

Tolerances are intentionally **typographic constants** (in PDF points) rather
than learned parameters:

* ``y_tol = 6.0 pt``  — half the line height of 12pt body text; two blocks
  whose y-midpoints differ by less than this are visually on the same line.
* ``x_tol = 10.0 pt`` — generous left-edge tolerance to cluster column
  alignments even when typesetting hangs decimals or right-justifies numbers.

These are deliberately not exposed as ``FieldPolicy`` parameters: they
describe the page-layout substrate, not field behavior, and learning them
per-field would couple the substrate to per-field state — a layering
violation matching the AGENTS.md "topology-agnostic traversal" rule.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from layout_extract.doc_graph import DocGraph
    from layout_extract.nodes import BlockNode


# Typographic defaults — single 12pt body line is ~14pt tall, so 6pt is half
# a line. Two y-midpoints within 6pt are on the same visual row.
_DEFAULT_Y_TOL_PT: float = 6.0
# Left-edge tolerance for column alignment. Generous because right-justified
# numeric cells can have wide x0 variance even within a tight column.
_DEFAULT_X_TOL_PT: float = 10.0
# Minimum columns to call a region a borderless table.
_MIN_BORDERLESS_COLS: int = 2
# Minimum non-empty rows per column to call a column a table column.
_MIN_BORDERLESS_ROWS: int = 3


@dataclass(frozen=True)
class RasterTolerances:
    """Tolerance pair for raster scans. Defaults match typographic body text."""

    y_tol_pt: float = _DEFAULT_Y_TOL_PT
    x_tol_pt: float = _DEFAULT_X_TOL_PT


@dataclass(frozen=True)
class GridCell:
    """One occupied cell in a raster-scan grid."""

    block_id: str
    text: str
    bbox: tuple[float, float, float, float]


def _iter_page_blocks(doc_graph: "DocGraph", page: int) -> list["BlockNode"]:
    """Return all BlockNode atoms on a given 0-indexed page."""
    from layout_extract.nodes import BlockNode  # local import to avoid cycle

    out: list[BlockNode] = []
    for _id, data in doc_graph.graph.nodes(data=True):
        atom = data.get("atom")
        if isinstance(atom, BlockNode) and atom.page == page:
            if atom.text and atom.text.strip():
                out.append(atom)
    return out


def _y_band(bbox: tuple[float, float, float, float], y_tol: float) -> int:
    """Quantize a block's y-midpoint into an integer band index."""
    y_mid = (bbox[1] + bbox[3]) / 2.0
    return int(round(y_mid / max(y_tol, 0.5)))


def _x_band(bbox: tuple[float, float, float, float], x_tol: float) -> int:
    """Quantize a block's left edge into an integer column band index."""
    return int(round(bbox[0] / max(x_tol, 0.5)))


def blocks_on_same_row(
    doc_graph: "DocGraph",
    page: int,
    *,
    y_tol: float = _DEFAULT_Y_TOL_PT,
) -> dict[int, list[tuple[str, float]]]:
    """Group page blocks into rows by y-midpoint, sorted left→right within each.

    Returns ``{y_band: [(block_id, x0), ...]}`` with each row's blocks sorted
    by x0 ascending.
    """
    rows: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for blk in _iter_page_blocks(doc_graph, page):
        band = _y_band(blk.bbox, y_tol)
        rows[band].append((blk.id, float(blk.bbox[0])))
    return {band: sorted(items, key=lambda t: t[1]) for band, items in rows.items()}


def blocks_in_same_column(
    doc_graph: "DocGraph",
    page: int,
    *,
    x_tol: float = _DEFAULT_X_TOL_PT,
) -> dict[int, list[tuple[str, float]]]:
    """Group page blocks into columns by left edge, sorted top→bottom within each.

    Returns ``{x_band: [(block_id, y0), ...]}`` with each column's blocks sorted
    by y0 ascending (top to bottom in PyMuPDF coordinates).
    """
    cols: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for blk in _iter_page_blocks(doc_graph, page):
        band = _x_band(blk.bbox, x_tol)
        cols[band].append((blk.id, float(blk.bbox[1])))
    return {band: sorted(items, key=lambda t: t[1]) for band, items in cols.items()}


def raster_scan_page(
    doc_graph: "DocGraph",
    page: int,
    *,
    tolerances: RasterTolerances | None = None,
) -> dict[int, dict[int, GridCell]]:
    """Build a 2D grid of every text block on the page, addressed by (row, col).

    Returns ``grid[row_idx][col_idx] = GridCell``. Empty cells are absent
    (no padding). Row indices are sorted ascending top→bottom; column indices
    are sorted ascending left→right.

    Two blocks share a row when their y-midpoints fall in the same y-band, and
    share a column when their left edges fall in the same x-band. Row and
    column indices are **dense** — after the bands are computed, they are
    renumbered starting from 0 in reading order so downstream code can iterate
    them as ``range(n_rows)`` / ``range(n_cols)`` without holes.
    """
    tol = tolerances or RasterTolerances()
    grid_raw: dict[int, dict[int, GridCell]] = defaultdict(dict)
    for blk in _iter_page_blocks(doc_graph, page):
        rband = _y_band(blk.bbox, tol.y_tol_pt)
        cband = _x_band(blk.bbox, tol.x_tol_pt)
        cell = GridCell(block_id=blk.id, text=blk.text.strip(), bbox=blk.bbox)
        # Last-writer-wins on collision (rare: two blocks at identical
        # (y-mid, x0) bands). Order is doc_graph node iteration order.
        grid_raw[rband][cband] = cell

    if not grid_raw:
        return {}

    sorted_rbands = sorted(grid_raw.keys())
    sorted_cbands = sorted({c for row in grid_raw.values() for c in row.keys()})
    rband_to_idx = {b: i for i, b in enumerate(sorted_rbands)}
    cband_to_idx = {b: i for i, b in enumerate(sorted_cbands)}

    dense: dict[int, dict[int, GridCell]] = {}
    for rband, cols in grid_raw.items():
        ri = rband_to_idx[rband]
        dense[ri] = {cband_to_idx[cb]: cell for cb, cell in cols.items()}
    return dense


def detect_borderless_tables(
    doc_graph: "DocGraph",
    page: int,
    *,
    min_cols: int = _MIN_BORDERLESS_COLS,
    min_rows: int = _MIN_BORDERLESS_ROWS,
    tolerances: RasterTolerances | None = None,
) -> dict[int, dict[int, GridCell]] | None:
    """Return the subgrid restricted to columns with high row occupancy.

    A borderless table is identified by columns that appear in at least
    ``min_rows`` distinct rows on the page. The subgrid retains the original
    dense row/col indices so callers can still address by ``(row_idx, col_idx)``
    against the full :func:`raster_scan_page` result.

    Returns ``None`` when no qualifying table region is found.
    """
    grid = raster_scan_page(doc_graph, page, tolerances=tolerances)
    if not grid:
        return None

    col_occupancy: dict[int, int] = defaultdict(int)
    for cols in grid.values():
        for c in cols:
            col_occupancy[c] += 1

    table_cols = {c for c, count in col_occupancy.items() if count >= min_rows}
    if len(table_cols) < min_cols:
        return None

    sub: dict[int, dict[int, GridCell]] = {}
    for r, cols in grid.items():
        kept = {c: cell for c, cell in cols.items() if c in table_cols}
        if kept:
            sub[r] = kept
    return sub if sub else None


def find_cell_at(
    grid: dict[int, dict[int, GridCell]],
    block_id: str,
) -> tuple[int, int] | None:
    """Return ``(row_idx, col_idx)`` of a block in a raster grid, or None."""
    for r, cols in grid.items():
        for c, cell in cols.items():
            if cell.block_id == block_id:
                return (r, c)
    return None


def column_upward_from(
    grid: dict[int, dict[int, GridCell]],
    row_idx: int,
    col_idx: int,
) -> list[GridCell]:
    """Cells in the same column at rows strictly above row_idx, in bottom-up order.

    Useful for column-header resolution: walk upward from a value cell until
    you hit a non-numeric/non-empty header block.
    """
    out: list[GridCell] = []
    for r in sorted((rr for rr in grid if rr < row_idx), reverse=True):
        cell = grid[r].get(col_idx)
        if cell is not None:
            out.append(cell)
    return out


def row_leftward_from(
    grid: dict[int, dict[int, GridCell]],
    row_idx: int,
    col_idx: int,
) -> list[GridCell]:
    """Cells in the same row at columns strictly left of col_idx, right-to-left.

    Useful for row-label resolution: walk leftward from a value cell until you
    hit the leftmost non-numeric cell (the row label).
    """
    row = grid.get(row_idx, {})
    out: list[GridCell] = []
    for c in sorted((cc for cc in row if cc < col_idx), reverse=True):
        out.append(row[c])
    return out


def column_downward_from(
    grid: dict[int, dict[int, GridCell]],
    row_idx: int,
    col_idx: int,
    *,
    max_rows: int | None = None,
) -> list[GridCell]:
    """Cells in the same column at rows strictly below row_idx, top-down.

    Useful for the numeric anchor pass: from a unit-header cell at (r, c),
    scan downward to enumerate value candidates in the same column.
    """
    out: list[GridCell] = []
    rows_below = sorted(rr for rr in grid if rr > row_idx)
    if max_rows is not None:
        rows_below = rows_below[:max_rows]
    for r in rows_below:
        cell = grid[r].get(col_idx)
        if cell is not None:
            out.append(cell)
    return out
