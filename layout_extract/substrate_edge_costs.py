"""Spellings of substrate edge ``type`` labels used only for traversal cost.

Kept separate from ``field_overlay`` so the overlay module does not embed
literal edge-type constants (T2 topology-agnostic naming rule).

Edge type semantics
-------------------
DRAWING_RECT_EDGE_TYPES  — block is contained inside a drawing rect (table).
                           These are container edges: block → rect or block ↔ block
                           sharing the same rect.  Boosting these causes the traversal
                           to stay inside tables when one is found.

SAME_ROW_TYPE            — two blocks share the same horizontal band (y-midpoint
                           within LINE_ALIGN_TOLERANCE_PT).  In a data table this
                           means "same row" — e.g., row label + data cell.
                           Boosting this causes the traversal to prefer horizontal
                           movement, which is correct for fields whose value sits
                           to the RIGHT of its label (most numeric data fields).

ADJACENT_BELOW_TYPE      — one block is directly below another (x-overlap + small
                           vertical gap).  In a data table this means "same column,
                           next row" — e.g., a year header above a year value.
                           Boosting this causes downward traversal, correct for
                           fields arranged in column-header / value pairs.

READING_ORDER_TYPE       — cross-page continuity (last block of page N → first of
                           page N+1).  Mildly preferred so the traversal can follow
                           evidence that crosses a page boundary.

Learning which weights to boost
---------------------------------
For each field, the golden label training loop observes the edge types on the
shortest path from the anchor block to the golden block and updates:

  same_row_weight        → high when SAME_ROW edges dominate the path
  adjacent_below_weight  → high when ADJACENT_BELOW edges dominate the path

This lets the physics engine learn that ``scope_1_tco2e`` requires rightward
table traversal (SAME_ROW) while ``board_size`` requires downward traversal
(ADJACENT_BELOW) — purely from observing the labeled corpus, with no hard-coded
table extraction layer.
"""

from __future__ import annotations

DRAWING_RECT_EDGE_TYPES: frozenset[str] = frozenset(
    ("SAME_RECT", "BOUNDED_BY", "ENCLOSED_BY", "INSIDE_DRAWING_RECT")
)
READING_ORDER_TYPE: str = "READING_ORDER"
SAME_ROW_TYPE: str = "SAME_ROW"
ADJACENT_BELOW_TYPE: str = "ADJACENT_BELOW"

# All structural edge types the traversal understands
ALL_STRUCTURAL_EDGE_TYPES: frozenset[str] = (
    DRAWING_RECT_EDGE_TYPES
    | frozenset({READING_ORDER_TYPE, SAME_ROW_TYPE, ADJACENT_BELOW_TYPE})
)
