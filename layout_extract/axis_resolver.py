"""Axis tuple resolver — assemble (value, column_label, row_label, unit) for a cell.

The schema declares ``argument_axes_required = ["value", "column_label",
"row_label", "unit"]`` for every Scope emissions field. The LLM cannot
disambiguate a numeric value cell unless all four axes are co-present in the
evidence window:

    140,074  → could be Scope 1, Scope 2 combined, prior year, or peer
    140,074 tCO₂e in column "Scope 1 (tCO₂e)", row "2024"  → unambiguous

This module assembles the tuple deterministically from the DocGraph **before**
the LLM is invoked, and the result is prepended to the propose prompt as a
structured AXIS RESOLUTION block. The LLM's role becomes confirmation
("is this assembled tuple consistent with the evidence?") rather than
discovery — the zero-hallucination path.

Two resolution paths, in priority order:

1. **Graph-edge path** (bordered tables): when ``build_doc_graph`` ran
   ``augment_with_relational_edges`` from :mod:`table_topology`, value cells
   have direct ``COLUMN_LABEL_OF`` / ``ROW_LABEL_OF`` outgoing edges to their
   header blocks. One graph hop per axis. Works for every PDF that uses ruled
   table borders.

2. **Raster-sweep path** (borderless tables): for tables without drawing
   rects (most modern ESG reports), no relational edges exist. We fall back
   to a column-up / row-left sweep on the per-page raster grid built by
   :mod:`layout_extract.raster_scan`. Column header = topmost non-numeric
   block in the candidate's column. Row label = leftmost non-numeric block in
   the candidate's row.

Unit resolution always uses the field's ``unit_aliases`` set: the nearest
block on the same page containing any alias token. For most ESG tables the
unit appears once as a footnote ("All values in tCO₂e unless noted") or
embedded in the column header ("Scope 1 (tCO₂e)") — both paths handle that.

The resolver is **read-only**: it never mutates the DocGraph and never calls
the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from field_schema.contract import SchemaField
    from layout_extract.doc_graph import DocGraph
    from layout_extract.nodes import BlockNode

# Edge type names emitted by augment_with_relational_edges (kept as string
# constants — importing table_topology pulls in the audit-only module which
# AGENTS.md says training code should not import).
_EDGE_COLUMN_LABEL_OF: str = "COLUMN_LABEL_OF"
_EDGE_ROW_LABEL_OF: str = "ROW_LABEL_OF"

# A block whose text looks predominantly numeric is not a useful header —
# skip past it during sweep. Predominantly numeric = >50% of non-space chars
# are digits or numeric separators.
_NUMERIC_CHAR_RE = re.compile(r"[\d.,$%\-+]")

# Reuse the numeric-value pattern used elsewhere.
_LARGE_NUMERIC_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d{4,}(?:\.\d+)?\b")

# Chemistry spell-out tokens used to slice the inline unit phrase out of a
# blob-row block (e.g., "Tonnes of carbon dioxide equivalent") so the
# remaining left-side text is the row label. Kept in sync with the
# corresponding set in :mod:`layout_extract.localizer` — generic across
# any ESG schema, not specific to any document.
_UNIT_PHRASE_RE = re.compile(
    r"""(
        tonnes?\s+of\s+carbon\s+dioxide\s+(?:equivalents?|equiv\.?)
      | metric\s+tons?\s+of\s+(?:CO2|CO\u2082)\s+equivalents?
      | tonnes?\s+CO2\s*(?:equivalents?|e)?
      | tonnes?\s+of\s+CO2(?:e|\s+equivalents?)?
      | tCO2e | tCO\u2082e | MT\s*CO2e | mtCO2e
      | gigawatt[-\s]*hours? | kilowatt[-\s]*hours?
      | tonnes? | tons?
    )""",
    re.IGNORECASE | re.VERBOSE,
)


# Bullet / list prefixes common in ESG report row labels — strip before
# storing so verbatim checks don't fail on formatting artefacts.
_BULLET_PREFIX_RE = re.compile(
    r"^[\u2022\u2023\u25e6\u2043\u2219\u00b7\u25aa\u25ab\u25cf\u2013\u2014•\-\*\u25ba\u25b8]\s*"
)

# Maximum length (chars) for a row_label or column_label before it's
# considered a compound data block rather than a header.  Labels longer than
# this are truncated to the first sentence / phrase.
_MAX_LABEL_CHARS = 120


def _normalize_label(text: str) -> str:
    """Clean a raw block text before using it as an axis label.

    Removes:
    - Leading bullet / list prefixes (•, –, ▪, etc.)
    - Excessive whitespace and newlines
    - Embedded numeric sequences that indicate this is a data row, not a header
      (e.g. "Canada 218 222 240 275 324 352 U.S. ...")

    Truncates labels that are too long to be genuine headers.
    """
    if not text:
        return text
    # Strip bullet prefix
    t = _BULLET_PREFIX_RE.sub("", text.strip())
    # Normalise whitespace
    t = re.sub(r"\s+", " ", t).strip()
    # If the block contains a multi-column data pattern (≥ 3 space-separated
    # numbers in a row), it's a data cell row, not a label — take only the
    # leading alphabetic phrase before the numbers start.
    _multi_num = re.search(r"(?:\b\d[\d,./]*\b\s+){2}\b\d[\d,./]*\b", t)
    if _multi_num and _multi_num.start() < len(t) // 2:
        t = t[: _multi_num.start()].strip().rstrip(":(")
    # Truncate compound labels (e.g. "Land management net CO2 removals (38,184,875)")
    # by stripping embedded parenthetical numbers.
    t = re.sub(r"\s*\(\s*[\d,]+\s*\)\s*$", "", t).strip()
    # Hard truncate
    if len(t) > _MAX_LABEL_CHARS:
        # Break at the first phrase boundary (comma, semicolon, or newline)
        cut = re.search(r"[,;\n]", t[:_MAX_LABEL_CHARS])
        t = t[: cut.start()].strip() if cut else t[:_MAX_LABEL_CHARS].strip()
    return t


@dataclass(frozen=True)
class AxisTuple:
    """Resolved argument axes for a candidate value cell."""

    value: str               # the value cell text (e.g. "140,074")
    column_label: str        # column header text (e.g. "Scope 1 (tCO2e)")
    row_label: str           # row header text   (e.g. "2024")
    unit: str                # nearest unit alias hit (e.g. "tCO2e")
    source: str              # "graph_edges" | "raster_sweep" | "partial" | "value_only"
    value_block_id: str      # provenance for downstream slot.evidence_block_ids
    column_block_id: str = ""
    row_block_id: str = ""
    unit_block_id: str = ""

    @property
    def is_complete(self) -> bool:
        """True only when all four axes resolved to non-empty strings."""
        return bool(self.value and self.column_label and self.row_label and self.unit)


def _predominantly_numeric(text: str) -> bool:
    """True if more than half of the non-space chars are numeric/punct."""
    s = (text or "").strip()
    if not s:
        return False
    nonspace = [c for c in s if not c.isspace()]
    if not nonspace:
        return False
    n_numeric = sum(1 for c in nonspace if _NUMERIC_CHAR_RE.match(c))
    return n_numeric / len(nonspace) > 0.5


def _block(doc_graph: "DocGraph", block_id: str) -> "BlockNode | None":
    return doc_graph.block(block_id)


def _resolve_via_graph_edges(
    doc_graph: "DocGraph",
    value_block_id: str,
) -> tuple[str, str, str, str]:
    """Look for COLUMN_LABEL_OF / ROW_LABEL_OF edges on the value cell.

    Returns ``(column_label, column_block_id, row_label, row_block_id)``.
    Missing axes are returned as empty strings.
    """
    col_label = col_bid = row_label = row_bid = ""
    g = doc_graph.graph
    if value_block_id not in g:
        return ("", "", "", "")
    for _, target, data in g.out_edges(value_block_id, data=True):
        edge_type = str(data.get("type", ""))
        if edge_type == _EDGE_COLUMN_LABEL_OF and not col_label:
            tgt_blk = _block(doc_graph, target)
            if tgt_blk and tgt_blk.text.strip():
                col_label = tgt_blk.text.strip()
                col_bid = tgt_blk.id
        elif edge_type == _EDGE_ROW_LABEL_OF and not row_label:
            tgt_blk = _block(doc_graph, target)
            if tgt_blk and tgt_blk.text.strip():
                row_label = tgt_blk.text.strip()
                row_bid = tgt_blk.id
        if col_label and row_label:
            break
    return (col_label, col_bid, row_label, row_bid)


def _resolve_via_raster_sweep(
    doc_graph: "DocGraph",
    value_block_id: str,
) -> tuple[str, str, str, str]:
    """Column-up / row-left sweep on the per-page raster grid.

    Returns ``(column_label, column_block_id, row_label, row_block_id)``.
    Missing axes are returned as empty strings.
    """
    from layout_extract.raster_scan import (
        raster_scan_page,
        find_cell_at,
        column_upward_from,
        row_leftward_from,
    )

    blk = _block(doc_graph, value_block_id)
    if blk is None:
        return ("", "", "", "")

    grid = raster_scan_page(doc_graph, blk.page)
    pos = find_cell_at(grid, value_block_id)
    if pos is None:
        return ("", "", "", "")
    row_idx, col_idx = pos

    col_label = col_bid = row_label = row_bid = ""

    for cell in column_upward_from(grid, row_idx, col_idx):
        if cell.text and not _predominantly_numeric(cell.text):
            col_label = cell.text
            col_bid = cell.block_id
            break

    for cell in row_leftward_from(grid, row_idx, col_idx):
        if cell.text and not _predominantly_numeric(cell.text):
            row_label = cell.text
            row_bid = cell.block_id
            break

    return (col_label, col_bid, row_label, row_bid)


def _resolve_unit(
    doc_graph: "DocGraph",
    field: "SchemaField",
    value_block_id: str,
    column_label: str,
) -> tuple[str, str]:
    """Find the unit string for this value, preferring inline → page-local → schema.

    Returns ``(unit_text, unit_block_id)``. Search order:
      1. Inline inside the column label string itself (e.g. "Scope 1 (tCO2e)")
      2. The nearest block on the same page that contains any unit alias
      3. Fall back to the schema-declared unit string (block id empty)

    Scale preservation: when the matched column label or block text contains a
    scale qualifier (million, thousand, kt …) the returned unit_text is the
    FULL source string, not just the alias token.  This allows the LLM propose
    step and the _scale_resolver specialist to see "(million tonnes CO2e)"
    rather than just "CO2e", and apply the correct multiplier.
    """
    _SCALE_QUALIFIERS = re.compile(
        r"\b(million|millions|thousand|thousands|billion|billions|mn|bn|[kmb]t?)\b",
        re.IGNORECASE,
    )

    def _with_scale(source_text: str, alias: str) -> str:
        """Return source_text when it contains a scale qualifier; else alias."""
        if _SCALE_QUALIFIERS.search(source_text):
            return source_text.strip()
        return alias

    aliases: list[str] = []
    declared = getattr(field, "unit", "") or ""
    if declared:
        aliases.append(declared)
    extra = getattr(field, "unit_aliases", None) or []
    aliases.extend(a for a in extra if a and a not in aliases)
    if not aliases:
        return ("", "")

    # 1. Inline match in the column header — preserve scale context
    if column_label:
        for alias in aliases:
            if alias and alias.lower() in column_label.lower():
                return (_with_scale(column_label, alias), "")

    # 2. Nearest page-local block containing any alias — preserve scale context
    blk = _block(doc_graph, value_block_id)
    if blk is not None:
        same_page_blocks: list[tuple[float, str, str, str]] = []
        for other in doc_graph.iter_blocks():
            if other.page != blk.page or other.id == blk.id:
                continue
            text = other.text or ""
            lower = text.lower()
            for alias in aliases:
                if alias and alias.lower() in lower:
                    ax = (blk.bbox[0] + blk.bbox[2]) / 2.0
                    ay = (blk.bbox[1] + blk.bbox[3]) / 2.0
                    bx = (other.bbox[0] + other.bbox[2]) / 2.0
                    by = (other.bbox[1] + other.bbox[3]) / 2.0
                    dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                    same_page_blocks.append((dist, alias, other.id, text))
                    break
        if same_page_blocks:
            same_page_blocks.sort(key=lambda t: t[0])
            _, alias, bid, src_text = same_page_blocks[0]
            return (_with_scale(src_text, alias), bid)

    # 3. Schema declaration
    return (declared, "")


def _parse_blob_row(
    block_text: str,
) -> tuple[str, str, str, str] | None:
    """Parse a single-block row of the form 'LABEL UNIT_PHRASE  v1  v2  v3'.

    Returns ``(row_label, unit_text, first_value, rest_values_csv)`` or
    ``None`` if the text does not look like a blob row.

    A blob row is detected when the block contains both (a) at least two
    large numerics and (b) a unit phrase that splits the text into a
    prose-prefix and a values-suffix. The prose-prefix is the row label;
    the matched span is the unit text; the values are the numerics in
    the suffix.
    """
    if not block_text:
        return None
    numerics = list(_LARGE_NUMERIC_RE.finditer(block_text))
    if len(numerics) < 2:
        return None
    unit_match = _UNIT_PHRASE_RE.search(block_text)
    if not unit_match:
        return None
    unit_start, unit_end = unit_match.span()
    # The unit phrase must appear *before* the first numeric — otherwise it
    # is likely a footnote unit hint at the end, not a row-level marker.
    if unit_end > numerics[0].start():
        return None
    row_label = block_text[:unit_start].strip(" \t\u00a0:|·-")
    unit_text = unit_match.group(0).strip()
    suffix = block_text[unit_end:].strip()
    suffix_nums = _LARGE_NUMERIC_RE.findall(suffix)
    if not suffix_nums:
        return None
    return (row_label, unit_text, suffix_nums[0], ", ".join(suffix_nums))


def resolve_axis_tuple(
    candidate_block_id: str,
    doc_graph: "DocGraph",
    field: "SchemaField",
) -> AxisTuple | None:
    """Assemble the four-axis tuple for a candidate value block.

    Returns ``None`` when the candidate block does not exist in the DocGraph
    or has no text. Otherwise returns an :class:`AxisTuple` whose ``source``
    field reports which path actually filled each slot. Callers should treat a
    tuple with ``is_complete=False`` as best-effort — the LLM still receives
    it as guidance even when one or two axes are blank.

    Three resolution paths, attempted in order:

    0. **Blob-row path** (single-block table rows): when the candidate block
       itself contains the row label, unit phrase, and >=2 large numerics
       all fused into one PyMuPDF block, parse them out via regex. The
       column label is then resolved from the nearest non-numeric block
       above the row on the same page (typically the header row of the
       table, e.g. "Climate Change Management Units 2024 2023 2022").
    1. **Graph-edge path** (bordered tables with relational edges).
    2. **Raster-sweep path** (gridded borderless tables).
    """
    val_blk = _block(doc_graph, candidate_block_id)
    if val_blk is None:
        return None
    value_text = (val_blk.text or "").strip()
    if not value_text:
        return None

    # Forward numeric scan — if the candidate block is non-numeric (e.g. a
    # header row like "Category 2022 2023 2024" that matched because it has
    # 4-digit year tokens), walk down the raster column to find the first cell
    # whose text is predominantly a value.  This recovers the actual data cell
    # that sits below a mislabelled anchor without touching the axis-resolution
    # logic that follows — the rest of the pipeline sees the correct cell.
    _CHART_NUMERIC_RE_LOCAL = re.compile(r"\b\d+\.\d{2,}\b")
    _YEAR_SEQ_RE_LOCAL = re.compile(r"\b(19|20)\d{2}\b")

    def _is_compound_year_header(txt: str) -> bool:
        """True if the block is a multi-year compound column-header row."""
        years = _YEAR_SEQ_RE_LOCAL.findall(txt)
        return len(years) >= 2

    def _is_numeric_value_cell(txt: str) -> bool:
        return (
            _predominantly_numeric(txt)
            or bool(_LARGE_NUMERIC_RE.search(txt))
            or bool(_CHART_NUMERIC_RE_LOCAL.search(txt))
        ) and not _is_compound_year_header(txt)

    if not _is_numeric_value_cell(value_text):
        try:
            from layout_extract.raster_scan import raster_scan_page, find_cell_at, column_downward_from
            _grid = raster_scan_page(doc_graph, val_blk.page)
            _pos = find_cell_at(_grid, val_blk.id)
            if _pos is not None:
                _row_idx, _col_idx = _pos
                for _cell in column_downward_from(_grid, _row_idx, _col_idx, max_rows=15):
                    _ct = (_cell.text or "").strip()
                    if _ct and _is_numeric_value_cell(_ct):
                        _new_blk = _block(doc_graph, _cell.block_id)
                        if _new_blk is not None:
                            val_blk = _new_blk
                            value_text = _ct
                        break
        except Exception:
            pass

    # Path 0 — blob row
    blob = _parse_blob_row(value_text)
    if blob is not None:
        row_label_blob, unit_blob, first_value, all_values = blob

        # Column label comes from the nearest non-numeric block above the
        # row on the same page (header row of the table). Reuse the
        # column_upward_from sweep with raster scan.
        column_label = ""
        column_block_id = ""
        try:
            from layout_extract.raster_scan import (
                raster_scan_page,
                find_cell_at,
                column_upward_from,
            )
            grid = raster_scan_page(doc_graph, val_blk.page)
            pos = find_cell_at(grid, val_blk.id)
            if pos is not None:
                row_idx, col_idx = pos
                for cell in column_upward_from(grid, row_idx, col_idx):
                    if cell.text and not _predominantly_numeric(cell.text):
                        column_label = cell.text.strip()
                        column_block_id = cell.block_id
                        break
        except Exception:
            pass

        return AxisTuple(
            value=f"{first_value}  (row values: {all_values})",
            column_label=_normalize_label(column_label),
            row_label=_normalize_label(row_label_blob),
            unit=unit_blob,
            source="blob_row",
            value_block_id=val_blk.id,
            column_block_id=column_block_id,
            row_block_id=val_blk.id,
            unit_block_id=val_blk.id,
        )

    col_label, col_bid, row_label, row_bid = _resolve_via_graph_edges(
        doc_graph, candidate_block_id
    )
    used_graph = bool(col_label or row_label)

    if not col_label or not row_label:
        c2, cb2, r2, rb2 = _resolve_via_raster_sweep(doc_graph, candidate_block_id)
        if not col_label and c2:
            col_label, col_bid = c2, cb2
        if not row_label and r2:
            row_label, row_bid = r2, rb2

    unit, unit_bid = _resolve_unit(doc_graph, field, candidate_block_id, col_label)

    if col_label and row_label and unit and used_graph and not (col_bid == "" or row_bid == ""):
        source = "graph_edges"
    elif col_label and row_label and unit:
        source = "raster_sweep"
    elif col_label or row_label or unit:
        source = "partial"
    else:
        source = "value_only"

    return AxisTuple(
        value=value_text,
        column_label=_normalize_label(col_label),
        row_label=_normalize_label(row_label),
        unit=unit,
        source=source,
        value_block_id=val_blk.id,
        column_block_id=col_bid,
        row_block_id=row_bid,
        unit_block_id=unit_bid,
    )


def format_axis_block(
    axis: AxisTuple,
    field: "SchemaField",
) -> str:
    """Render the axis tuple as the structured block prepended to evidence.

    This is the canonical text the propose_node sees. Kept here (not in
    field_chat_graph) so the format is a property of the resolver and any
    consumer that wants to display the resolved tuple uses the same wording.
    """
    rule_hint = ""
    rule = getattr(field, "disambiguation_rule", None)
    if rule is not None:
        rule_id = getattr(rule, "id", None) or str(rule)
        if rule_id:
            rule_hint = f"  disambiguation_rule: {rule_id}\n"

    lines = [
        "AXIS RESOLUTION (deterministic — confirm against evidence; do not invent):",
        f"  value_candidate: {axis.value or '(unresolved)'}",
        f"  column_label:    {axis.column_label or '(unresolved)'}",
        f"  row_label:       {axis.row_label or '(unresolved)'}",
        f"  unit:            {axis.unit or '(unresolved)'}",
        f"  resolved_via:    {axis.source}",
    ]
    if rule_hint:
        lines.append(rule_hint.rstrip("\n"))
    lines.append("")  # trailing blank line before the evidence section
    return "\n".join(lines)
