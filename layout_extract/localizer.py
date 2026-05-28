"""Evidence localizer — CoR/ECRG-style pre-filter.

Implements the two-stage architecture described in:
  Chain-of-Reading (CoR, ICLR 2026): localize first, reason second.
  ECRG (PeerJ 2024): filter to evidence sentences before graph construction.

Diagnosis that drives this module
-----------------------------------
Anchors can be far from table evidence in PDF page order; traversal follows
graph hops, not page proximity (CROSS_PAGE_MISS is no longer a policy penalty).
The scout scores anchors over the full document, which means a TOC entry on p2
("Scope 1 Emissions") beats the actual
table header on p14 by structural position prior.  The scout never knew that
p14 was the page it should be searching.

Fix: run a lightweight, LLM-free localization scan over all pages BEFORE anchor
selection.  For each schema field, identify the set of pages that contain the
semantic ingredients the field requires (unit token, numeric-compatible value,
label tokens).  The scout then restricts its candidate set to those pages only.
A TOC entry on p2 is not a candidate page for ``scope_1_tco2e`` because p2 does
not contain ``tCO₂e`` adjacent to a large float.

ECRG hierarchy (priority order)
---------------------------------
Rule 1  — unit_adjacency:   page contains the schema unit token within N blocks
          of a numeric-compatible value (``physical_type=float64/int64``).
Rule 2  — label_density:    page contains ≥ K distinct schema label tokens.
Rule 3  — type_cluster:     page contains ≥ M blocks matching the physical type
          constraint (dense numeric pages for float fields, boolean-token pages
          for flag fields).
Rule 4  — bridge:           page does not satisfy rules 1-3 but contains a
          section-header token that strongly overlaps the schema field's
          evidence_hint (used as a bridge page when cross-page evidence spans
          two pages).
Rule 5  — default:          no rule matched — return None (no candidate page
          constraint; scout falls back to full document scoring).

The localizer returns a ``LocalizationResult`` per field:
  - ``candidate_pages``: frozenset of page numbers (0-based) that passed any
    rule.  The scout restricts its block iteration to these pages.
  - ``best_page``: single highest-confidence page (rule 1 winner if available).
  - ``rules_fired``: which ECRG rules matched and on which pages.
  - ``confidence``: float in [0, 1] — high when rule 1 fires on ≥1 page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from field_schema.contract import SchemaField
    from layout_extract.doc_graph import DocGraph
    from layout_extract.nodes import BlockNode


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum number of label-token hits on a page to qualify under rule 2.
_LABEL_DENSITY_MIN: int = 2

# Minimum number of type-matching blocks on a page to qualify under rule 3.
_TYPE_CLUSTER_MIN: int = 3

# Max distance (in block reading-order index within a page) for unit-adjacency.
# Set to 20 to handle chart labels where the unit string (e.g. "MT CO2e") appears
# in a chart title block while value blocks are further down in reading order.
_UNIT_ADJACENCY_MAX_BLOCKS: int = 20

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\.]+")
_NUMERIC_RE = re.compile(r"\b[\d]{1,3}(?:,\d{3})*(?:\.\d+)?\b|\b\d{4,}\b")

# Physical types whose evidence looks like large numeric values
_NUMERIC_PHYSICAL_TYPES = frozenset({"float64", "int64", "decimal", "number", "float", "int"})
_BOOL_PHYSICAL_TYPES = frozenset({"bool", "category"})


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PageEvidence:
    """Evidence collected for one page during the localization scan."""
    page: int
    unit_adjacency_score: float   # 0.0 if rule 1 didn't fire, higher = closer
    label_density: int            # number of distinct label-token hits
    type_cluster_count: int       # number of type-matching blocks
    has_bridge_header: bool       # section header overlaps evidence_hint
    rules_fired: frozenset[str]   # which ECRG rules this page satisfies


@dataclass
class LocalizationResult:
    """Output of the localizer for one (doc, field) pair."""
    field_name: str
    candidate_pages: frozenset[int]   # pages passing ≥ 1 rule
    best_page: int | None             # single highest-confidence page
    rules_fired: dict[int, list[str]] # page → rules that fired
    confidence: float                 # [0,1] — 1.0 when rule 1 fires on ≥1 page
    fallback: bool                    # True when no rules fired; use full doc


def _localization_null(field_name: str) -> LocalizationResult:
    """Fallback when no pages satisfy any rule — scout uses full document."""
    return LocalizationResult(
        field_name=field_name,
        candidate_pages=frozenset(),
        best_page=None,
        rules_fired={},
        confidence=0.0,
        fallback=True,
    )


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def _tok(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 2}


def _unit_tokens(unit_strings: "list[str] | str") -> set[str]:
    """Tokenise one or more unit strings into a flat set of lowercase tokens.

    Driven entirely by whatever the schema provides in ``field.unit`` and
    ``field.unit_aliases`` — no hardcoded domain vocabulary. If a field's
    schema includes spell-out variants ("tonnes of CO2 equivalent") alongside
    abbreviations ("tCO2e"), their tokens are all included. The schema is the
    sole source of ontology; this function is a generic tokeniser.

    Normalisation applied:
      - Unicode subscript/superscript digits → ASCII digits
      - Punctuation separators (·, -, /) stripped
    """
    if isinstance(unit_strings, str):
        unit_strings = [unit_strings]

    _sub_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    _sup_map = str.maketrans("²³⁴⁵⁶⁷⁸⁹⁰¹", "2345678901")

    out: set[str] = set()
    for unit in unit_strings:
        normed = unit.translate(_sub_map).translate(_sup_map)
        normed = re.sub(r"[·\-/]", "", normed)
        for tok in _TOKEN_RE.findall(normed):
            t = tok.lower()
            if len(t) >= 2:
                out.add(t)
    return out


def _has_numeric_value(text: str) -> bool:
    """True if text contains at least one large numeric value (≥3 digits)."""
    for m in _NUMERIC_RE.finditer(text):
        # Strip commas to get raw digit count
        digits = re.sub(r"[,\.]", "", m.group())
        if len(digits) >= 3:
            return True
    return False


def _satisfies_type(block: "BlockNode", physical_type: str) -> bool:
    """Check whether a block's text is consistent with the physical_type."""
    text = block.text.strip()
    if not text:
        return False
    pt = physical_type.lower()
    if pt in _NUMERIC_PHYSICAL_TYPES:
        return _has_numeric_value(text)
    if pt in _BOOL_PHYSICAL_TYPES:
        lower = text.lower()
        bool_tokens = {"yes", "no", "y", "n", "true", "false", "limited",
                       "reasonable", "none", "both", "verified", "assured"}
        return any(bt in lower for bt in bool_tokens)
    # text/json: any non-empty block
    return len(text) > 5


# ---------------------------------------------------------------------------
# Page-level scan
# ---------------------------------------------------------------------------

def _scan_page(
    page_num: int,
    page_blocks: list["BlockNode"],
    *,
    unit_tok: set[str],
    label_tok: set[str],
    hint_tok: set[str],
    physical_type: str,
) -> PageEvidence:
    """Evaluate one page against all ECRG rules."""

    # Build per-block token sets (fast path: skip empty blocks)
    block_toks: list[set[str]] = [_tok(b.text) for b in page_blocks]
    is_numeric = physical_type.lower() in _NUMERIC_PHYSICAL_TYPES

    # Rule 1 — unit adjacency
    # Find blocks containing a unit token, then check if any block within
    # _UNIT_ADJACENCY_MAX_BLOCKS positions contains a numeric value.
    unit_adjacency_score = 0.0
    for i, (blk, btoks) in enumerate(zip(page_blocks, block_toks)):
        if unit_tok and unit_tok & btoks:
            # Look for a numeric-compatible neighbour within the window
            window_start = max(0, i - _UNIT_ADJACENCY_MAX_BLOCKS)
            window_end = min(len(page_blocks), i + _UNIT_ADJACENCY_MAX_BLOCKS + 1)
            for j in range(window_start, window_end):
                if j == i:
                    continue
                if _satisfies_type(page_blocks[j], physical_type):
                    dist = abs(j - i)
                    # Closer = higher score
                    score = 1.0 / (1.0 + dist * 0.2)
                    unit_adjacency_score = max(unit_adjacency_score, score)

    # Rule 2 — label density
    all_label_hits: set[str] = set()
    for btoks in block_toks:
        all_label_hits |= (btoks & label_tok)
    label_density = len(all_label_hits)

    # Rule 3 — type cluster
    type_cluster_count = sum(
        1 for blk in page_blocks if _satisfies_type(blk, physical_type)
    ) if is_numeric else 0

    # Rule 4 — bridge header
    has_bridge = False
    if hint_tok:
        for btoks in block_toks:
            # A header block: token overlap with evidence_hint >= 0.3 Jaccard
            overlap = btoks & hint_tok
            if overlap and len(overlap) / len(btoks | hint_tok) >= 0.3:
                has_bridge = True
                break

    # Determine which rules fired
    fired: set[str] = set()
    if unit_adjacency_score > 0:
        fired.add("unit_adjacency")
    if label_density >= _LABEL_DENSITY_MIN:
        fired.add("label_density")
    if type_cluster_count >= _TYPE_CLUSTER_MIN and is_numeric:
        fired.add("type_cluster")
    if has_bridge:
        fired.add("bridge_header")

    return PageEvidence(
        page=page_num,
        unit_adjacency_score=unit_adjacency_score,
        label_density=label_density,
        type_cluster_count=type_cluster_count,
        has_bridge_header=has_bridge,
        rules_fired=frozenset(fired),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def localize_field(
    field: "SchemaField",
    doc_graph: "DocGraph",
) -> LocalizationResult:
    """Run the ECRG-style localization pass for one field over a document.

    Returns a LocalizationResult whose ``candidate_pages`` set contains only
    pages where evidence for this field is plausibly present.  The scout
    should restrict its anchor-block iteration to these pages.

    If ``fallback=True``, no pages passed any rule and the scout should score
    the full document (graceful degradation).
    """
    unit = getattr(field, "unit", "") or ""
    unit_aliases: list[str] = list(getattr(field, "unit_aliases", None) or [])
    all_unit_strings = [u for u in [unit] + unit_aliases if u]
    unit_tok = _unit_tokens(all_unit_strings) if all_unit_strings else set()
    label_tok = _tok(getattr(field, "label", "") + " " + getattr(field, "description", ""))
    hint_tok = _tok(getattr(field, "evidence_hint", "") or "")
    physical_type = getattr(field, "physical_type", "text")

    # Group blocks by page
    pages_blocks: dict[int, list["BlockNode"]] = {}
    for blk in doc_graph.iter_blocks():
        pages_blocks.setdefault(blk.page, []).append(blk)

    if not pages_blocks:
        return _localization_null(field.name)

    # Sort blocks within each page by reading order (y then x)
    for page_num in pages_blocks:
        pages_blocks[page_num].sort(key=lambda b: (b.bbox[1], b.bbox[0]))

    # Scan each page
    page_evidences: list[PageEvidence] = []
    for page_num, blocks in sorted(pages_blocks.items()):
        ev = _scan_page(
            page_num,
            blocks,
            unit_tok=unit_tok,
            label_tok=label_tok,
            hint_tok=hint_tok,
            physical_type=physical_type,
        )
        page_evidences.append(ev)

    # Rule 1 (unit_adjacency) takes priority — collect all pages where it fired
    rule1_pages = [ev for ev in page_evidences if "unit_adjacency" in ev.rules_fired]

    # Rule 2+3 pages (secondary evidence)
    rule23_pages = [
        ev for ev in page_evidences
        if ("label_density" in ev.rules_fired or "type_cluster" in ev.rules_fired)
        and ev not in rule1_pages
    ]

    # Rule 4 bridge pages (only include if rule 1/2/3 fired somewhere)
    bridge_pages = [
        ev for ev in page_evidences
        if "bridge_header" in ev.rules_fired
        and ev not in rule1_pages
        and ev not in rule23_pages
    ]

    candidate_evidences: list[PageEvidence] = []

    if rule1_pages:
        # Include rule 1 pages + any immediately adjacent pages (evidence may
        # span a page boundary — the value cell on p14, caption on p13)
        rule1_page_nums = {ev.page for ev in rule1_pages}
        candidate_evidences = rule1_pages[:]
        for pg in sorted(rule1_page_nums):
            for neighbor in (pg - 1, pg + 1):
                if neighbor in pages_blocks and neighbor not in rule1_page_nums:
                    # Include neighbor only if it has any qualifying evidence
                    nbr_ev = next((e for e in page_evidences if e.page == neighbor), None)
                    if nbr_ev and nbr_ev.rules_fired:
                        candidate_evidences.append(nbr_ev)

        # Also include rule 2/3 pages that scored well (multi-section evidence)
        for ev in rule23_pages:
            if ev.label_density >= _LABEL_DENSITY_MIN + 1 or ev.type_cluster_count >= _TYPE_CLUSTER_MIN + 2:
                candidate_evidences.append(ev)

    elif rule23_pages:
        candidate_evidences = rule23_pages[:]
        # Pull in bridge pages when only secondary rules fired
        candidate_evidences += bridge_pages

    elif bridge_pages:
        # Only bridge headers found — weak signal, add all of them
        candidate_evidences = bridge_pages[:]

    if not candidate_evidences:
        return _localization_null(field.name)

    candidate_pages = frozenset(ev.page for ev in candidate_evidences)
    rules_fired: dict[int, list[str]] = {
        ev.page: sorted(ev.rules_fired)
        for ev in candidate_evidences
    }

    # Best page: rule 1 winner by unit_adjacency_score
    best_ev: PageEvidence | None = None
    if rule1_pages:
        best_ev = max(rule1_pages, key=lambda e: e.unit_adjacency_score)
    elif rule23_pages:
        best_ev = max(rule23_pages, key=lambda e: e.label_density + e.type_cluster_count * 0.5)
    elif bridge_pages:
        best_ev = bridge_pages[0]

    confidence = 1.0 if rule1_pages else (0.6 if rule23_pages else 0.3)

    return LocalizationResult(
        field_name=field.name,
        candidate_pages=candidate_pages,
        best_page=best_ev.page if best_ev else None,
        rules_fired=rules_fired,
        confidence=confidence,
        fallback=False,
    )


def localize_all_fields(
    fields: "list[SchemaField]",
    doc_graph: "DocGraph",
) -> dict[str, LocalizationResult]:
    """Run localization for all fields in one pass over the doc graph.

    Groups blocks by page once, then calls localize_field for each field.
    Returns {field_name: LocalizationResult}.
    """
    return {f.name: localize_field(f, doc_graph) for f in fields}


# ---------------------------------------------------------------------------
# Block-level numeric anchor pass
# ---------------------------------------------------------------------------
#
# The page-level localizer above identifies *which* pages contain a
# unit-adjacent numeric candidate. This function descends one level: within
# those pages, it identifies *which blocks* are the unit-header anchors that
# the scout should hand to bind_fields() for traversal.
#
# Why a separate block-level pass:
#   The default scout ranks blocks by section/font/keyword heuristics, which
#   for narrative-rich documents (ESG reports) routes anchors toward
#   executive-summary paragraphs ("Our Scope 1 emissions were...") on early
#   pages, not toward the structured table on p47 that actually contains the
#   value. For float64 fields the unit token is the strongest structural
#   signal — a block containing "tCO₂e" sitting above a column of large
#   floats is almost certainly the column-header anchor of an emissions
#   table. BFS from there reaches the value cell in a single SAME_ROW or
#   ADJACENT_BELOW hop.
#
# Algorithm (no learnable parameters; runs in O(unit_blocks × scan_depth)):
#   1. Restrict to localization.candidate_pages (the unit_adjacency page set)
#   2. For each page, build a raster grid of blocks via raster_scan.py
#   3. Find cells whose text contains any field.unit_aliases token
#   4. Walk down the same column up to NUMERIC_SCAN_DEPTH rows; record any
#      cell whose text matches the large-numeric pattern as a candidate value
#   5. Score each (unit_block, candidate_value) pair by:
#        - column hit count (how many numeric rows in the same column)
#        - inverse vertical distance (closer = more likely the value)
#        - page-level numeric density (resolves ties when multiple pages
#          have unit hits)
#   6. Return top max_anchors NumericAnchor records sorted by score desc

# Max rows to scan downward from a unit-header cell looking for value
# candidates. 30 is enough for a typical 2024/2023/2022/baseline table with
# subtotal and footnote rows.
_NUMERIC_SCAN_DEPTH: int = 30

# Default raster x_tol (mirrors raster_scan._DEFAULT_X_TOL_PT). Kept here
# so the wide-sweep comparison in find_numeric_anchor_blocks has a stable
# reference without importing the raster module at module load time.
_DEFAULT_X_TOL_PT: float = 10.0

# Strict large-numeric pattern: at least 3 digits with separators, or 4+
# consecutive digits. Avoids matching page numbers, footnote markers, etc.
_LARGE_NUMERIC_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d{4,}(?:\.\d+)?\b")

# Broader pattern used in the wide-scan (chart) path where values appear at
# the display scale of the chart axis ("7.532", "33.847") rather than as
# raw integers ("7,532,000").  Matches decimals with ≥ 2 decimal places or
# any large-numeric pattern above.  The Society of Mind resolves scale.
_CHART_NUMERIC_RE = re.compile(
    r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b"    # comma-formatted
    r"|\b\d{4,}(?:\.\d+)?\b"               # 4+ digit integer
    r"|\b\d+\.\d{2,}\b"                    # decimal ≥ 2 dp: "7.532", "33.847"
)

# A unit-header block is short. Narrative paragraphs that happen to contain
# a unit token ("Our Scope 1 emissions of 140,074 tCO₂e represent...") must
# not be treated as table column headers — the column scan below them
# bleeds into following paragraphs and pulls back narrative text. Real
# table headers (e.g. "Scope 1 (tCO₂e)", "tCO2e", "MT CO2e") are short.
_MAX_UNIT_HEADER_CHARS: int = 60

# A column with only one numeric below it is almost certainly not a table
# column — it is more likely a number embedded in prose. Real emissions
# tables list at least the reporting year + a prior year + (often) baseline,
# yielding 2+ numeric values per column.
_MIN_COLUMN_NUMERIC_HITS: int = 2

# Blob-row structural guards (used by Path A in find_numeric_anchor_blocks).
# A real blob-row has a short row-label prefix followed by an immediately
# adjacent unit phrase and value, e.g.
#   "Total Scope 1 GHG Emissions 3,4,5 Tonnes of carbon dioxide equivalent 4,492,231"
#    └────────────── prefix (~33 chars) ──┘ └─── unit ───┘ └ gap ┘ └ value
# Narrative paragraphs have prose between the unit token and the value
# ("emissions of 4,492,231 tonnes CO2e, an increase of 5%") and long
# prose prefixes before any chemistry token appears.
_BLOB_ROW_MAX_PREFIX_CHARS: int = 120
_BLOB_ROW_MAX_UNIT_TO_VALUE_GAP: int = 80

# ── Option B: inline anchor extraction ────────────────────────────────────────
# Matches a number with an optional SI scale suffix (k/m/b/g).
# Used when a block contains both a unit alias AND an embedded numeric, e.g.
# "Scope 1: 7.5m tonnes of CO2" — the unit token is "tonnes" and the value
# is "7.5m" (= 7,500,000). The regex intentionally avoids look-ahead so it
# can be applied to a substring (pre-unit window) safely.
_INLINE_SCALE_RE = re.compile(r"(\d[\d,.]*)([kKmMbBgG])?")

_INLINE_SCALE_MAP: dict[str, float] = {
    "k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0, "g": 1_000_000_000.0
}


@dataclass(frozen=True)
class NumericAnchor:
    """Block-level anchor candidate for a float64 field.

    A NumericAnchor pairs a unit-header block (the anchor for graph traversal)
    with the nearest plausible value cell below it in the same column. The
    scout emits the ``block_id`` (the unit header) as the anchor; the
    ``candidate_value_id`` is carried for use by the axis_resolver.
    """

    block_id: str               # the unit-token / column-header block
    candidate_value_id: str     # nearest float block below in same column
    page: int
    row_idx: int                # raster row index of the unit header
    col_idx: int                # raster col index of the unit header
    column_hit_count: int       # how many numeric cells in the column below
    density_score: float        # composite anchor strength (higher = better)


def page_numeric_density(
    doc_graph: "DocGraph",
    page: int,
) -> float:
    """Fraction of text blocks on a page that contain a large numeric value.

    Promoted to a public helper so the numeric anchor pass can tie-break
    between equally-scored unit-header pages (a dense data-table page wins
    over a narrative page that happens to mention the unit once).
    """
    from layout_extract.raster_scan import _iter_page_blocks  # local import

    blocks = _iter_page_blocks(doc_graph, page)
    if not blocks:
        return 0.0
    n_numeric = sum(1 for b in blocks if _LARGE_NUMERIC_RE.search(b.text or ""))
    return n_numeric / float(len(blocks))


def _try_inline_anchor(
    block_id: str,
    cell_text: str,
    unit_tok: set[str],
    page: int,
    density: float,
) -> "NumericAnchor | None":
    """Option B — inline anchor.

    When a block contains both a unit-alias token AND an adjacent numeric
    (e.g. "Scope 1: 7.5m tonnes of CO2"), emit it as a self-anchoring
    NumericAnchor.  The LLM receives the full block text as the value
    candidate and resolves scale ("7.5m" → 7,500,000) at propose time.

    Search strategy: find the EARLIEST unit-token position in the text,
    then take the LAST numeric match in the preceding window — this
    captures the value immediately before the unit, not the ordinal ("1")
    at the start of a label like "Scope 1: 7.5m tonnes".

    Score is intentionally lower than table anchors (column_hit_count=0,
    density_score ≈ 1.5) so that well-structured table candidates rank
    above inline ones when both are present.
    """
    cell_lower = cell_text.lower()

    # Find the earliest unit-token character position in the raw text
    earliest_unit_pos: int = len(cell_text)
    for tok in unit_tok:
        pos = cell_lower.find(tok)
        if 0 <= pos < earliest_unit_pos:
            earliest_unit_pos = pos

    if earliest_unit_pos == len(cell_text):
        return None  # unit not found in text (shouldn't happen — guard only)

    # Only search up to (and just past) the unit token position so we pick
    # the number immediately before the unit, not the trailing footnote digits.
    prefix = cell_text[: earliest_unit_pos + 1]

    # Walk all numeric matches; keep the last one (closest to the unit token)
    last_match = None
    for m in _INLINE_SCALE_RE.finditer(prefix):
        if m.group(1):  # has at least one digit
            last_match = m

    if last_match is None:
        return None

    raw_digits = last_match.group(1).replace(",", "")
    scale_char = (last_match.group(2) or "").lower()
    scale = _INLINE_SCALE_MAP.get(scale_char, 1.0)

    try:
        val = float(raw_digits) * scale
    except ValueError:
        return None

    if val <= 0:
        return None

    return NumericAnchor(
        block_id=block_id,
        candidate_value_id=block_id,  # self-anchoring — value is embedded in anchor text
        page=page,
        row_idx=-1,    # no raster position — inline blocks have no column structure
        col_idx=-1,
        column_hit_count=0,
        density_score=1.5 + density,  # lower than table anchors; SoM does the rest
    )


def _wide_span_downward(
    doc_graph: "DocGraph",
    page: int,
    anchor_x0: float,
    anchor_y0: float,
    *,
    x_tol: float,
    scan_depth: int,
) -> "list":
    """Option A — wide-span column sweep.

    Collect blocks on ``page`` whose left edge (x0) is within ``x_tol``
    PDF points of ``anchor_x0`` and whose top edge (y0) is below
    ``anchor_y0``.  Returns up to ``scan_depth`` blocks sorted top-down.

    Used when the schema sets ``axis_scan_x_tol_pt > 10`` to handle
    chart layouts where the unit-header block ("million tonnes CO2e" at
    x=749) and the value annotation ("7.532" at x=943) are separated by
    ~200 pt — far outside the typographic x_tol=10 used for tables.
    Raw bbox comparison rather than raster-band quantization avoids the
    rounding artefacts that prevent them from landing in the same band
    for any plausible x_tol multiple.
    """
    from layout_extract.raster_scan import GridCell, _iter_page_blocks

    blocks = _iter_page_blocks(doc_graph, page)
    below = [
        b for b in blocks
        if b.bbox is not None
        and abs(b.bbox[0] - anchor_x0) <= x_tol
        and b.bbox[1] > anchor_y0
    ]
    below.sort(key=lambda b: b.bbox[1])
    return [
        GridCell(block_id=b.id, text=b.text or "", bbox=b.bbox)
        for b in below[:scan_depth]
    ]


def find_numeric_anchor_blocks(
    field: "SchemaField",
    doc_graph: "DocGraph",
    localization: LocalizationResult,
    *,
    max_anchors: int = 5,
    scan_depth: int = _NUMERIC_SCAN_DEPTH,
    # BO-sampled overrides: when provided by runner.py via the SearchBandit,
    # these take priority over the schema field values.  The schema values serve
    # as the default arms; the bandit explores around them.
    axis_scan_x_tol_pt: "int | None" = None,
) -> "list[NumericAnchor]":
    """Find unit-header blocks suitable as float64 anchors.

    Restricted to ``localization.candidate_pages`` — pages where the existing
    page-level localizer already detected unit-adjacency. Returns at most
    ``max_anchors`` records sorted by composite density score descending.

    When the localizer yielded no candidate pages (``localization.fallback``
    is True or ``candidate_pages`` is empty), returns an empty list. The
    scout's existing TOC/font path handles that case.
    """
    if not getattr(field, "unit_aliases", None) and not getattr(field, "unit", None):
        # Cannot anchor by unit if the schema does not declare one.
        return []
    if localization.fallback or not localization.candidate_pages:
        return []

    # Tokenise unit aliases the same way the page-level localizer does so the
    # block-level pass agrees with which strings count as "unit tokens".
    unit_strings = [u for u in [
        getattr(field, "unit", "") or "",
        *(getattr(field, "unit_aliases", None) or []),
    ] if u]
    unit_tok = _unit_tokens(unit_strings) if unit_strings else set()
    if not unit_tok:
        return []

    from layout_extract.raster_scan import (
        raster_scan_page,
        column_downward_from,
    )

    # Option A: schema-driven wide-span x_tol for chart layouts.
    # Priority: BO-sampled override kwarg > schema field value > default 10 pt.
    # Set to ~250 when unit headers and value annotations are ~200 pt apart
    # horizontally (common in bar/infographic layouts).
    x_tol: float = float(
        axis_scan_x_tol_pt
        or getattr(field, "axis_scan_x_tol_pt", None)
        or 0
    ) or _DEFAULT_X_TOL_PT

    # When the wide sweep is active, relax the minimum column hit requirement
    # to 1: chart axes often have a single annotated value per series, not a
    # multi-row table column.  The Society of Mind eliminates wrong candidates
    # downstream; false-negative anchors are unrecoverable.
    min_col_hits: int = 1 if x_tol > _DEFAULT_X_TOL_PT else _MIN_COLUMN_NUMERIC_HITS

    anchors: list[NumericAnchor] = []

    for page in sorted(localization.candidate_pages):
        grid = raster_scan_page(doc_graph, page)
        if not grid:
            continue

        density = page_numeric_density(doc_graph, page)

        for r, cols in grid.items():
            for c, cell in cols.items():
                cell_text = cell.text or ""
                cell_tokens = _tok(cell_text)
                # Schema-driven unit match: the cell must contain at least one
                # token from the field's unit_aliases (as declared in the
                # schema). This is the only source of unit vocabulary — no
                # hardcoded terms live in this module. Ambiguous short tokens
                # (e.g. "in", "of") with length < 3 are already filtered by
                # _tok(); remaining hits are discriminative when the schema
                # unit_aliases include specific enough variants (abbreviations
                # like "tco2e" or spell-outs like "tonnes of CO2 equivalent").
                # Ambiguity between schema token variants is resolved by the
                # blob-row structural tests below.
                matched_unit_toks = unit_tok & cell_tokens
                if not matched_unit_toks:
                    continue
                # Specificity guard: require at least one matched token to have
                # length ≥ 3.  Two-character tokens like "in" (from "in tonnes")
                # or "of" are English stop words that appear in almost every
                # block — they generate enormous false-positive anchor sets when
                # the document is narrative-heavy.  This is a purely structural
                # filter with no domain knowledge: it requires that the unit
                # alias match comes from a *specific* token, not a function word.
                if not any(len(tok) >= 3 for tok in matched_unit_toks):
                    continue

                # Path A — blob-row anchor (label + unit spell-out + values
                # in one block). Real blob rows have:
                #   1. cell contains >= MIN large numerics
                #   2. unit-token position < first numeric start
                #   3. prefix before unit is short (table row labels are short)
                #   4. gap unit→value is short (unit touches value)
                numeric_matches = list(_LARGE_NUMERIC_RE.finditer(cell_text))
                self_numeric_hits = len(numeric_matches)
                if self_numeric_hits >= _MIN_COLUMN_NUMERIC_HITS:
                    first_numeric_start = numeric_matches[0].start()
                    cell_lower = cell_text.lower()
                    unit_positions = [
                        cell_lower.find(tok)
                        for tok in (unit_tok & cell_tokens)
                        if cell_lower.find(tok) >= 0
                    ]
                    earliest_unit = min(unit_positions) if unit_positions else -1
                    prefix_len = earliest_unit
                    gap_unit_to_value = first_numeric_start - earliest_unit
                    if (
                        0 <= earliest_unit < first_numeric_start
                        and prefix_len <= _BLOB_ROW_MAX_PREFIX_CHARS
                        and gap_unit_to_value <= _BLOB_ROW_MAX_UNIT_TO_VALUE_GAP
                    ):
                        score = (
                            float(self_numeric_hits)
                            + 2.0 * float(density)
                            + 1.5
                        )
                        anchors.append(
                            NumericAnchor(
                                block_id=cell.block_id,
                                candidate_value_id=cell.block_id,
                                page=page,
                                row_idx=r,
                                col_idx=c,
                                column_hit_count=self_numeric_hits,
                                density_score=score,
                            )
                        )
                        continue

                # Path B — gridded column anchor: a short header cell
                # ("Scope 1 (tCO₂e)") sitting above a column of numerics.
                # When axis_scan_x_tol_pt is set (Option A), the downward
                # sweep uses raw bbox x-proximity instead of raster column
                # bands — this bridges the ~200 pt gap between a chart's
                # unit-header block and its value annotation.
                if len(cell_text) > _MAX_UNIT_HEADER_CHARS:
                    # Skip Path B but still attempt Path C (inline) below.
                    inline = _try_inline_anchor(
                        cell.block_id, cell_text, unit_tok, page, density
                    )
                    if inline is not None:
                        anchors.append(inline)
                    continue

                # Option A: wide-span sweep or default raster column scan
                anchor_x0 = cell.bbox[0] if cell.bbox else 0.0
                anchor_y0 = cell.bbox[1] if cell.bbox else 0.0
                if x_tol > _DEFAULT_X_TOL_PT:
                    downward = _wide_span_downward(
                        doc_graph, page, anchor_x0, anchor_y0,
                        x_tol=x_tol, scan_depth=scan_depth,
                    )
                else:
                    downward = column_downward_from(grid, r, c, max_rows=scan_depth)

                # In the wide-sweep path, chart values appear at display scale
                # ("7.532") which doesn't match _LARGE_NUMERIC_RE.  Use the
                # broader _CHART_NUMERIC_RE so chart annotations are found.
                numeric_re = _CHART_NUMERIC_RE if x_tol > _DEFAULT_X_TOL_PT else _LARGE_NUMERIC_RE

                first_value: str | None = None
                column_hit_count = 0
                for below in downward:
                    if numeric_re.search(below.text or ""):
                        column_hit_count += 1
                        if first_value is None:
                            first_value = below.block_id

                if first_value is not None and column_hit_count >= min_col_hits:
                    # Composite score: more column hits + denser page beats a
                    # one-off unit-token mention on a narrative page.
                    score = (
                        float(column_hit_count)
                        + 2.0 * float(density)
                        + (1.0 if column_hit_count >= 2 else 0.0)
                    )
                    anchors.append(
                        NumericAnchor(
                            block_id=cell.block_id,
                            candidate_value_id=first_value,
                            page=page,
                            row_idx=r,
                            col_idx=c,
                            column_hit_count=column_hit_count,
                            density_score=score,
                        )
                    )
                else:
                    # Path B found nothing useful — fall through to Path C.
                    # Path C — inline anchor (Option B): emit when the unit-
                    # header cell itself embeds a numeric ("7.5m tonnes CO2").
                    # Score is lower than table anchors; the Society of Mind
                    # verifies scale and label context before accepting.
                    inline = _try_inline_anchor(
                        cell.block_id, cell_text, unit_tok, page, density
                    )
                    if inline is not None:
                        anchors.append(inline)

    if not anchors:
        return []

    anchors.sort(key=lambda a: (-a.density_score, a.page, a.row_idx))
    # Deduplicate by block_id while preserving rank order.
    seen: set[str] = set()
    out: list[NumericAnchor] = []
    for a in anchors:
        if a.block_id in seen:
            continue
        seen.add(a.block_id)
        out.append(a)
        if len(out) >= max_anchors:
            break
    return out
