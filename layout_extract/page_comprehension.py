"""Page-level semantic comprehension — one LLM call per page, shared across all fields.

Before any field is extracted from a page, this module asks the model to read
the full page text in reading order and describe what it is looking at: is this
a table, a narrative section, a list of policy statements, a form, or something
mixed?  It also notes structural features that every downstream extractor needs:

  • Table column headers — and whether any are year sequences (→ not data cells)
  • Scale qualifiers on unit headers (million, thousands, kt, mt …)
  • Section / heading context (what topic does this page belong to?)
  • Declared or inferred units for any numeric block
  • Identifiable entity / policy / framework mentions (IFRS S1, TNFD, Scope 1 …)

The result — a :class:`PageUnderstanding` — is field-type agnostic.  The same
object enriches the propose prompt regardless of whether the field is a numeric
emission value, a boolean governance flag, a stock ticker, or a URL.

Design rules
────────────
• Cached per (doc_id, page).  Multiple fields on the same page share one call.
• Graceful degradation: failure returns an empty PageUnderstanding so callers
  need no error handling.
• Read-only: never mutates the DocGraph.
• Schema-free: no field schema is imported here.  The comprehension is purely
  about document structure, not about what we are trying to extract.
• Raw LLM JSON is stored on the object for debugging and schema evolution.
• A quality signal (0.0–1.0) is computed and stored so callers can decide
  how much to trust the page context.

Content-type taxonomy (machine-friendly, normalized)
─────────────────────────────────────────────────────
  table      — one or more data grids with row/column structure
  narrative  — prose paragraphs without tabular structure
  list       — bullet / numbered list items
  form       — labelled input/output fields (cover pages, data forms)
  chart      — charts / graphs with minimal extractable text
  mixed      — two or more of the above combined
  unknown    — could not determine
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from layout_extract.doc_graph import DocGraph
    from layout_extract.llm import LLMClient

logger = logging.getLogger(__name__)

# Maximum characters of page text sent to comprehension LLM.
_MAX_PAGE_CHARS = 3_000

# Comprehension is only run when a page has at least this many non-space chars.
_MIN_PAGE_CHARS = 60

# Maximum tokens the comprehension reply may use.
_MAX_COMPLETION_TOKENS = 512

# Normalised set of allowed content_type values — anything else collapses to "unknown".
_CONTENT_TYPES: frozenset[str] = frozenset(
    {"table", "narrative", "list", "form", "chart", "mixed", "unknown"}
)

# Non-capturing year pattern — findall() returns full 4-digit tokens.
_YEAR_SEQ_RE = re.compile(r"\b(?:19|20)\d{2}\b")


# ---------------------------------------------------------------------------
# Scale vocabulary
# ---------------------------------------------------------------------------

_SCALE_WORD_MAP: dict[str, float] = {
    "thousand": 1_000, "thousands": 1_000, "k": 1_000,
    "million": 1_000_000, "millions": 1_000_000, "m": 1_000_000, "mn": 1_000_000,
    "billion": 1_000_000_000, "billions": 1_000_000_000,
    "b": 1_000_000_000, "bn": 1_000_000_000,
    "mt": 1_000_000, "mmt": 1_000_000,
    "kt": 1_000, "kmt": 1_000,
}
_SCALE_RE = re.compile(
    r"\b(million|millions|thousand|thousands|billion|billions|mn|bn|[kmb]t?)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Output dataclass — strictly read-only after construction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PageUnderstanding:
    """Semantic model of one PDF page.

    All attributes are immutable after construction.  Downstream code must
    never write to this object — treat it as a read-only page prior.

    quality (0.0–1.0) indicates how reliable the comprehension is:
      1.0  — LLM ran, produced a full structured response
      0.5  — LLM ran but response was partial or low-information
      0.0  — deterministic-only; LLM did not run or failed
    """

    doc_id: str = ""
    page: int = 0

    # Normalised content type (from _CONTENT_TYPES taxonomy)
    content_type: str = "unknown"

    # 1–3 sentence description of what this page is about
    semantic_summary: str = ""

    # Column headers exactly as printed (preserves year tokens, units, scale)
    table_column_headers: tuple[str, ...] = field(default_factory=tuple)

    # Row labels/categories exactly as printed
    table_row_labels: tuple[str, ...] = field(default_factory=tuple)

    # Scale qualifier word detected in any column/unit header ("million", "kt" …)
    scale_qualifier: str = ""

    # Numeric multiplier that corresponds to scale_qualifier (1.0 if none)
    scale_factor: float = 1.0

    # Block IDs identified as compound year-header rows (not value cells)
    year_header_block_ids: frozenset[str] = field(default_factory=frozenset)

    # Section / heading that introduces this page's content
    section_context: str = ""

    # Free-form structural observations from the LLM (≤ 300 chars)
    structure_notes: str = ""

    # Named entities, frameworks, or standards mentioned
    entities_mentioned: tuple[str, ...] = field(default_factory=tuple)

    # Reliability signal — see class docstring
    quality: float = 0.0

    # Whether the LLM enrichment step ran
    llm_ran: bool = False

    # Raw LLM JSON response for debugging and schema evolution
    _raw_llm: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


# ---------------------------------------------------------------------------
# Mutable builder — converted to frozen PageUnderstanding at the end
# ---------------------------------------------------------------------------

@dataclass
class _PageUnderstandingBuilder:
    doc_id: str = ""
    page: int = 0
    content_type: str = "unknown"
    semantic_summary: str = ""
    table_column_headers: list[str] = field(default_factory=list)
    table_row_labels: list[str] = field(default_factory=list)
    scale_qualifier: str = ""
    scale_factor: float = 1.0
    year_header_block_ids: set[str] = field(default_factory=set)
    section_context: str = ""
    structure_notes: str = ""
    entities_mentioned: list[str] = field(default_factory=list)
    quality: float = 0.0
    llm_ran: bool = False
    _raw_llm: dict[str, Any] = field(default_factory=dict)

    def build(self) -> PageUnderstanding:
        return PageUnderstanding(
            doc_id=self.doc_id,
            page=self.page,
            content_type=self.content_type,
            semantic_summary=self.semantic_summary,
            table_column_headers=tuple(self.table_column_headers),
            table_row_labels=tuple(self.table_row_labels),
            scale_qualifier=self.scale_qualifier,
            scale_factor=self.scale_factor,
            year_header_block_ids=frozenset(self.year_header_block_ids),
            section_context=self.section_context,
            structure_notes=self.structure_notes,
            entities_mentioned=tuple(self.entities_mentioned),
            quality=self.quality,
            llm_ran=self.llm_ran,
            _raw_llm=self._raw_llm,
        )


# ---------------------------------------------------------------------------
# Deterministic pre-pass (no LLM) — seeds the builder
# ---------------------------------------------------------------------------

def _deterministic_pass(
    doc_id: str,
    page: int,
    blocks: list[Any],
) -> _PageUnderstandingBuilder:
    """Build a PageUnderstandingBuilder using only regex/heuristics.

    Year-sequence detection: blocks containing 2+ distinct year tokens
    (e.g. "Category 2022 2023 2024") are compound column-header rows —
    not value cells.  Their IDs are recorded so the axis resolver can skip them.

    Scale detection: the most frequent scale qualifier on the page is recorded
    with its multiplier so downstream agents know the unit scale without
    reading the full column header text.
    """
    b = _PageUnderstandingBuilder(doc_id=doc_id, page=page)

    scale_hits: list[tuple[float, str]] = []

    for blk in blocks:
        text = (getattr(blk, "text", None) or "").strip()
        if not text:
            continue
        bid = getattr(blk, "id", "") or getattr(blk, "block_id", "")

        # Year-sequence detection using non-capturing group → findall returns
        # full 4-digit year strings (e.g. ['2022', '2023', '2024']).
        years = _YEAR_SEQ_RE.findall(text)
        if len(years) >= 2:
            if bid:
                b.year_header_block_ids.add(bid)

        # Scale qualifier detection
        hit = _SCALE_RE.search(text)
        if hit:
            key = hit.group(1).lower()
            factor = _SCALE_WORD_MAP.get(key, 0.0)
            if factor > 0:
                scale_hits.append((factor, key))

    if scale_hits:
        # Counter keys are (factor, key) tuples.
        # most_common(1) → [( (factor, key), count )]
        # [0]            → ( (factor, key), count )
        # [0][0]         → (factor, key)  ← unpack into two variables
        (top_factor, top_word), _count = Counter(scale_hits).most_common(1)[0]
        b.scale_qualifier = top_word
        b.scale_factor = top_factor

    return b


# ---------------------------------------------------------------------------
# LLM enrichment prompt
# ---------------------------------------------------------------------------

_COMPREHENSION_SYSTEM = """\
You are a document structure analyst.  Your job is to read the text of one PDF
page (extracted in reading order) and describe its semantic structure.

Respond with a JSON object containing EXACTLY these keys:

  content_type        : EXACTLY ONE of: "table", "narrative", "list", "form",
                        "chart", "mixed", "unknown"
  semantic_summary    : 1–3 sentences describing what this page is about
  table_column_headers: array of strings — every column header exactly as printed
                        (e.g. ["Scope 1", "Scope 2 (MWh)", "2024", "2023", "2022"])
                        Empty array [] if no table is present.
  table_row_labels    : array of strings — every row label/category exactly as printed
                        (e.g. ["Scope 1 Direct Emissions", "Scope 2 Location-based"])
                        Empty array [] if no table is present.
  scale_qualifier     : the unit-scale word found in any column/unit header
                        (e.g. "million", "thousands", "kt") — or "" if none.
  section_context     : the heading or section title introducing this page, or "".
  structure_notes     : one sentence of observations useful to an extraction agent
                        (e.g. "years 2022 2023 2024 are column headers; unit header
                        says (million tonnes CO2e); row Scope 1 has value 7.532")
  entities_mentioned  : array of named entities, frameworks, or standards
                        (e.g. ["IFRS S1", "TNFD", "GHG Protocol", "Scope 1"])

Copy column headers and row labels VERBATIM — do not paraphrase.
Do NOT invent information absent from the page text.
"""


def _score_quality(obj: dict[str, Any]) -> float:
    """Compute a quality score 0.0–1.0 for an LLM comprehension response.

    Higher score = more fields populated with useful content.
    """
    score = 0.0
    if obj.get("content_type") in _CONTENT_TYPES - {"unknown"}:
        score += 0.2
    if obj.get("semantic_summary"):
        score += 0.2
    if obj.get("table_column_headers"):
        score += 0.2
    if obj.get("table_row_labels"):
        score += 0.15
    if obj.get("structure_notes"):
        score += 0.1
    if obj.get("entities_mentioned"):
        score += 0.1
    if obj.get("scale_qualifier"):
        score += 0.05
    return round(min(score, 1.0), 2)


# ---------------------------------------------------------------------------
# LLM enrichment pass
# ---------------------------------------------------------------------------

async def _llm_enrich(
    b: _PageUnderstandingBuilder,
    page_text: str,
    llm: "LLMClient",
) -> _PageUnderstandingBuilder:
    """Fill in semantic fields on *b* using an LLM call.

    The raw JSON response is stored on b._raw_llm regardless of whether
    parsing succeeds, so callers can inspect it for debugging.
    """
    user = (
        f"Page {b.page + 1} text (reading order):\n"
        f"---\n{page_text[:_MAX_PAGE_CHARS]}\n---\n"
        "Describe the structure of this page."
    )
    try:
        obj = await llm.json_completion(
            system=_COMPREHENSION_SYSTEM,
            user=user,
            max_tokens=_MAX_COMPLETION_TOKENS,
        )
    except Exception as exc:
        logger.debug("page_comprehension LLM failed p%d: %s", b.page, exc)
        return b

    b._raw_llm = dict(obj)

    raw_ct = str(obj.get("content_type") or "unknown").lower().strip()
    b.content_type = raw_ct if raw_ct in _CONTENT_TYPES else "unknown"

    b.semantic_summary = str(obj.get("semantic_summary") or "")[:400]
    b.section_context  = str(obj.get("section_context")  or "")[:200]
    b.structure_notes  = str(obj.get("structure_notes")  or "")[:300]

    raw_cols = obj.get("table_column_headers")
    if isinstance(raw_cols, list):
        b.table_column_headers = [str(h) for h in raw_cols if h]

    raw_rows = obj.get("table_row_labels")
    if isinstance(raw_rows, list):
        b.table_row_labels = [str(r) for r in raw_rows if r]

    raw_ents = obj.get("entities_mentioned")
    if isinstance(raw_ents, list):
        b.entities_mentioned = [str(e) for e in raw_ents if e]

    # LLM may refine the scale qualifier found in the deterministic pass.
    llm_scale = str(obj.get("scale_qualifier") or "").strip().lower()
    if llm_scale and llm_scale in _SCALE_WORD_MAP:
        b.scale_qualifier = llm_scale
        b.scale_factor = _SCALE_WORD_MAP[llm_scale]

    b.quality = _score_quality(obj)
    b.llm_ran = True
    return b


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def comprehend_page(
    doc_graph: "DocGraph",
    page: int,
    llm: "LLMClient",
) -> PageUnderstanding:
    """Build a PageUnderstanding for one page.

    Runs the deterministic pass first, then enriches with an LLM call.
    Always returns a valid (frozen) PageUnderstanding even if the LLM fails.
    """
    blocks = [b for b in doc_graph.iter_blocks() if b.page == page]

    builder = _deterministic_pass(doc_graph.doc_id, page, blocks)

    page_text = _page_text_in_reading_order(blocks)
    if len(page_text.replace(" ", "")) >= _MIN_PAGE_CHARS:
        builder = await _llm_enrich(builder, page_text, llm)

    # Post-process: any LLM-reported column header that looks like a compound
    # year header → find matching blocks by text and add to year_header_block_ids.
    year_header_texts: set[str] = {
        h for h in builder.table_column_headers
        if len(_YEAR_SEQ_RE.findall(h)) >= 2
    }
    if year_header_texts:
        for blk in blocks:
            txt = (getattr(blk, "text", None) or "").strip()
            if txt in year_header_texts:
                bid = getattr(blk, "id", "") or getattr(blk, "block_id", "")
                if bid:
                    builder.year_header_block_ids.add(bid)

    pu = builder.build()
    logger.debug(
        "page_comprehension p%d: type=%s scale=%s quality=%.2f "
        "headers=%d rows=%d year_headers=%d llm=%s",
        page, pu.content_type, pu.scale_qualifier or "none",
        pu.quality, len(pu.table_column_headers), len(pu.table_row_labels),
        len(pu.year_header_block_ids), pu.llm_ran,
    )
    return pu


def _page_text_in_reading_order(blocks: list[Any]) -> str:
    """Assemble page text sorted by (y0, x0) — top-to-bottom, left-to-right."""
    def _key(blk: Any) -> tuple[float, float]:
        bbox = getattr(blk, "bbox", None)
        return (bbox[1], bbox[0]) if bbox and len(bbox) >= 4 else (0.0, 0.0)

    return "\n".join(
        (getattr(blk, "text", None) or "").strip()
        for blk in sorted(blocks, key=_key)
        if (getattr(blk, "text", None) or "").strip()
    )


def render_for_prompt(pu: PageUnderstanding, max_chars: int = 600) -> str:
    """Format a PageUnderstanding as a compact context block for the propose prompt.

    Field-type agnostic: the same rendering works for numeric, flag, string,
    and URL fields.  Returns an empty string when the understanding carries
    no useful information (avoids padding the prompt for blank pages).

    The quality signal gates how much context we expose: low-quality pages
    (deterministic-only) contribute only their structural observations; high-
    quality pages also contribute the semantic summary and entity mentions.
    """
    # No useful content — don't pad the prompt.
    has_content = any([
        pu.semantic_summary, pu.structure_notes,
        pu.table_column_headers, pu.section_context,
    ])
    if not has_content:
        return ""

    parts: list[str] = []

    if pu.section_context:
        parts.append(f"Section: {pu.section_context}")

    if pu.content_type != "unknown":
        parts.append(f"Content type: {pu.content_type}")

    # Only show the semantic summary when the LLM ran with decent quality.
    if pu.semantic_summary and pu.quality >= 0.3:
        parts.append(f"Page summary: {pu.semantic_summary}")

    if pu.table_column_headers:
        parts.append("Column headers: " + " | ".join(pu.table_column_headers[:12]))

    if pu.table_row_labels:
        parts.append("Row labels: " + " | ".join(pu.table_row_labels[:12]))

    if pu.scale_qualifier:
        parts.append(
            f"Scale qualifier: '{pu.scale_qualifier}' (× {int(pu.scale_factor):,})"
            f" — multiply any small decimal value from this page by this factor"
        )

    if pu.structure_notes:
        parts.append(f"Structure notes: {pu.structure_notes}")

    if pu.entities_mentioned and pu.quality >= 0.4:
        parts.append("Entities/frameworks: " + ", ".join(pu.entities_mentioned[:10]))

    if pu.year_header_block_ids:
        n = len(pu.year_header_block_ids)
        parts.append(
            f"NOTE: {n} block(s) on this page contain year-sequences "
            f"(e.g. '2022 2023 2024') — these are column-header rows, NOT data values."
        )

    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars] + "…"
    return f"[PAGE CONTEXT — p{pu.page + 1} quality={pu.quality:.2f}]\n{text}\n"


# ---------------------------------------------------------------------------
# Page comprehension cache — async-safe, shared within one document run
# ---------------------------------------------------------------------------

class PageComprehensionCache:
    """Async-safe per-document cache.  One entry per page number.

    Usage::

        cache = PageComprehensionCache()
        pu = await cache.get(doc_graph, page=5, llm=llm)

    The cache is intentionally not persisted across runs — each run builds
    fresh page priors so stale document understanding never affects extraction.
    """

    def __init__(self) -> None:
        self._store: dict[int, PageUnderstanding] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    async def get(
        self,
        doc_graph: "DocGraph",
        page: int,
        llm: "LLMClient",
    ) -> PageUnderstanding:
        if page in self._store:
            return self._store[page]

        if page not in self._locks:
            self._locks[page] = asyncio.Lock()

        async with self._locks[page]:
            if page in self._store:
                return self._store[page]
            pu = await comprehend_page(doc_graph, page, llm)
            self._store[page] = pu
            return pu

    def get_cached(self, page: int) -> PageUnderstanding | None:
        """Return the cached understanding without triggering LLM enrichment."""
        return self._store.get(page)

    def warm_from_deterministic(self, doc_graph: "DocGraph") -> None:
        """Pre-populate all pages with deterministic data (no LLM).

        Called synchronously during doc ingest so year-header and scale
        detection is available immediately — even before the first async
        ``get()`` call triggers LLM enrichment.
        """
        page_blocks: dict[int, list[Any]] = {}
        for blk in doc_graph.iter_blocks():
            p = blk.page
            if p not in page_blocks:
                page_blocks[p] = []
            page_blocks[p].append(blk)

        for p, blocks in page_blocks.items():
            builder = _deterministic_pass(doc_graph.doc_id, p, blocks)
            self._store[p] = builder.build()

        logger.debug(
            "page_comprehension warm: %d pages doc=%s",
            len(page_blocks), doc_graph.doc_id,
        )
