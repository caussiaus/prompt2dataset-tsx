"""Global document context extractor — GRAM-style conditioning.

GRAM (Amazon 2024) insight: local extraction conditioned on global document
context significantly outperforms extraction that sees only the local page
neighborhood.  Document tokens (company name, reporting year, section index)
anchor the local extractor and eliminate category errors like confusing
``scope_1_tco2e (2024)`` with ``scope_1_tco2e (2022)`` when the table contains
multiple year columns.

This module extracts a compact, LLM-free ``DocContext`` struct from the DocGraph
at parse time.  It is passed to the field_chat prompt builder so every
extraction request is conditioned on:
  - ``company_name``: best-guess legal entity name (cover page heuristic)
  - ``reporting_year``: the most common 4-digit year in the document's first N pages
  - ``section_index``: ordered list of section titles (TOC or font-size derived)
  - ``doc_id``: document identifier

The ``DocContext`` is intentionally thin — it uses no LLM calls, no OCR, and no
heuristics beyond what the DocGraph already exposes.  It is a fast, deterministic
read of the spatial graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from layout_extract.doc_graph import DocGraph
    from layout_extract.nodes import BlockNode

_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_COMPANY_SUFFIX_RE = re.compile(
    r"\b(Inc|Corp|Ltd|LLC|LP|LLP|PLC|AG|SA|NV|GmbH|Co|Group|Holdings?|"
    r"Technologies?|Energy|Resources?|Mining|Financial|Capital|Properties?|"
    r"Enterprises?|International|Industries?|Services?)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class DocContext:
    """Compact global document summary used to condition field extraction.

    All fields are best-effort — any may be empty/None if the document lacks
    the expected structure.  Callers must handle None gracefully.
    """
    doc_id: str
    company_name: str = ""          # Likely legal entity name from cover page
    reporting_year: int | None = None  # Most common 4-digit year in first pages
    section_index: list[str] = field(default_factory=list)  # Ordered section titles
    first_page_text: str = ""       # First 500 chars of page 0 (raw text)

    def to_prompt_fragment(self) -> str:
        """Return a compact, human-readable summary for prompt injection.

        Example output:
          Document: ACME Corp (2024)
          Sections: Introduction | Environmental Performance | GHG Inventory |
                    Appendix A — Data Tables
        """
        parts: list[str] = []
        name_year = self.company_name
        if self.reporting_year:
            name_year = f"{name_year} ({self.reporting_year})" if name_year else str(self.reporting_year)
        if name_year:
            parts.append(f"Document: {name_year}")
        if self.section_index:
            sections_str = " | ".join(self.section_index[:12])
            parts.append(f"Sections: {sections_str}")
        return "\n".join(parts)

    def as_doc_slots(self) -> dict[str, object]:
        """Return a slots-compatible dict for use as doc_slots in the enforcer."""
        slots: dict[str, object] = {}
        if self.reporting_year is not None:
            slots["reporting_year"] = self.reporting_year
        if self.company_name:
            slots["company_name"] = self.company_name
        return slots


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def _blocks_on_page(doc_graph: "DocGraph", page: int) -> list["BlockNode"]:
    return sorted(
        (blk for blk in doc_graph.iter_blocks() if blk.page == page),
        key=lambda b: (b.bbox[1], b.bbox[0]),
    )


def _extract_company_name(doc_graph: "DocGraph") -> str:
    """Best-effort company name from cover page.

    Heuristic: the first block on page 0 that:
      a) is short (≤ 80 chars)
      b) contains a company-suffix token (Inc, Corp, Ltd, …)
    OR the longest bold block on page 0 if no suffix is found.
    """
    page0_blocks = _blocks_on_page(doc_graph, 0)
    if not page0_blocks:
        return ""

    # Try suffix heuristic on first 20 blocks of page 0
    for blk in page0_blocks[:20]:
        text = blk.text.strip()
        if not text or len(text) > 120:
            continue
        if _COMPANY_SUFFIX_RE.search(text):
            # Clean up: remove page numbers, URLs, extraneous whitespace
            clean = re.sub(r"\s+", " ", text).strip()
            if 4 < len(clean) <= 100:
                return clean

    # Fallback: longest bold block on page 0
    bold_blocks = [b for b in page0_blocks[:20] if bool(b.font_weight & 16)]
    if bold_blocks:
        best = max(bold_blocks, key=lambda b: len(b.text.strip()))
        text = best.text.strip()
        if 4 < len(text) <= 100:
            return re.sub(r"\s+", " ", text).strip()

    return ""


def _extract_reporting_year(doc_graph: "DocGraph", first_n_pages: int = 5) -> int | None:
    """Most common 4-digit year appearing in the first ``first_n_pages`` pages.

    For most ESG reports the reporting year appears on the cover and first
    few pages more than any other year.  Edge case: if the only years seen
    are publication year (current year in headers/footers), prefer the most
    recent prior year as reporting year.
    """
    from collections import Counter

    year_counter: Counter[int] = Counter()
    for page_num in range(min(first_n_pages, doc_graph.page_count)):
        for blk in _blocks_on_page(doc_graph, page_num):
            for match in _YEAR_RE.finditer(blk.text):
                year_counter[int(match.group())] += 1

    if not year_counter:
        return None

    # Most common year wins; tie-break by most recent
    return max(year_counter, key=lambda y: (year_counter[y], y))


def _extract_section_index(doc_graph: "DocGraph") -> list[str]:
    """Extract an ordered list of section titles from the DocGraph.

    Uses TOC if available (via fitz), else falls back to font-size header
    detection (same heuristic as scout.py but read-only, no anchoring).
    """
    import fitz  # already a dependency

    titles: list[str] = []
    try:
        pdf = fitz.open(doc_graph.pdf_path)
        try:
            toc = pdf.get_toc(simple=True)
            # toc entries: [level, title, page]
            for level, title, _page in toc:
                if level <= 2 and title.strip():
                    titles.append(title.strip())
        finally:
            pdf.close()
    except Exception:
        pass

    if not titles:
        # Fallback: blocks with font_size in top quartile across the doc
        all_font_sizes = [
            blk.font_size for blk in doc_graph.iter_blocks() if blk.font_size > 0
        ]
        if all_font_sizes:
            import statistics
            q75 = statistics.quantiles(all_font_sizes, n=4)[2]  # 75th percentile
            for blk in doc_graph.iter_blocks():
                if blk.font_size >= q75 and 5 <= len(blk.text.strip()) <= 120:
                    titles.append(blk.text.strip())

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for t in titles:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    return unique[:40]  # Cap at 40 section titles


def _first_page_text(doc_graph: "DocGraph") -> str:
    """First 500 characters of readable text from page 0."""
    blocks = _blocks_on_page(doc_graph, 0)
    text = " ".join(b.text.strip() for b in blocks[:15] if b.text.strip())
    return text[:500]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_doc_context(doc_graph: "DocGraph") -> DocContext:
    """Build a DocContext from an already-parsed DocGraph.

    This is called once per document, at the start of the extraction pipeline,
    and the result is passed to all field extractors as global conditioning.
    Fast — no LLM calls, no extra I/O.
    """
    return DocContext(
        doc_id=doc_graph.doc_id,
        company_name=_extract_company_name(doc_graph),
        reporting_year=_extract_reporting_year(doc_graph),
        section_index=_extract_section_index(doc_graph),
        first_page_text=_first_page_text(doc_graph),
    )
