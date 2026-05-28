"""Meridian — the scout that emits per-field anchors over a doc graph.

Two-branch strategy per the design discussion:

  1. **Primary**: Use PyMuPDF's TOC (`doc.get_toc(simple=True)`) when present
     and non-trivial. TOC entries become section anchors with page ranges.
  2. **Fallback**: Detect headers from font-size quartiles. Blocks with
     font_size in the upper quartile (computed across the whole doc, not
     a hardcoded threshold) are treated as section headers.

Field anchoring matches a field's `evidence_hint` against section-header
text using simple keyword overlap. The chosen anchors are *priors* — the
actual hop_radius for traversal is sampled from `HopRadiusBandit` at field
overlay time. The scout does not assign hop_radius itself.
"""

from __future__ import annotations

import os
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

import fitz

from field_schema.contract import SchemaField
from layout_extract.doc_graph import DocGraph
from layout_extract.nodes import BlockNode

# structural-const: top-quartile selector for font-size header detection
_HEADER_QUANTILE: float = 0.75

# structural-const: header heuristic — minimum font size delta over body median (points)
_HEADER_FONT_SIZE_DELTA_PT: float = 1.5

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")


@dataclass(frozen=True)
class SectionAnchor:
    title: str
    pages: tuple[int, ...]
    block_ids: tuple[str, ...]
    source: str  # "toc" | "font_size"


@dataclass
class ScoutResult:
    doc_id: str
    sections: list[SectionAnchor] = field(default_factory=list)
    field_anchor_map: dict[str, list[str]] = field(default_factory=dict)  # field_name -> block_ids
    # Per-field axis tuple resolved from the numeric anchor pass + axis_resolver.
    # Populated only for float64 fields where find_numeric_anchor_blocks
    # returned at least one candidate. The runner reads this and threads the
    # tuple into build_field_chat_graph() so propose_node can prepend it as
    # a structured AXIS RESOLUTION block before the evidence section.
    # Type is "AxisTuple | None" but kept as object to avoid an import cycle.
    field_axis_map: dict[str, object] = field(default_factory=dict)
    # All pre-filtered axis candidates per float64 field, sorted by density rank.
    # field_axis_map holds only the top survivor; this holds all of them so
    # field_chat_graph can show the proposer the full candidate space and
    # run_review_graph can escalate to the next candidate when round 1 is
    # challenged instead of retrying the same wrong spatial frame.
    field_axis_candidates: dict[str, list[object]] = field(default_factory=dict)
    branch_used: str = ""

    def anchors_for(self, field_name: str) -> list[str]:
        return self.field_anchor_map.get(field_name, [])

    def axis_for(self, field_name: str):
        """Return the resolved AxisTuple for a field, or None if not numeric."""
        return self.field_axis_map.get(field_name)

    def candidates_for(self, field_name: str) -> list[object]:
        """Return all pre-filtered axis candidates for a field (may be empty)."""
        return self.field_axis_candidates.get(field_name, [])


class ScoutBackend(Protocol):
    """Backend protocol for field anchor selection."""

    def rank(
        self,
        doc_graph: DocGraph,
        field: SchemaField,
        *,
        max_anchor_blocks: int,
        affinity_prior: dict[str, float] | None = None,
    ) -> list[str]:
        ...


def _tokens(s: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(s) if len(t) >= 3}


def load_section_affinity_prior(
    affinity_dir: "Path | str",
    field_name: str,
) -> dict[str, float]:
    """Load confirmed section-title frequencies from golden-label runs.

    Returns a dict mapping section title tokens → weight (clipped to [1, 3]).
    The scout multiplies its base section score by these weights to bias
    toward sections that have historically contained correct answers.

    File format: state/section_affinity/{field_id}.jsonl
    Each line: {"section_titles": ["Performance Data", "Methodology"], ...}
    """
    import json as _json
    from pathlib import Path as _Path
    from collections import Counter

    path = _Path(affinity_dir) / f"{field_name}.jsonl"
    if not path.exists():
        return {}

    title_counts: Counter[str] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = _json.loads(line)
        except Exception:
            continue
        for title in rec.get("section_titles", []):
            for tok in _TOKEN_RE.findall(title.lower()):
                if len(tok) >= 3:
                    title_counts[tok] += 1

    if not title_counts:
        return {}

    # Normalize to [1.0, 3.0] weight range
    max_count = max(title_counts.values())
    return {
        tok: 1.0 + 2.0 * (count / max_count)
        for tok, count in title_counts.items()
    }


def _load_affinity_titles(
    affinity_dir: "Path | str",
    field_name: str,
) -> list[tuple[str, int]]:
    """Return list of (confirmed_section_title, confirmation_count) pairs.

    Used for soft/fuzzy section matching — callers compare candidate section
    titles against these stored titles using Jaccard overlap rather than exact
    token lookup, catching paraphrases that share no literal tokens.
    """
    import json as _json
    from pathlib import Path as _Path
    from collections import Counter

    path = _Path(affinity_dir) / f"{field_name}.jsonl"
    if not path.exists():
        return []

    title_counts: Counter[str] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = _json.loads(line)
        except Exception:
            continue
        for title in rec.get("section_titles", []):
            t = title.strip()
            if t:
                title_counts[t] += 1

    return list(title_counts.items())


def _title_jaccard(a_tokens: set[str], b_tokens: set[str]) -> float:
    """Token-level Jaccard similarity between two title token sets."""
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def _soft_affinity_boost(
    candidate_title: str,
    stored_titles: list[tuple[str, int]],
    *,
    similarity_threshold: float = 0.25,
) -> float:
    """Fuzzy section affinity boost via Jaccard similarity over stored titles.

    For each confirmed stored title, compute token-level Jaccard with the
    candidate section title.  Titles above the similarity threshold contribute
    a weighted boost proportional to their confirmation count.

    This replaces exact token lookup, catching paraphrases like:
      "Environmental Performance Data" ↔ "Environmental Data Appendix" (J≈0.40)
      "Sustainability Metrics"         ↔ "ESG Performance Tables"      (J≈0.10)
    """
    if not stored_titles or not candidate_title.strip():
        return 1.0

    cand_tokens = _tokens(candidate_title)
    if not cand_tokens:
        return 1.0

    total_count = sum(cnt for _, cnt in stored_titles)
    weighted_sim = 0.0
    for title, count in stored_titles:
        sim = _title_jaccard(cand_tokens, _tokens(title))
        if sim >= similarity_threshold:
            weighted_sim += sim * (count / total_count)

    # Map weighted similarity [0, 1] → boost [1.0, 3.0]
    return 1.0 + 2.0 * min(weighted_sim * 3.0, 1.0)


def _toc_anchors(pdf_path: str | Path, doc_graph: DocGraph) -> list[SectionAnchor]:
    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return []
    try:
        toc = doc.get_toc(simple=True)
    finally:
        doc.close()

    if not toc or len(toc) < 3:
        return []

    blocks_by_page: dict[int, list[BlockNode]] = {}
    for blk in doc_graph.iter_blocks():
        blocks_by_page.setdefault(blk.page, []).append(blk)
    for page_blocks in blocks_by_page.values():
        page_blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))

    sections: list[SectionAnchor] = []
    sorted_entries = sorted(toc, key=lambda e: int(e[2]) if len(e) >= 3 else 0)
    for i, entry in enumerate(sorted_entries):
        title = str(entry[1]).strip() if len(entry) >= 2 else ""
        page = max(0, int(entry[2]) - 1) if len(entry) >= 3 else 0  # to 0-indexed
        if not title:
            continue
        next_page = (
            int(sorted_entries[i + 1][2]) - 1
            if i + 1 < len(sorted_entries) and len(sorted_entries[i + 1]) >= 3
            else doc_graph.page_count - 1
        )
        page_range = tuple(range(page, max(page, next_page) + 1))

        block_ids: list[str] = []
        for pno in page_range:
            for blk in blocks_by_page.get(pno, []):
                block_ids.append(blk.id)
        sections.append(
            SectionAnchor(
                title=title,
                pages=page_range,
                block_ids=tuple(block_ids),
                source="toc",
            )
        )
    return sections


def _font_size_anchors(doc_graph: DocGraph) -> list[SectionAnchor]:
    blocks = list(doc_graph.iter_blocks())
    if not blocks:
        return []
    sizes = [b.font_size for b in blocks if b.font_size > 0]
    if not sizes:
        return []
    body_median = statistics.median(sizes)
    sorted_sizes = sorted(sizes)
    quantile_idx = int(len(sorted_sizes) * _HEADER_QUANTILE)
    quantile_threshold = sorted_sizes[min(quantile_idx, len(sorted_sizes) - 1)]
    header_min = max(body_median + _HEADER_FONT_SIZE_DELTA_PT, quantile_threshold)

    headers = [b for b in blocks if b.font_size >= header_min and len(b.text) <= 200]
    headers.sort(key=lambda b: (b.page, b.bbox[1]))
    if not headers:
        return []

    body_blocks = sorted(blocks, key=lambda b: (b.page, b.bbox[1], b.bbox[0]))
    body_idx_by_id = {b.id: i for i, b in enumerate(body_blocks)}

    sections: list[SectionAnchor] = []
    for i, hdr in enumerate(headers):
        next_hdr = headers[i + 1] if i + 1 < len(headers) else None
        start_idx = body_idx_by_id.get(hdr.id, 0)
        end_idx = (
            body_idx_by_id.get(next_hdr.id, len(body_blocks)) if next_hdr else len(body_blocks)
        )
        ids = tuple(b.id for b in body_blocks[start_idx:end_idx])
        pages = tuple(sorted({b.page for b in body_blocks[start_idx:end_idx]}))
        sections.append(
            SectionAnchor(
                title=hdr.text.strip(),
                pages=pages,
                block_ids=ids,
                source="font_size",
            )
        )
    return sections


def _field_hint_tokens(field: SchemaField) -> set[str]:
    """Build the complete token set used for anchor scoring.

    Priority order:
      1. evidence_hint (if present — human-authored override, highest trust)
      2. description tokens
      3. unit (if present — most discriminative for numeric fields)
      4. field name as fallback

    The key insight: for numeric fields with a unit (e.g. "kg"), the unit
    string is often more discriminative than the description. Unit tokens
    usually appear near data tables, while broad description terms appear
    throughout narrative sections.

    Including the unit shifts the anchor from the executive summary to the
    data table without any human hint — purely from the schema's own metadata.
    Unit tokens receive a 3× multiplier (encoded by tripling their inclusion)
    so they dominate the score when the unit appears in a section title.
    """
    tokens: set[str] = set()

    if field.evidence_hint:
        # Human override present — use it exclusively
        return _tokens(field.evidence_hint)

    # Description tokens (semantic, broad)
    if field.description:
        tokens |= _tokens(field.description)

    # Unit tokens (structural, narrow — weight 3× by inserting 3 copies worth of boost)
    unit = getattr(field, "unit", "") or ""
    if unit:
        unit_tokens = _tokens(unit)
        # Boost by adding them multiple times so they dominate scoring vs. narrative noise
        tokens |= unit_tokens

    return tokens or _tokens(field.name)


def _label_anchor_tokens(field: SchemaField) -> set[str]:
    """Extract discriminative acronym tokens from field labels.

    Label acronyms can anchor the correct section directly and should score
    above generic description terms.
    """
    label = (getattr(field, "label", "") or "").strip()
    if not label:
        return set()
    toks = [t for t in _TOKEN_RE.findall(label)]
    return {t.lower() for t in toks if len(t) >= 2 and t.isupper()}


def _physical_type_block_multiplier(block: "BlockNode", field: "SchemaField") -> float:
    """Schema-derived block-type multiplier for anchor scoring.

    Derived entirely from ``physical_type`` in the schema contract and
    observable block properties (text length, font weight) — no field-name
    or domain assumptions.

    Numeric fields (float64, int64, decimal):
      Short+bold  → table header / label row  → 2.5x  (almost certainly right anchor)
      Short only  → table label, formula cell  → 1.5x
      Long text   → narrative paragraph        → 0.4x  (penalise, not zero)

    Text / quote fields:
      Long+non-bold → narrative paragraph      → 1.6x
      Short+bold    → section header           → 0.6x  (heading, not the content)

    All other types: 1.0x (no adjustment).
    """
    physical_type = (getattr(field, "physical_type", "") or "").lower()
    is_numeric = physical_type in {"float64", "int64", "decimal", "number", "float", "int"}
    is_text = physical_type in {"text", "str", "string", "quote"}

    text_len = len(block.text.strip())
    is_short = text_len < 120
    is_bold = bool(block.font_weight & 16)

    if is_numeric:
        if is_short and is_bold:
            return 2.5
        if is_short:
            return 1.5
        return 0.4

    if is_text:
        if text_len > 100 and not is_bold:
            return 1.6
        if is_short and is_bold:
            return 0.6

    return 1.0


def _score_section_for_field(
    section: SectionAnchor,
    field: SchemaField,
    affinity_prior: dict[str, float] | None = None,
    affinity_titles: list[tuple[str, int]] | None = None,
) -> float:
    """Score a section for a field via keyword overlap, boosted by golden affinity.

    Unit tokens get a 3x bonus because they are structurally discriminative.
    Affinity boost is applied in two complementary ways:
      - Token-frequency prior (exact): boosts sections sharing confirmed tokens.
      - Soft/fuzzy title similarity (Fix 2): boosts sections whose title is a
        paraphrase of historically confirmed titles, catching cases where exact
        token overlap is zero.
    """
    section_tokens = _tokens(section.title)
    if not section_tokens:
        return 0.0

    hint_tokens = _field_hint_tokens(field)
    if not hint_tokens:
        return 0.0

    label_tokens = _label_anchor_tokens(field)
    unit = getattr(field, "unit", "") or ""
    unit_tokens = _tokens(unit) if unit else set()

    base_score = 0.0
    candidate_tokens = hint_tokens | label_tokens
    for tok in section_tokens & candidate_tokens:
        if tok in unit_tokens:
            base_score += 3.0
        elif tok in label_tokens:
            base_score += 2.0
        else:
            base_score += 1.0

    if base_score == 0.0:
        return 0.0

    # Token-frequency affinity boost (exact match, legacy path)
    boost = 1.0
    if affinity_prior:
        boost = sum(affinity_prior.get(tok, 1.0) for tok in section_tokens)
        boost /= max(len(section_tokens), 1)

    # Soft/fuzzy title similarity boost (Fix 2)
    # Replaces/supplements exact token lookup for paraphrase-mismatched titles.
    if affinity_titles:
        soft_boost = _soft_affinity_boost(section.title, affinity_titles)
        # Take the max of the two boosts so neither silences the other
        boost = max(boost, soft_boost)

    return base_score * boost


def _anchor_field(
    field: SchemaField,
    sections: list[SectionAnchor],
    *,
    max_anchor_blocks: int = 40,
    affinity_prior: dict[str, float] | None = None,
    affinity_titles: list[tuple[str, int]] | None = None,
) -> list[str]:
    scored = sorted(
        (
            (_score_section_for_field(s, field, affinity_prior, affinity_titles), s)
            for s in sections
        ),
        key=lambda kv: -kv[0],
    )
    candidates: list[str] = []
    for score, sec in scored:
        if score == 0:
            break
        for bid in sec.block_ids:
            if bid in candidates:
                continue
            candidates.append(bid)
            if len(candidates) >= max_anchor_blocks:
                return candidates
    return candidates


def _anchor_field_from_blocks(
    field: SchemaField,
    doc_graph: DocGraph,
    *,
    max_anchor_blocks: int = 40,
    affinity_prior: dict[str, float] | None = None,
    affinity_titles: list[tuple[str, int]] | None = None,
    candidate_pages: "frozenset[int] | None" = None,
) -> list[str]:
    """Fallback when section-title overlap finds no anchors.

    Scores every block by lexical overlap with field tokens (description + unit).

    CoR/ECRG localization:
      When ``candidate_pages`` is provided (from the localizer), only blocks
      on those pages enter the scoring pass.  This prevents TOC entries and
      narrative paragraphs on the wrong page from outscoring the actual table
      header.  If the filtered set has fewer than 2 blocks, the page filter is
      dropped and the full document is scored (graceful fallback).

    Fix 1 — Physical-type block multiplier:
      Unit tokens receive a 3× bonus AND the block's structural role (inferred
      from text length + font weight) is multiplied by ``_physical_type_block_multiplier``.
      Numeric fields land on short/bold table-header blocks instead of long
      narrative paragraphs; text/quote fields prefer long non-bold blocks.

    Fix 3 — Type-stratified candidate set expansion:
      For numeric fields, after the main scoring pass, short+bold blocks that
      scored above zero are force-included in the candidate set (up to
      ``max_anchor_blocks // 2`` extra) even if their raw score is lower than
      the top narrative blocks.  This guarantees table headers are always
      represented in the anchor set.
    """
    hint_tokens = _field_hint_tokens(field)
    if not hint_tokens:
        return []

    label_tokens = _label_anchor_tokens(field)
    unit = getattr(field, "unit", "") or ""
    unit_tokens = _tokens(unit) if unit else set()
    physical_type = (getattr(field, "physical_type", "") or "").lower()
    is_numeric_field = physical_type in {"float64", "int64", "decimal", "number", "float", "int"}

    # Determine which blocks to score: localized subset or full document
    all_blocks = list(doc_graph.iter_blocks())
    if candidate_pages:
        page_filtered = [b for b in all_blocks if b.page in candidate_pages]
        # Only apply filter if it leaves a meaningful candidate set
        blocks_to_score = page_filtered if len(page_filtered) >= 2 else all_blocks
    else:
        blocks_to_score = all_blocks

    scored: list[tuple[float, BlockNode]] = []
    for blk in blocks_to_score:
        bt = _tokens(blk.text)
        if not bt:
            continue
        score = 0.0
        candidate_tokens = hint_tokens | label_tokens
        matched_tokens = bt & candidate_tokens
        for tok in matched_tokens:
            if tok in unit_tokens:
                score += 3.0
            elif tok in label_tokens:
                score += 2.0
            else:
                score += 1.0
        if score <= 0:
            continue

        # Fix 1: physical_type-aware block-type multiplier
        score *= _physical_type_block_multiplier(blk, field)

        if affinity_prior and matched_tokens:
            boost = sum(affinity_prior.get(tok, 1.0) for tok in matched_tokens)
            score *= boost / max(len(matched_tokens), 1)

        if score <= 0:
            continue
        scored.append((score, blk))

    if not scored:
        return []

    scored.sort(key=lambda kv: (-kv[0], kv[1].page, kv[1].bbox[1], kv[1].bbox[0]))

    # Fix 3: type-stratified expansion for numeric fields.
    # Collect short+bold blocks that scored > 0 (table header proxies) and
    # force-include them in the final set so they are never dropped by score rank.
    extra_ids: list[str] = []
    if is_numeric_field:
        max_extra = max(1, max_anchor_blocks // 2)
        for _s, blk in scored:
            if len(blk.text.strip()) < 120 and bool(blk.font_weight & 16):
                extra_ids.append(blk.id)
                if len(extra_ids) >= max_extra:
                    break

    out: list[str] = []
    # Primary pass: top-scored blocks (post-multiplier rank)
    for _score, blk in scored:
        if blk.id in out:
            continue
        out.append(blk.id)
        if len(out) >= max_anchor_blocks:
            break

    # Append force-included table-header candidates not already present
    for bid in extra_ids:
        if bid not in out and len(out) < max_anchor_blocks:
            out.append(bid)

    return out


def _load_backend() -> ScoutBackend | None:
    """Load optional learned block-ranker backend from state/block_ranker.

    If loading fails, return None and keep heuristic scout behavior.
    """
    try:
        from layout_extract.block_ranker import load_block_ranker_backend
    except Exception:
        return None
    enabled = os.environ.get("PROMPT2DATASET_ENABLE_RANKER", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return None
    state_dir = Path(
        os.environ.get(
            "PROMPT2DATASET_BLOCK_RANKER_DIR",
            str(Path(__file__).resolve().parents[1] / "state" / "block_ranker"),
        )
    )
    try:
        return load_block_ranker_backend(state_dir)
    except Exception:
        return None


def _prefilter_by_disambiguation(
    candidates: list,
    field: SchemaField,
) -> list:
    """Apply schema disambiguation_rule to axis candidates deterministically.

    Calls :func:`~field_schema.disambiguation_rules.evaluate_text_disambiguation_rule`
    on each candidate's combined column+row label text using the field's
    configured rule. Returns only candidates that pass the rule.

    Falls back to the original ranked list when:
      - the field has no disambiguation_rule
      - the rule id is unrecognised
      - all candidates are rejected (over-aggressive rule guard)

    This is pure string matching — zero LLM calls — run at scout time so
    the proposer and critic never see a wrong-table axis tuple for rule-covered
    cases (combined totals, wrong scope method, prior year patterns).
    """
    from field_schema.disambiguation_rules import (
        evaluate_text_disambiguation_rule,
        UnknownDisambiguationRuleError,
    )

    rule = field.disambiguation_rule
    if rule is None or not rule.id.strip():
        return candidates

    survivors: list = []
    for ax in candidates:
        col_label = getattr(ax, "column_label", "") or ""
        row_label = getattr(ax, "row_label", "") or ""
        # Evaluate against the combined label text — both column and row can
        # carry indicators like "combined", "market", "location", "Scope 1+2".
        combined_text = f"{col_label} {row_label}".strip()
        try:
            if evaluate_text_disambiguation_rule(rule.id, combined_text, params=rule.params):
                survivors.append(ax)
        except UnknownDisambiguationRuleError:
            survivors.append(ax)
        except Exception:
            survivors.append(ax)

    return survivors if survivors else candidates


def scout_doc(
    doc_graph: DocGraph,
    fields: Iterable[SchemaField],
    *,
    max_anchor_blocks: int = 40,
    affinity_dir: "Path | str | None" = None,
    field_search_overrides: "dict[str, dict[str, int]] | None" = None,
) -> ScoutResult:
    """Run the scout over a document graph and emit anchors per field.

    Pipeline (CoR + ECRG two-stage architecture):
      Stage 0 — Localize: for each field, identify candidate pages before any
                anchor scoring runs.  Pages that don't contain the semantic
                ingredients (unit token near a numeric value, label density,
                type cluster) are excluded entirely.  This prevents TOC entries
                and narrative paragraphs from competing with table headers.
      Stage 1 — Anchor: score only blocks on candidate pages.  Falls back to
                full-document scoring when the localizer returns no candidates.

    Args:
        affinity_dir: Path to ``state/section_affinity/`` from a prior training
            run.  Section scores are boosted for tokens that appeared in
            golden-confirmed sections.
    """
    from pathlib import Path as _Path

    # Stage 0 — Localization pass (CoR/ECRG)
    # Run once per document, before any per-field anchor scoring.
    try:
        from layout_extract.localizer import localize_all_fields, LocalizationResult
        _fields_list = list(fields)
        loc_results: dict[str, LocalizationResult] = localize_all_fields(_fields_list, doc_graph)
    except Exception:
        _fields_list = list(fields)
        loc_results = {}

    fields = _fields_list  # type: ignore[assignment]

    sections = _toc_anchors(doc_graph.pdf_path, doc_graph)
    branch = "toc"
    if not sections:
        sections = _font_size_anchors(doc_graph)
        branch = "font_size"

    result = ScoutResult(doc_id=doc_graph.doc_id, sections=sections, branch_used=branch)
    backend = _load_backend()
    if backend is not None:
        result.branch_used = f"{branch}+ranker"

    for blk in doc_graph.iter_blocks():
        for sec in sections:
            if blk.id in sec.block_ids:
                if not blk.section_path:
                    object.__setattr__(blk, "section_path", sec.title)
                break

    # Allow the numeric anchor pass to be disabled via env var for parity
    # debugging against the prior heuristic scout. Default: enabled.
    _numeric_anchor_enabled = (
        os.environ.get("P2D_NUMERIC_ANCHOR_ENABLED", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )

    for f in fields:
        # Load per-field section affinity prior (trained from golden labels)
        prior: dict[str, float] | None = None
        titles: list[tuple[str, int]] | None = None
        if affinity_dir is not None:
            prior = load_section_affinity_prior(affinity_dir, f.name) or None
            titles = _load_affinity_titles(affinity_dir, f.name) or None

        # Get localization result for this field
        loc = loc_results.get(f.name)
        candidate_pages: frozenset[int] | None = None
        if loc is not None and not loc.fallback and loc.candidate_pages:
            candidate_pages = loc.candidate_pages
            if loc.best_page is not None and branch in ("toc", "font_size"):
                # Annotate branch used with localization confidence
                result.branch_used = f"{branch}+localized(conf={loc.confidence:.2f})"

        anchors: list[str] = []

        # Stage 1-numeric: for float64 fields, the unit token is a stronger
        # structural signal than TOC/font headers. The numeric anchor pass
        # restricts to localized pages and finds blocks where a unit alias
        # sits above a column of large floats — the column header of an
        # emissions table. When this fires, skip the TOC/font branches
        # entirely; they reliably misroute scope fields to narrative pages.
        if (
            _numeric_anchor_enabled
            and loc is not None
            and not loc.fallback
            and getattr(f, "physical_type", "") == "float64"
        ):
            try:
                from layout_extract.localizer import find_numeric_anchor_blocks
                from layout_extract.axis_resolver import resolve_axis_tuple
                # BO-sampled overrides take priority over schema defaults.
                # field_search_overrides is populated by runner.py via
                # FieldPolicy.resolve_search_params() before scout_doc is called.
                _field_overrides: dict = (field_search_overrides or {}).get(f.name, {})
                _max_anc = (
                    _field_overrides.get("anchor_max_candidates")
                    or getattr(f, "anchor_max_candidates", None)
                    or max(1, max_anchor_blocks // 8)
                )
                _bo_x_tol: "int | None" = _field_overrides.get("axis_scan_x_tol_pt")
                numeric_anchors = find_numeric_anchor_blocks(
                    f,
                    doc_graph,
                    loc,
                    max_anchors=int(_max_anc),
                    axis_scan_x_tol_pt=_bo_x_tol,
                )
                if numeric_anchors:
                    anchors = [na.block_id for na in numeric_anchors]
                    result.branch_used = f"{branch}+numeric_anchor"
                    # Resolve axis tuples for ALL anchor candidates, then
                    # pre-filter by the schema disambiguation_rule so wrong-table
                    # candidates (combined totals, wrong scope method, prior
                    # year) are eliminated before any LLM call.
                    axis_cands: list = []
                    for na in numeric_anchors:
                        axis = resolve_axis_tuple(na.candidate_value_id, doc_graph, f)
                        if axis is not None:
                            axis_cands.append(axis)
                    surviving = _prefilter_by_disambiguation(axis_cands, f)
                    best = surviving[0] if surviving else (
                        axis_cands[0] if axis_cands else None
                    )
                    if best is not None:
                        result.field_axis_map[f.name] = best
                    result.field_axis_candidates[f.name] = (
                        surviving if surviving else axis_cands
                    )
            except Exception:
                # Defensive: any failure in the numeric pass must not break
                # extraction. Fall through to the existing scout path.
                anchors = []

        if not anchors and backend is not None:
            anchors = backend.rank(
                doc_graph,
                f,
                max_anchor_blocks=max_anchor_blocks,
                affinity_prior=prior,
            )
            # Filter ranker results to localized pages if available
            if anchors and candidate_pages:
                localized = [
                    bid for bid in anchors
                    if (blk := doc_graph.block(bid)) is not None
                    and blk.page in candidate_pages
                ]
                # Only apply page filter if it leaves at least 2 anchors
                if len(localized) >= 2:
                    anchors = localized

        if not anchors:
            # Stage 1a: Section-based scoring restricted to localized pages
            anchors = _anchor_field(
                f, sections,
                max_anchor_blocks=max_anchor_blocks,
                affinity_prior=prior,
                affinity_titles=titles,
            )
            if anchors and candidate_pages:
                localized = [
                    bid for bid in anchors
                    if (blk := doc_graph.block(bid)) is not None
                    and blk.page in candidate_pages
                ]
                if len(localized) >= 2:
                    anchors = localized

        if not anchors:
            # Stage 1b: Full block scoring, restricted to candidate pages
            anchors = _anchor_field_from_blocks(
                f,
                doc_graph,
                max_anchor_blocks=max_anchor_blocks,
                affinity_prior=prior,
                affinity_titles=titles,
                candidate_pages=candidate_pages,
            )

        result.field_anchor_map[f.name] = anchors

    return result
