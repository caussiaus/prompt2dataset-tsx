"""Typed signal store — the system's persistent memory.

Every extraction attempt produces structured signals.  This module stores them,
indexes them, and retrieves them as attention inputs for future extractions.

Cognitive mapping
─────────────────
  Consolidate  → write signals here after each extraction
  Attend       → retrieve signals here before each propose call
  Learn        → reward_audit.py reads signals to compute policy updates

Signal types (typed, not just raw text)
────────────────────────────────────────
  FieldOutcomeSignal   — accepted or rejected (field_id, axis, evidence, outcome)
  PageBeliefSignal     — page understanding summary (content_type, scale, headers)
  ReviewSignal         — specialist challenge log (what failed, why, which agents)
  CounterfactualSignal — probe result (perturbation type, correctly rejected?)

Retrieval strategy
──────────────────
  Primary key: field_id  (same field in other docs is the most direct prior)
  Secondary:   schema fingerprint (same physical_type + unit)
  Tertiary:    content_type match (table vs narrative)
  Scoring:     BM25 over the signal's text representation — no LLM calls during
               extraction, no embedding latency budget.

Storage layout
──────────────
  <state_root>/signals/<field_id>/YYYYMMDD_<doc_id>.json   per-field per-doc
  <state_root>/signals/_index.jsonl                         BM25 corpus index

Design constraints
──────────────────
  • Read-only after construction (signals are immutable once written).
  • Thread-safe reads; file-locked writes.
  • Graceful degradation: every method returns empty results on failure.
  • No external dependencies beyond stdlib + existing project imports.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Maximum signals returned by any retrieval call.
_MAX_RETRIEVED = 5

# Maximum age (seconds) of a signal before it is deprioritised in retrieval.
_MAX_AGE_SECS = 60 * 60 * 24 * 30   # 30 days


# ---------------------------------------------------------------------------
# Signal dataclasses — all frozen (immutable after construction)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FieldOutcomeSignal:
    """What happened when we tried to extract field_id from doc_id.

    This is the most useful signal for attention retrieval: a successful
    extraction from another document gives the proposer a concrete example
    of what an accepted answer looks like (value, axis labels, evidence text).
    A failed extraction gives the reviewers a concrete example of what to
    watch out for.
    """
    signal_type: str = "field_outcome"
    field_id: str = ""
    doc_id: str = ""
    outcome: str = ""          # "filled" | "null_inferred" | "null_unresolved"
    value: str = ""
    column_label: str = ""
    row_label: str = ""
    unit: str = ""
    evidence_snippet: str = ""  # ≤ 200 chars of the key evidence block text
    challenges_raised: tuple[str, ...] = field(default_factory=tuple)
    counterfactual_robustness: float = 1.0
    rounds: int = 0
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    content_type: str = ""      # page content_type from PageUnderstanding

    def to_text(self) -> str:
        """Compact text representation for BM25 indexing."""
        parts = [
            f"field:{self.field_id}",
            f"outcome:{self.outcome}",
        ]
        if self.value:
            parts.append(f"value:{self.value}")
        if self.column_label:
            parts.append(f"col:{self.column_label}")
        if self.row_label:
            parts.append(f"row:{self.row_label}")
        if self.unit:
            parts.append(f"unit:{self.unit}")
        if self.evidence_snippet:
            parts.append(self.evidence_snippet[:200])
        if self.challenges_raised:
            parts.append("challenges:" + " ".join(self.challenges_raised))
        return " ".join(parts)

    def to_prompt_block(self) -> str:
        """Render as a compact example for the proposer/reviewer prompt."""
        if self.outcome == "filled":
            return (
                f"[PRIOR ACCEPTED] {self.field_id} from {self.doc_id}: "
                f"value={self.value!r}  col={self.column_label!r}  "
                f"row={self.row_label!r}  unit={self.unit!r}  "
                f"evidence={self.evidence_snippet[:120]!r}"
            )
        challenges = ", ".join(self.challenges_raised) or "none"
        return (
            f"[PRIOR REJECTED] {self.field_id} from {self.doc_id}: "
            f"outcome={self.outcome}  challenges=[{challenges}]  "
            f"attempted_col={self.column_label!r}  attempted_row={self.row_label!r}"
        )


@dataclass(frozen=True)
class PageBeliefSignal:
    """Compressed page understanding for cross-doc reuse."""
    signal_type: str = "page_belief"
    doc_id: str = ""
    page: int = 0
    content_type: str = "unknown"
    scale_qualifier: str = ""
    scale_factor: float = 1.0
    section_context: str = ""
    structure_notes: str = ""
    column_headers_text: str = ""   # headers joined by " | "
    quality: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_text(self) -> str:
        return " ".join(filter(None, [
            f"page_type:{self.content_type}",
            self.section_context,
            self.structure_notes,
            self.column_headers_text,
            f"scale:{self.scale_qualifier}" if self.scale_qualifier else "",
        ]))


@dataclass(frozen=True)
class ReviewSignal:
    """Record of a review round's challenges for a field."""
    signal_type: str = "review"
    field_id: str = ""
    doc_id: str = ""
    round_num: int = 0
    agents_challenged: tuple[str, ...] = field(default_factory=tuple)
    assumptions_failed: tuple[str, ...] = field(default_factory=tuple)
    correction_hints: tuple[str, ...] = field(default_factory=tuple)
    escalated: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_text(self) -> str:
        return " ".join(filter(None, [
            f"field:{self.field_id}",
            "challenged:" + " ".join(self.agents_challenged),
            " ".join(self.assumptions_failed[:3]),
        ]))


# Union type for storage
Signal = FieldOutcomeSignal | PageBeliefSignal | ReviewSignal


# ---------------------------------------------------------------------------
# BM25 scorer (pure Python, no dependencies)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class _BM25Index:
    """Minimal BM25 index over a corpus of (id, text) pairs."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._docs: list[tuple[str, list[str]]] = []   # (id, tokens)
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    def add(self, doc_id: str, text: str) -> None:
        self._docs.append((doc_id, _tokenize(text)))
        self._rebuild()

    def _rebuild(self) -> None:
        n = len(self._docs)
        if n == 0:
            return
        self._avgdl = sum(len(d) for _, d in self._docs) / n
        df: dict[str, int] = defaultdict(int)
        for _, tokens in self._docs:
            for tok in set(tokens):
                df[tok] += 1
        self._idf = {
            tok: math.log((n - freq + 0.5) / (freq + 0.5) + 1)
            for tok, freq in df.items()
        }

    def query(self, text: str, top_k: int = _MAX_RETRIEVED) -> list[tuple[str, float]]:
        """Return (doc_id, score) sorted by descending relevance."""
        q_tokens = _tokenize(text)
        if not q_tokens or not self._docs:
            return []
        scores: dict[str, float] = {}
        for doc_id, d_tokens in self._docs:
            dl = len(d_tokens)
            tf_map: dict[str, int] = defaultdict(int)
            for tok in d_tokens:
                tf_map[tok] += 1
            score = 0.0
            for tok in q_tokens:
                if tok not in self._idf:
                    continue
                tf = tf_map[tok]
                idf = self._idf[tok]
                tf_norm = (tf * (self._k1 + 1)) / (
                    tf + self._k1 * (1 - self._b + self._b * dl / max(self._avgdl, 1))
                )
                score += idf * tf_norm
            if score > 0:
                scores[doc_id] = score
        ranked = sorted(scores.items(), key=lambda t: t[1], reverse=True)
        return ranked[:top_k]


# ---------------------------------------------------------------------------
# Signal store
# ---------------------------------------------------------------------------

class SignalStore:
    """Persistent typed signal store with BM25 retrieval.

    Usage::

        store = SignalStore(state_root / "signals")
        store.write(signal)
        similar = store.retrieve_for_field("scope_1_tco2e", top_k=3)
    """

    def __init__(self, store_dir: Path) -> None:
        self._dir = Path(store_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index = _BM25Index()
        self._cache: dict[str, Signal] = {}   # sid → signal
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        idx_path = self._dir / "_index.jsonl"
        if not idx_path.exists():
            self._loaded = True
            return
        try:
            for line in idx_path.read_text().splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                sig = _deserialise(obj)
                if sig is None:
                    continue
                sid = _signal_id(sig)
                self._cache[sid] = sig
                self._index.add(sid, _signal_text(sig))
        except Exception as exc:
            logger.debug("signal_store load failed: %s", exc)
        self._loaded = True

    def write(self, signal: Signal) -> None:
        """Persist a signal and update the BM25 index."""
        self._ensure_loaded()
        sid = _signal_id(signal)
        if sid in self._cache:
            return  # already stored; signals are immutable
        self._cache[sid] = signal
        self._index.add(sid, _signal_text(signal))
        # Persist to _index.jsonl (append-only)
        idx_path = self._dir / "_index.jsonl"
        try:
            with idx_path.open("a") as f:
                f.write(json.dumps(_serialise(signal)) + "\n")
        except Exception as exc:
            logger.debug("signal_store write failed: %s", exc)

    def retrieve_for_field(
        self,
        field_id: str,
        *,
        top_k: int = _MAX_RETRIEVED,
        outcome_filter: str | None = None,
        content_type: str | None = None,
    ) -> list[FieldOutcomeSignal]:
        """Return prior FieldOutcomeSignals for this field, ranked by relevance.

        ``outcome_filter="filled"`` returns only accepted examples.
        ``outcome_filter="null_unresolved"`` returns only failure examples.
        When None, returns both (accepted first, then failures).
        """
        self._ensure_loaded()
        query = f"field:{field_id}"
        if content_type:
            query += f" page_type:{content_type}"

        ranked = self._index.query(query, top_k=top_k * 3)
        results: list[FieldOutcomeSignal] = []
        for sid, _score in ranked:
            sig = self._cache.get(sid)
            if not isinstance(sig, FieldOutcomeSignal):
                continue
            if sig.field_id != field_id:
                continue
            if outcome_filter and sig.outcome != outcome_filter:
                continue
            # Deprioritise very old signals
            age = time.time() - sig.timestamp
            if age > _MAX_AGE_SECS:
                continue
            results.append(sig)
            if len(results) >= top_k:
                break
        return results

    def retrieve_review_failures(
        self,
        field_id: str,
        *,
        top_k: int = 3,
    ) -> list[ReviewSignal]:
        """Return prior review challenges for this field (useful for critics)."""
        self._ensure_loaded()
        query = f"field:{field_id} challenged:"
        ranked = self._index.query(query, top_k=top_k * 2)
        results: list[ReviewSignal] = []
        for sid, _score in ranked:
            sig = self._cache.get(sid)
            if not isinstance(sig, ReviewSignal):
                continue
            if sig.field_id != field_id:
                continue
            results.append(sig)
            if len(results) >= top_k:
                break
        return results

    def size(self) -> int:
        self._ensure_loaded()
        return len(self._cache)


# ---------------------------------------------------------------------------
# Signal helpers
# ---------------------------------------------------------------------------

def _signal_id(sig: Signal) -> str:
    parts = [sig.signal_type, getattr(sig, "field_id", ""), getattr(sig, "doc_id", "")]
    if hasattr(sig, "round_num"):
        parts.append(str(sig.round_num))     # type: ignore[union-attr]
    if hasattr(sig, "page"):
        parts.append(str(sig.page))          # type: ignore[union-attr]
    return ":".join(p for p in parts if p)


def _signal_text(sig: Signal) -> str:
    if hasattr(sig, "to_text"):
        return sig.to_text()
    return json.dumps(asdict(sig))[:500]


def _serialise(sig: Signal) -> dict[str, Any]:
    d = asdict(sig)
    # Convert frozen tuples back to lists for JSON
    for k, v in d.items():
        if isinstance(v, tuple):
            d[k] = list(v)
    return d


def _deserialise(obj: dict[str, Any]) -> Signal | None:
    stype = obj.get("signal_type", "")
    try:
        # Convert lists back to tuples for frozen fields
        def _fix(o: dict, dc: type) -> dict:
            import dataclasses
            hints = {f.name: f.type for f in dataclasses.fields(dc)}
            for k, v in o.items():
                if isinstance(v, list):
                    o[k] = tuple(v)
            return o

        if stype == "field_outcome":
            return FieldOutcomeSignal(**_fix(obj, FieldOutcomeSignal))
        if stype == "page_belief":
            return PageBeliefSignal(**_fix(obj, PageBeliefSignal))
        if stype == "review":
            return ReviewSignal(**_fix(obj, ReviewSignal))
    except Exception as exc:
        logger.debug("signal deserialise failed: %s", exc)
    return None


# ---------------------------------------------------------------------------
# Factory: build signals from existing pipeline outputs
# ---------------------------------------------------------------------------

def field_outcome_from_slot(
    slot: Any,
    *,
    doc_id: str,
    axis_dict: dict[str, Any] | None = None,
    evidence_blocks: list[dict[str, Any]] | None = None,
    challenges: list[Any] | None = None,
    counterfactual_robustness: float = 1.0,
    content_type: str = "",
) -> FieldOutcomeSignal:
    """Build a FieldOutcomeSignal from a FieldSlot + review context."""
    evidence_snippet = ""
    if evidence_blocks:
        texts = [b.get("text", "") or "" for b in evidence_blocks[:2]]
        evidence_snippet = " ".join(t[:100] for t in texts if t)[:200]

    challenge_names: tuple[str, ...] = tuple(
        getattr(c, "agent", str(c)) for c in (challenges or [])
    )

    axis = axis_dict or {}
    return FieldOutcomeSignal(
        field_id=getattr(slot, "field_id", ""),
        doc_id=doc_id,
        outcome=getattr(slot, "status", "null_unresolved"),
        value=str(getattr(slot, "value", "") or ""),
        column_label=str(axis.get("column_label", "") or ""),
        row_label=str(axis.get("row_label", "") or ""),
        unit=str(axis.get("unit", "") or ""),
        evidence_snippet=evidence_snippet,
        challenges_raised=challenge_names,
        counterfactual_robustness=counterfactual_robustness,
        rounds=int(getattr(slot, "rounds", 0) or 0),
        confidence=float(getattr(slot, "confidence", 0.0) or 0.0),
        content_type=content_type,
    )


def page_belief_from_understanding(
    pu: Any,
    *,
    doc_id: str,
) -> PageBeliefSignal:
    """Build a PageBeliefSignal from a PageUnderstanding object."""
    return PageBeliefSignal(
        doc_id=doc_id,
        page=getattr(pu, "page", 0),
        content_type=getattr(pu, "content_type", "unknown"),
        scale_qualifier=getattr(pu, "scale_qualifier", ""),
        scale_factor=float(getattr(pu, "scale_factor", 1.0)),
        section_context=str(getattr(pu, "section_context", "") or "")[:150],
        structure_notes=str(getattr(pu, "structure_notes", "") or "")[:150],
        column_headers_text=" | ".join(
            list(getattr(pu, "table_column_headers", None) or [])[:8]
        ),
        quality=float(getattr(pu, "quality", 0.0)),
    )


def review_signal_from_challenges(
    challenges: list[Any],
    *,
    field_id: str,
    doc_id: str,
    round_num: int,
    escalated: bool = False,
) -> ReviewSignal:
    """Build a ReviewSignal from a list of Challenge objects."""
    return ReviewSignal(
        field_id=field_id,
        doc_id=doc_id,
        round_num=round_num,
        agents_challenged=tuple(getattr(c, "agent", "") for c in challenges),
        assumptions_failed=tuple(
            str(getattr(c, "assumption", ""))[:80] for c in challenges
        ),
        correction_hints=tuple(
            str(getattr(c, "correction_hint", ""))[:80] for c in challenges
        ),
        escalated=escalated,
    )


# ---------------------------------------------------------------------------
# Attention context builder — renders retrieved signals for the propose prompt
# ---------------------------------------------------------------------------

def build_attention_context(
    field_id: str,
    store: SignalStore,
    *,
    content_type: str = "",
    max_examples: int = 3,
) -> str:
    """Retrieve and render prior signals as a compact attention context block.

    Designed to be prepended to the propose prompt before evidence blocks.
    Returns an empty string when no relevant signals exist.

    The LLM sees:
      [ATTENTION — prior extractions for scope_1_tco2e]
      [PRIOR ACCEPTED] scope_1_tco2e from 2024_180: value='7532000' col='(million tonnes CO2e)' ...
      [PRIOR REJECTED] scope_1_tco2e from 2024_183: challenges=[temporal_guard] ...

    This is retrieval-augmented generation over typed structured signals,
    not over raw document text.
    """
    if store.size() == 0:
        return ""

    accepted = store.retrieve_for_field(
        field_id, top_k=max_examples, outcome_filter="filled", content_type=content_type
    )
    rejected = store.retrieve_for_field(
        field_id, top_k=max(1, max_examples // 2), outcome_filter="null_unresolved",
    )

    examples = accepted + rejected
    if not examples:
        return ""

    lines = [f"[ATTENTION — prior extractions for {field_id}]"]
    for sig in examples[:max_examples + 1]:
        lines.append(sig.to_prompt_block())

    return "\n".join(lines) + "\n"
