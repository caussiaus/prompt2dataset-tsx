"""Belief state — explicit cognitive phases for document extraction.

The extraction pipeline is a sequence of belief-forming and belief-testing
operations.  This module makes those phases explicit and named, turning the
pipeline from "a sequence of nodes" into "a cognitive loop":

  Sense        → PageUnderstanding (what does this page look like?)
  Hypothesize  → AxisTuple / proposed value (what do we think the answer is?)
  Attend       → retrieved signals (what have we seen like this before?)
  Critique     → specialist challenges (what assumptions might be wrong?)
  Reconcile    → retry / escalate / accept (does the hypothesis survive?)
  Consolidate  → written signals + RLVR entries (what did we learn?)

Each phase produces a typed output.  The belief state accumulates those outputs
through the loop and makes them inspectable at any point.

Cognitive mapping (from the literature)
────────────────────────────────────────
  Sense        = perception (page-level prior)        [LlamaIndex, 2024]
  Hypothesize  = prediction (proposer drafts answer)  [predictive processing]
  Attend       = attention (retrieve similar cases)   [Transformer attention analog]
  Critique     = error signal (prediction error)      [SoM, RLVR verifier]
  Reconcile    = revision / belief update             [MCTS rollout selection]
  Consolidate  = memory consolidation                 [HPC-neocortex replay]

This module does NOT replace any existing nodes — it wraps them with named
phase markers and accumulates a typed belief object for logging and retrieval.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from layout_extract.page_comprehension import PageUnderstanding
    from layout_extract.axis_resolver import AxisTuple
    from layout_extract.review_graph import Challenge, ReviewOutput
    from layout_extract.signal_store import SignalStore, FieldOutcomeSignal


# ---------------------------------------------------------------------------
# Phase marker — thin wrapper that names a phase and records elapsed time
# ---------------------------------------------------------------------------

@dataclass
class PhaseRecord:
    """Record of one cognitive phase: name, duration, and typed output."""
    phase: str          # "sense" | "hypothesize" | "attend" | "critique" | "reconcile" | "consolidate"
    started_at: float = field(default_factory=time.monotonic)
    elapsed_ms: float = 0.0
    output_summary: str = ""   # human-readable summary of the phase output
    succeeded: bool = True
    error: str = ""

    def close(self, summary: str = "", succeeded: bool = True, error: str = "") -> None:
        self.elapsed_ms = (time.monotonic() - self.started_at) * 1000
        self.output_summary = summary[:200]
        self.succeeded = succeeded
        self.error = error[:200]


# ---------------------------------------------------------------------------
# Belief state dataclass — accumulates across all phases
# ---------------------------------------------------------------------------

@dataclass
class BeliefState:
    """Running belief about the answer to one (doc_id, field_id) extraction.

    This is NOT a LangGraph state — it is a side-channel observation object
    that accumulates cognitive phase outputs for logging, debugging, and
    retrieval.  It does not replace FieldChatState.

    The belief has a quality score at each phase:
      0.0 = prior to any evidence
      0.5 = page prior formed but not yet verified
      0.75 = hypothesis formed and specialist-tested
      1.0 = accepted with counterfactual robustness confirmed

    The signal attribute is populated in the Consolidate phase and can be
    written directly to a SignalStore.
    """

    doc_id: str
    field_id: str
    created_at: float = field(default_factory=time.time)

    # ── Phase outputs ───────────────────────────────────────────────────────
    # Sense
    page_belief: "PageUnderstanding | None" = None
    page_quality: float = 0.0

    # Hypothesize
    proposed_value: str = ""
    proposed_axis: dict[str, Any] = field(default_factory=dict)
    proposal_confidence: float = 0.0

    # Attend
    attention_examples: list[str] = field(default_factory=list)  # prompt blocks
    n_prior_accepted: int = 0
    n_prior_rejected: int = 0

    # Critique
    specialist_challenges: list[Any] = field(default_factory=list)  # Challenge objects
    n_rounds: int = 0
    escalated: bool = False

    # Reconcile
    final_verdict: str = ""    # "accept" | "revise" | "reject"
    final_value: str = ""
    final_confidence: float = 0.0
    counterfactual_robustness: float = 1.0

    # Consolidate
    signal: "FieldOutcomeSignal | None" = None
    written_to_store: bool = False

    # Phase log
    phases: list[PhaseRecord] = field(default_factory=list)

    # ── Derived properties ──────────────────────────────────────────────────

    @property
    def belief_quality(self) -> float:
        """Aggregate belief quality 0.0–1.0 based on phase completeness."""
        score = 0.0
        if self.page_belief is not None:
            score += 0.15 * min(self.page_quality, 1.0)
        if self.proposed_value:
            score += 0.20
        if self.attention_examples:
            score += 0.10
        if self.n_rounds > 0 and not self.specialist_challenges:
            score += 0.25   # critique ran and found nothing wrong
        if self.final_verdict == "accept":
            score += 0.20
        if self.counterfactual_robustness >= 0.75:
            score += 0.10
        return round(min(score, 1.0), 3)

    @property
    def is_accepted(self) -> bool:
        return self.final_verdict == "accept"

    # ── Phase helpers ───────────────────────────────────────────────────────

    def begin_phase(self, phase: str) -> PhaseRecord:
        pr = PhaseRecord(phase=phase)
        self.phases.append(pr)
        return pr

    def sense(self, pu: "PageUnderstanding") -> None:
        self.page_belief = pu
        self.page_quality = float(getattr(pu, "quality", 0.0))

    def hypothesize(self, value: str, axis: dict[str, Any], confidence: float) -> None:
        self.proposed_value = str(value or "")
        self.proposed_axis = dict(axis or {})
        self.proposal_confidence = float(confidence or 0.0)

    def attend(self, examples: list[str], n_accepted: int, n_rejected: int) -> None:
        self.attention_examples = list(examples)
        self.n_prior_accepted = n_accepted
        self.n_prior_rejected = n_rejected

    def critique(
        self,
        challenges: list[Any],
        rounds: int,
        escalated: bool,
    ) -> None:
        self.specialist_challenges = list(challenges)
        self.n_rounds = rounds
        self.escalated = escalated

    def reconcile(
        self,
        verdict: str,
        value: str,
        confidence: float,
        cf_robustness: float = 1.0,
    ) -> None:
        self.final_verdict = verdict
        self.final_value = str(value or "")
        self.final_confidence = float(confidence or 0.0)
        self.counterfactual_robustness = float(cf_robustness)

    def consolidate(self, signal: "FieldOutcomeSignal") -> None:
        self.signal = signal

    def to_log_dict(self) -> dict[str, Any]:
        """Compact dict for logging and debugging."""
        return {
            "doc_id": self.doc_id,
            "field_id": self.field_id,
            "belief_quality": self.belief_quality,
            "page_quality": self.page_quality,
            "proposed_value": self.proposed_value[:60],
            "proposal_confidence": self.proposal_confidence,
            "n_prior_accepted": self.n_prior_accepted,
            "n_prior_rejected": self.n_prior_rejected,
            "n_rounds": self.n_rounds,
            "n_challenges": len(self.specialist_challenges),
            "escalated": self.escalated,
            "verdict": self.final_verdict,
            "final_value": self.final_value[:60],
            "cf_robustness": self.counterfactual_robustness,
            "phases": [
                {
                    "phase": p.phase,
                    "elapsed_ms": round(p.elapsed_ms),
                    "ok": p.succeeded,
                    "summary": p.output_summary[:80],
                }
                for p in self.phases
            ],
        }


# ---------------------------------------------------------------------------
# Public factory — creates a fresh BeliefState for each (doc, field) run
# ---------------------------------------------------------------------------

def new_belief(doc_id: str, field_id: str) -> BeliefState:
    return BeliefState(doc_id=doc_id, field_id=field_id)
