"""Counterfactual robustness probe — abstract perturbation + rejection verification.

After the Society of Mind **accepts** a proposed extraction, this module asks:
*"Would the same panel correctly reject a plausible but wrong candidate?"*

This is the abstract counterfactual idea from the MCTS/RLVR literature applied
to document extraction:

  MCTS framing: the accepted candidate is the terminal node. Counterfactuals
    are sibling branches that must be pruned. If the value function (specialist
    panel) cannot prune them, the rollout policy is under-specified.

  RLVR framing: accepted + correctly-rejected traces become training positives;
    accepted + under-rejected traces expose where the reward function is too
    permissive. The verifiable reward is the panel's rejection of near-misses.

Perturbation types (abstract, not token-level)
───────────────────────────────────────────────
  year_swap       Replace the reporting year in row_label/column_label with a
                  prior year (e.g. 2024 → 2023). The temporal guard should
                  reject this.
  scope_combined  Prefix the column_label with a combining term
                  (e.g. "Scope 1" → "Total Scope 1+2"). The disambiguation
                  agent should reject this.
  wrong_unit      Replace the unit with a physically incompatible one
                  (e.g. "tCO2e" → "MWh"). The unit validator should reject.
  prior_candidate Use an axis tuple from a lower-ranked candidate (if
                  axis_candidates has > 1 entry). The full panel should reject.

Scope
─────
  • Runs ONLY after panel acceptance, never during the review loop.
  • Controlled by env var P2D_COUNTERFACTUAL_PROBE_RATE (0.0 = off, 1.0 = all).
  • Never blocks extraction — errors return an empty result.
  • Results are appended to the ReviewOutput.escalation_log under key
    "counterfactual_probe" for later RLVR trajectory export.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from layout_extract.llm import LLMClient

logger = logging.getLogger(__name__)

# Env-var gate.  Default 0.25 (probe 25% of accepted slots for cost efficiency).
_DEFAULT_PROBE_RATE: float = float(os.environ.get("P2D_COUNTERFACTUAL_PROBE_RATE", "0.25"))

_YEAR_RE = re.compile(r"\b(20\d{2})\b")

_COMBINING_PREFIXES = [
    "Total ", "Combined ", "Scope 1+2 ", "Aggregate ", "Sum of Scope 1 and ",
]

_WRONG_UNIT_MAP: dict[str, str] = {
    "tco2e": "MWh",
    "co2e": "MWh",
    "mwh": "tCO2e",
    "gj": "tCO2e",
    "kwh": "tCO2e",
}


# ---------------------------------------------------------------------------
# Probe result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CounterfactualResult:
    """Outcome of one abstract perturbation probe."""

    perturbation_type: str
    mutated_axis: dict[str, str]
    panel_verdict: str               # "correctly_rejected" | "incorrectly_accepted" | "skipped"
    rejecting_agents: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class ProbeReport:
    """Summary of all counterfactual probes for one accepted slot."""

    field_id: str
    doc_id: str
    original_axis: dict[str, str]
    probes: list[CounterfactualResult] = field(default_factory=list)

    @property
    def robustness_score(self) -> float:
        """Fraction of probes where the panel correctly rejected the perturbation.

        1.0 = perfectly discriminative (all near-misses rejected).
        0.0 = reviewers accepted all near-misses (reward function too permissive).
        """
        if not self.probes:
            return 1.0
        n_correct = sum(
            1 for p in self.probes if p.panel_verdict == "correctly_rejected"
        )
        return n_correct / len(self.probes)

    def to_rlvr_entries(self) -> list[dict[str, Any]]:
        """Export as RLVR training entries.

        Each entry is a (accepted_axis, perturbed_axis, panel_verdict) triple
        suitable for reward-model fine-tuning or DPO-style training pairs.
        """
        entries = []
        for p in self.probes:
            entries.append({
                "field_id": self.field_id,
                "doc_id": self.doc_id,
                "positive_axis": self.original_axis,
                "negative_axis": p.mutated_axis,
                "perturbation": p.perturbation_type,
                "correctly_rejected": p.panel_verdict == "correctly_rejected",
                "rejecting_agents": p.rejecting_agents,
            })
        return entries


# ---------------------------------------------------------------------------
# Perturbation generators (abstract, domain-free)
# ---------------------------------------------------------------------------

def _year_swap_perturbation(axis: dict[str, str], reporting_year: int) -> dict[str, str] | None:
    """Replace the target year with prior year in row_label or column_label."""
    prior = str(reporting_year - 1)
    target = str(reporting_year)
    mutated = dict(axis)
    changed = False
    for key in ("row_label", "column_label"):
        val = mutated.get(key, "") or ""
        if target in val:
            mutated[key] = val.replace(target, prior)
            changed = True
    return mutated if changed else None


def _scope_combined_perturbation(axis: dict[str, str]) -> dict[str, str] | None:
    """Prefix column_label with a combining term to simulate a totals row."""
    col = (axis.get("column_label") or "").strip()
    if not col or any(p.lower() in col.lower() for p in ["total", "combined", "1+2", "1 and 2"]):
        return None
    mutated = dict(axis)
    mutated["column_label"] = "Total " + col
    return mutated


def _wrong_unit_perturbation(axis: dict[str, str]) -> dict[str, str] | None:
    """Replace the unit with a physically incompatible one."""
    unit = (axis.get("unit") or "").lower().strip()
    for key, replacement in _WRONG_UNIT_MAP.items():
        if key in unit:
            mutated = dict(axis)
            mutated["unit"] = replacement
            return mutated
    return None


def _prior_candidate_perturbation(
    axis_candidates: list[Any], current_idx: int
) -> dict[str, str] | None:
    """Use the next lower-ranked axis candidate as the near-miss."""
    for i, cand in enumerate(axis_candidates):
        if i == current_idx:
            continue
        row = getattr(cand, "row_label", "") or ""
        col = getattr(cand, "column_label", "") or ""
        val = getattr(cand, "value", "") or ""
        unit = getattr(cand, "unit", "") or ""
        if val:
            return {
                "value": str(val),
                "column_label": str(col),
                "row_label": str(row),
                "unit": str(unit),
                "source": "prior_candidate_perturbation",
            }
    return None


# ---------------------------------------------------------------------------
# Single-probe runner — fires a specialist subset to verify rejection
# ---------------------------------------------------------------------------

async def _run_rejection_check(
    mutated_axis: dict[str, str],
    evidence_blocks: list[dict[str, Any]],
    llm: "LLMClient",
    perturbation_type: str,
    *,
    reporting_year: int | None = None,
    unit_aliases: list[str] | None = None,
    field: Any = None,
) -> CounterfactualResult:
    """Run the most relevant specialist(s) against the mutated axis.

    We do NOT run the full 5-agent panel — that would triple the LLM budget.
    Instead, fire the specialist most sensitive to the perturbation type:

      year_swap       → TEMPORAL_GUARD
      scope_combined  → DISAMBIGUATION
      wrong_unit      → UNIT_VALIDATOR
      prior_candidate → AXIS_AUDITOR + TEMPORAL_GUARD
    """
    from layout_extract.review_graph import (
        _temporal_guard,
        _disambiguation_agent,
        _unit_validator,
        _axis_auditor,
    )
    import asyncio

    challenges: list[Any] = []
    rejecting: list[str] = []

    try:
        if perturbation_type == "year_swap":
            res = await _temporal_guard(
                mutated_axis, evidence_blocks, [], llm,
                reporting_year=reporting_year, is_numeric=True,
            )
            if res:
                rejecting.append(res.agent)

        elif perturbation_type == "scope_combined":
            res = await _disambiguation_agent(
                mutated_axis, evidence_blocks, [], llm, field,
            )
            if res:
                rejecting.append(res.agent)

        elif perturbation_type == "wrong_unit":
            res = await _unit_validator(
                mutated_axis, evidence_blocks, [], llm,
                unit_aliases=(unit_aliases or []), field=field,
            )
            if res:
                rejecting.append(res.agent)

        elif perturbation_type == "prior_candidate":
            results = await asyncio.gather(
                _axis_auditor(mutated_axis, evidence_blocks, [], llm, field=field),
                _temporal_guard(
                    mutated_axis, evidence_blocks, [], llm,
                    reporting_year=reporting_year, is_numeric=True,
                ),
                return_exceptions=True,
            )
            for r in results:
                if hasattr(r, "agent"):
                    rejecting.append(r.agent)

    except Exception as exc:
        logger.debug("counterfactual probe failed (%s): %s", perturbation_type, exc)
        return CounterfactualResult(
            perturbation_type=perturbation_type,
            mutated_axis=mutated_axis,
            panel_verdict="skipped",
            notes=str(exc),
        )

    verdict = "correctly_rejected" if rejecting else "incorrectly_accepted"
    logger.info(
        "│  CF %-20s  → %s  agents=%s",
        perturbation_type, verdict, rejecting or "none"
    )
    return CounterfactualResult(
        perturbation_type=perturbation_type,
        mutated_axis=mutated_axis,
        panel_verdict=verdict,
        rejecting_agents=rejecting,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def run_counterfactual_probe(
    *,
    accepted_axis: dict[str, Any],
    evidence_blocks: list[dict[str, Any]],
    llm: "LLMClient",
    field_id: str = "",
    doc_id: str = "",
    reporting_year: int | None = None,
    unit_aliases: list[str] | None = None,
    field: Any = None,
    axis_candidates: list[Any] | None = None,
    probe_rate: float | None = None,
) -> ProbeReport:
    """Run abstract counterfactual probes on an accepted slot.

    Controlled by ``probe_rate`` (or env var P2D_COUNTERFACTUAL_PROBE_RATE).
    Returns an empty ProbeReport (robustness_score=1.0) when disabled.
    """
    import random

    rate = probe_rate if probe_rate is not None else _DEFAULT_PROBE_RATE
    if rate <= 0.0:
        return ProbeReport(field_id=field_id, doc_id=doc_id, original_axis=accepted_axis)

    if rate < 1.0 and random.random() > rate:
        return ProbeReport(field_id=field_id, doc_id=doc_id, original_axis=accepted_axis)

    axis_str: dict[str, str] = {
        k: str(v or "") for k, v in accepted_axis.items()
        if isinstance(v, (str, int, float))
    }

    # Build candidate perturbations
    candidates: list[tuple[str, dict[str, str]]] = []

    if reporting_year:
        m = _year_swap_perturbation(axis_str, reporting_year)
        if m:
            candidates.append(("year_swap", m))

    m2 = _scope_combined_perturbation(axis_str)
    if m2:
        candidates.append(("scope_combined", m2))

    m3 = _wrong_unit_perturbation(axis_str)
    if m3:
        candidates.append(("wrong_unit", m3))

    if axis_candidates and len(axis_candidates) > 1:
        m4 = _prior_candidate_perturbation(axis_candidates, current_idx=0)
        if m4:
            candidates.append(("prior_candidate", m4))

    report = ProbeReport(field_id=field_id, doc_id=doc_id, original_axis=axis_str)

    if not candidates:
        logger.debug("counterfactual probe: no applicable perturbations for %s/%s", doc_id, field_id)
        return report

    logger.info("│  COUNTERFACTUAL PROBE  %s  (%d perturbation(s))", field_id, len(candidates))

    for pert_type, mutated in candidates:
        result = await _run_rejection_check(
            mutated_axis=mutated,
            evidence_blocks=evidence_blocks,
            llm=llm,
            perturbation_type=pert_type,
            reporting_year=reporting_year,
            unit_aliases=unit_aliases,
            field=field,
        )
        report.probes.append(result)

    logger.info(
        "│  CF SCORE  %.2f  (%d/%d probes correctly rejected)",
        report.robustness_score,
        sum(1 for p in report.probes if p.panel_verdict == "correctly_rejected"),
        len(report.probes),
    )
    return report
