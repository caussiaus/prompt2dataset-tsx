"""Society of Mind parallel group-chat reviewer.

Replaces the single ``critique_node`` in ``field_chat_graph.py`` with four
orthogonal specialist agents that fire in **parallel** under
``asyncio.gather()``.  Each specialist has one job and one failure mode it
watches for; the review router collects verdicts and decides whether to
accept, request a targeted retry, or escalate to ``null_unresolved``.

Architecture
------------
The key design choices, grounded in the referenced papers:

1. **Parallel not sequential** — each specialist has an orthogonal attention
   target (axis presence vs. disambiguation vs. temporal vs. unit).  Sequential
   chaining causes attention contagion: earlier agents anchor later agents'
   attention and produce correlated false challenges.  Parallel execution under
   ``llm_semaphore(8)`` fits within the concurrency budget with room for two
   concurrent field evaluations.

2. **max_rounds = 3** — most correct paths converge in ≤ 2 retries when the
   axis tuple is pre-assembled.  Round 3 is a safety valve; if still unresolved
   by then, the substrate gap is fundamental and no retry will fix it.

3. **Strict negative framing** — each specialist's system prompt explicitly
   lists what it *cannot* evaluate.  Without this, specialists spontaneously
   bleed into adjacent agent roles, inflating challenge counts and rounds.

4. **Hyper-truncated critic context** — critics receive ONLY the blocks the
   Proposer cited (typically 3, always < 1k tokens).  The Proposer already
   used the full 14k evidence window to identify the answer; the critics only
   need to verify the completed claim against those cited blocks.  This
   eliminates vLLM prefill latency for the 4 parallel critic calls.

5. **block_ids_checked on Challenge** — prevents the Proposer from looping on
   the same insufficient evidence on retry.  Injected into retry prompt as
   "do not re-cite these block IDs."

6. **Perturbation injection (30%)** — when ``perturbation_rate > 0``, the
   review state may receive a perturbed axis tuple.  This generates labeled
   (perturbed_axis, critic_verdict) pairs for future SPC fine-tuning without
   any additional infrastructure.  The SPC reward accounting record is written
   to ``state.spc_log`` for downstream collection.

Integration
-----------
``field_chat_graph.py`` calls ``run_review_graph(proposed, ...)`` which is a
self-contained coroutine.  It returns a ``ReviewOutput`` dict shaped to match
the existing ``critique_output`` schema so ``finalize_node`` requires no
structural changes.

    critique_output = await run_review_graph(
        proposed=proposed,
        doc_graph=doc_graph,
        field=schema_field,
        llm=llm,
        evidence_block_ids=evidence_ids,
        axis_tuple=axis_tuple,
        max_rounds=3,
    )
    # critique_output keys: verdict, contradicted, notes, challenges, rounds
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# structural-const: keep critic completions short — they output one JSON object
_CRITIC_MAX_TOKENS: int = 256

# Regex to extract the first JSON object from a free-text completion
_JSON_EXTRACT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

# Rate at which a perturbed axis tuple replaces the real one during review.
# 0.0 = no perturbation (production); 0.30 = 30% (training runs).
# Controlled by the caller; the reviewer is stateless about this.
_DEFAULT_PERTURBATION_RATE: float = 0.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Challenge:
    """A structured failure report from one specialist agent."""
    agent: str               # "axis_auditor" | "disambiguation" | "temporal_guard" | "unit_validator"
    assumption: str          # what the Proposer assumed without verification
    correction_hint: str     # actionable, block-ID-specific direction for retry
    resolved: bool = False
    block_ids_checked: list[str] = field(default_factory=list)  # banned from re-citation


@dataclass
class ReviewOutput:
    """Result of one complete review cycle (potentially multiple rounds)."""
    verdict: str              # "accept" | "challenge" | "null_unresolved"
    contradicted: bool
    notes: str
    challenges: list[Challenge] = field(default_factory=list)
    rounds: int = 0
    perturbation_type: str | None = None  # set when axis tuple was perturbed
    # Each entry records one axis candidate switch driven by a review challenge.
    # Keys: from_idx, challenges (list of agent names), to_idx.
    # Used as passive supervision signal for PRM/SPC training: the rejected
    # (axis_tuple, challenge_type) pairs are negatives; the accepted candidate
    # (if any) is the positive.
    escalation_log: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Context compiler (hyper-truncated critic window)
# ---------------------------------------------------------------------------

def _compile_critic_context(
    axis_tuple: dict[str, Any],
    evidence_blocks: list[dict[str, Any]],
    challenges: list[Challenge],
) -> str:
    """Build a sub-1k-token context for specialist critics.

    Critics only need the target axis tuple and the blocks the Proposer cited,
    not the full evidence window. This keeps the 4 parallel critic calls fast.
    """
    evidence_text = "\n".join(
        f"Block ID: {b['id']} | Text: {b['text'][:300].strip()}"
        for b in evidence_blocks
    )

    prior_challenges = ""
    if challenges:
        items = "\n".join(
            f"- [{c.agent}]: {c.assumption} — hint: {c.correction_hint}"
            for c in challenges
        )
        prior_challenges = f"\n=== PRIOR ROUND CHALLENGES ===\n{items}\n"

    return (
        f"=== TARGET AXIS TUPLE ===\n"
        f"{json.dumps(axis_tuple, indent=2)}\n\n"
        f"=== CITED EVIDENCE BLOCKS ===\n"
        f"{evidence_text or '(none)'}"
        f"{prior_challenges}"
    )


# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

async def _call_critic(
    llm: Any,
    system_prompt: str,
    user_content: str,
) -> dict[str, Any]:
    """Call the LLM with a strict critic system prompt; extract JSON.

    Falls back to ``{"status": "satisfied"}`` if the model output cannot be
    parsed — conservative default so a parse failure never silently rejects a
    correct extraction.
    """
    try:
        # Use json_completion when available (structured output mode);
        # fall back to generate() for backends that don't support it.
        if hasattr(llm, "json_completion"):
            result = await llm.json_completion(
                system=system_prompt,
                user=user_content,
                max_tokens=_CRITIC_MAX_TOKENS,
                temperature=0.0,
            )
            return result if isinstance(result, dict) else {"status": "satisfied"}
        else:
            resp = await llm.generate(
                system_prompt=system_prompt,
                prompt=user_content,
                max_tokens=_CRITIC_MAX_TOKENS,
                temperature=0.0,
            )
            raw = getattr(resp, "text", str(resp))
            m = _JSON_EXTRACT_RE.search(raw)
            if m:
                return json.loads(m.group(0))
    except Exception as exc:
        logger.debug("critic call failed: %s", exc)
    return {"status": "satisfied"}


# ---------------------------------------------------------------------------
# Field-mode classifier
# ---------------------------------------------------------------------------

def _field_mode(field: Any) -> str:
    """Return 'numeric', 'flag', or 'text' based on the field's physical type."""
    phys = getattr(field, "physical_type", "") or ""
    if phys in ("float64", "decimal"):
        return "numeric"
    if phys in ("int64", "bool", "category"):
        return "flag"
    return "text"


def _field_keywords(field: Any) -> list[str]:
    """Key terms the field's cited blocks should contain for flag/text fields.

    Derived entirely from the schema: field label, name tokens, and any
    label_aliases. No domain knowledge is added here.
    """
    tokens: list[str] = []
    label = (getattr(field, "label", None) or "").strip()
    if label:
        tokens.append(label)
    name = (getattr(field, "name", None) or "")
    # Split snake_case into words and add meaningful tokens (≥4 chars)
    tokens.extend(w for w in name.replace("_", " ").split() if len(w) >= 4)
    aliases = getattr(field, "label_aliases", None) or []
    tokens.extend(a.strip() for a in aliases if a.strip())
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# The four specialist agents
# ---------------------------------------------------------------------------

async def _axis_auditor(
    axis_tuple: dict[str, Any],
    evidence_blocks: list[dict[str, Any]],
    challenges: list[Challenge],
    llm: Any,
    label: str = "",
    field: Any = None,
) -> Challenge | None:
    mode = _field_mode(field) if field is not None else "numeric"

    if mode == "numeric":
        system = (
            "Your ONLY job: verify that every non-empty axis label string in the "
            "AxisTuple (column_label, row_label, unit) appears verbatim inside the "
            "text of at least one cited evidence block. "
            "Do NOT evaluate numeric correctness, year alignment, unit validity, "
            "or section relevance — those belong to other specialists. "
            "If a non-empty label is missing from ALL cited block texts, respond: "
            "{\"status\": \"challenge\", "
            "\"assumption\": \"<which axis label is absent>\", "
            "\"correction_hint\": \"<block ID likely containing it, or 'search adjacent blocks'>\"}. "
            "Otherwise respond: {\"status\": \"satisfied\"}"
        )
        check_desc = "col/row/unit labels verbatim in cited blocks"
    elif mode == "flag":
        keywords = _field_keywords(field) if field is not None else []
        kw_str = ", ".join(f'"{k}"' for k in keywords[:5]) if keywords else "(field label)"
        system = (
            f"Your ONLY job: verify that at least one of these field-identifying "
            f"keywords appears in the cited block text: {kw_str}. "
            "This confirms the proposer cited a block that actually discusses this "
            "field, not an unrelated paragraph. "
            "Do NOT check numeric values, years, units, or aggregation. "
            "If NONE of the keywords appear in ANY cited block text, respond: "
            "{\"status\": \"challenge\", "
            "\"assumption\": \"cited block does not mention the field topic\", "
            "\"correction_hint\": \"find a block that explicitly names this framework or category\"}. "
            "Otherwise respond: {\"status\": \"satisfied\"}"
        )
        check_desc = f"field keywords present: {', '.join(keywords[:3])}"
    else:
        system = (
            "Your ONLY job: verify the cited block text reads like an exact or "
            "near-exact quote from a source document, not a paraphrase or summary. "
            "If the text appears to be a machine-generated paraphrase, respond: "
            "{\"status\": \"challenge\", "
            "\"assumption\": \"text appears paraphrased not quoted\", "
            "\"correction_hint\": \"locate the verbatim source sentence in the cited block\"}. "
            "Otherwise respond: {\"status\": \"satisfied\"}"
        )
        check_desc = "cited text is a verbatim quote, not paraphrased"

    ctx = _compile_critic_context(axis_tuple, evidence_blocks, challenges)
    res = await _call_critic(llm, system, ctx)
    if res.get("status") == "challenge":
        assumption = str(res.get("assumption", "axis label not verified"))
        hint = str(res.get("correction_hint", "search adjacent blocks"))
        logger.info("│   ✗ AXIS_AUDITOR    %s", check_desc)
        logger.info("│     └─ '%s'  →  %s", assumption[:80], hint[:60])
        return Challenge(
            agent="axis_auditor",
            assumption=assumption,
            correction_hint=hint,
            block_ids_checked=[b["id"] for b in evidence_blocks],
        )
    logger.info("│   ✓ AXIS_AUDITOR    %s", check_desc)
    return None


async def _disambiguation_agent(
    axis_tuple: dict[str, Any],
    evidence_blocks: list[dict[str, Any]],
    challenges: list[Challenge],
    llm: Any,
    field: Any,
) -> Challenge | None:
    mode = _field_mode(field)
    rule = getattr(field, "disambiguation_rule", None)
    rule_id = (getattr(rule, "id", None) or str(rule)).strip() if rule else ""
    schema_label = (getattr(field, "label", None) or getattr(field, "name", "this field") or "").strip()

    if mode == "numeric":
        rule_clause = f" Schema disambiguation rule: {rule_id}." if rule_id else ""
        system = (
            f"Your ONLY job: verify the proposed value for '{schema_label}' is NOT "
            f"a combined, equity-share, or aggregate total when the field requires "
            f"a specific isolated value.{rule_clause} "
            "Do NOT check units, years, or block ID presence. "
            "If the column or row label indicates 'Combined', 'Scope 1+2', "
            "'Group Total', 'Equity share', or a similar aggregate, respond: "
            "{\"status\": \"challenge\", "
            "\"assumption\": \"value appears to be a combined or aggregate\", "
            "\"correction_hint\": \"<block ID with the disaggregated value>\"}. "
            "Otherwise respond: {\"status\": \"satisfied\"}"
        )
        check_desc = f"'{schema_label}' value is isolated, not a combined aggregate"
    elif mode == "flag":
        keywords = _field_keywords(field)
        kw_str = ", ".join(f'"{k}"' for k in keywords[:4]) if keywords else schema_label
        system = (
            f"Your ONLY job: verify the cited block is specifically about "
            f"'{schema_label}' and not a different but related topic. "
            f"Key distinguishing terms: {kw_str}. "
            "If the block is clearly about a different framework or category "
            "that could be confused with this field, respond: "
            "{\"status\": \"challenge\", "
            f"\"assumption\": \"block discusses a different topic than '{schema_label}'\", "
            "\"correction_hint\": \"find a block explicitly about this specific field\"}. "
            "Otherwise respond: {\"status\": \"satisfied\"}"
        )
        check_desc = f"citation is specifically about '{schema_label}'"
    else:
        system = (
            f"Your ONLY job: verify this text quote specifically addresses "
            f"'{schema_label}', not a tangentially related topic. "
            "If the quote is about a clearly different subject, respond: "
            "{\"status\": \"challenge\", "
            "\"assumption\": \"quote addresses a different topic\", "
            "\"correction_hint\": \"locate a quote that directly addresses this field\"}. "
            "Otherwise respond: {\"status\": \"satisfied\"}"
        )
        check_desc = f"quote specifically addresses '{schema_label}'"

    ctx = _compile_critic_context(axis_tuple, evidence_blocks, challenges)
    res = await _call_critic(llm, system, ctx)
    if res.get("status") == "challenge":
        assumption = str(res.get("assumption", "citation may be ambiguous"))
        hint = str(res.get("correction_hint", "find more specific evidence"))
        logger.info("│   ✗ DISAMBIGUATION  %s", check_desc)
        logger.info("│     └─ '%s'  →  %s", assumption[:80], hint[:60])
        return Challenge(
            agent="disambiguation",
            assumption=assumption,
            correction_hint=hint,
            block_ids_checked=[b["id"] for b in evidence_blocks],
        )
    logger.info("│   ✓ DISAMBIGUATION  %s", check_desc)
    return None


async def _temporal_guard(
    axis_tuple: dict[str, Any],
    evidence_blocks: list[dict[str, Any]],
    challenges: list[Challenge],
    llm: Any,
    reporting_year: int | None,
    is_numeric: bool = True,
) -> Challenge | None:
    # Temporal disambiguation only matters for time-series numeric fields.
    # Flag/boolean/text fields are point-in-time assertions with no year row
    # in their evidence — challenging them for year absence is always spurious.
    if not is_numeric:
        logger.info("│   ─ TEMPORAL_GUARD  skip (boolean/flag field — no year row expected)")
        return None
    if not reporting_year:
        logger.info("│   ─ TEMPORAL_GUARD  skip (reporting_year not provided by runner)")
        return None

    year_hint = f" The target reporting year is {reporting_year}."
    system = (
        "Your ONLY job: confirm the target reporting year is present somewhere in "
        f"the AxisTuple.{year_hint} "
        "Check BOTH the row_label AND the column_label — ESG tables may have the "
        "year as a column header (e.g. column_label='2024') OR as a row header "
        "(e.g. row_label='2024'). Either placement is valid. "
        "Do NOT check units, value correctness, or axis label presence. "
        "ONLY challenge if the target year is EXPLICITLY absent from BOTH the "
        "row_label AND the column_label and a different prior year is explicitly "
        "present (e.g. both labels say 2022 when target is 2024). "
        "If the year appears in either label, OR if year placement cannot be "
        "determined from the text, respond: {\"status\": \"satisfied\"}. "
        "If a prior year is explicitly present in both labels and the target year "
        "is absent, respond: "
        "{\"status\": \"challenge\", "
        "\"assumption\": \"target year absent from both row_label and column_label\", "
        "\"correction_hint\": \"<block ID likely containing the correct year>\"}"
    )
    ctx = _compile_critic_context(axis_tuple, evidence_blocks, challenges)
    res = await _call_critic(llm, system, ctx)
    if res.get("status") == "challenge":
        assumption = str(res.get("assumption", "row label year mismatch"))
        hint = str(res.get("correction_hint", "scan column for correct year header block"))
        logger.info("│   ✗ TEMPORAL_GUARD  row year ≠ target %s", reporting_year)
        logger.info("│     └─ '%s'  →  %s", assumption[:80], hint[:60])
        return Challenge(
            agent="temporal_guard",
            assumption=assumption,
            correction_hint=hint,
            block_ids_checked=[b["id"] for b in evidence_blocks],
        )
    logger.info("│   ✓ TEMPORAL_GUARD  row year matches target %s", reporting_year)
    return None


async def _unit_validator(
    axis_tuple: dict[str, Any],
    evidence_blocks: list[dict[str, Any]],
    challenges: list[Challenge],
    llm: Any,
    unit_aliases: list[str],
    field: Any = None,
) -> Challenge | None:
    mode = _field_mode(field) if field is not None else "numeric"

    # Unit validation only makes sense for numeric fields with a declared unit.
    if mode != "numeric" or not unit_aliases:
        logger.info("│   ─ UNIT_VALIDATOR  skip (%s field — no unit to validate)",
                    mode)
        return None

    aliases_hint = f"Acceptable unit aliases: {unit_aliases}."
    system = (
        f"Your ONLY job: verify the unit field in the AxisTuple is consistent "
        f"with the schema. {aliases_hint} "
        "Do NOT check years, column matching, or axis label presence. "
        "If the cited block text explicitly states a conflicting physical unit "
        "(e.g. MWh, gigajoules, or barrels when tCO2e is expected), respond: "
        "{\"status\": \"challenge\", "
        "\"assumption\": \"unit in evidence contradicts schema unit\", "
        "\"correction_hint\": \"<block ID containing the unit clarification>\"}. "
        "If the unit is consistent, ambiguous, or absent from the evidence, "
        "respond: {\"status\": \"satisfied\"}"
    )
    ctx = _compile_critic_context(axis_tuple, evidence_blocks, challenges)
    res = await _call_critic(llm, system, ctx)
    if res.get("status") == "challenge":
        assumption = str(res.get("assumption", "unit expression mismatch"))
        hint = str(res.get("correction_hint", "check column header for unit"))
        logger.info("│   ✗ UNIT_VALIDATOR  unit conflicts with schema (%s)", unit_aliases[0])
        logger.info("│     └─ '%s'  →  %s", assumption[:80], hint[:60])
        return Challenge(
            agent="unit_validator",
            assumption=assumption,
            correction_hint=hint,
            block_ids_checked=[b["id"] for b in evidence_blocks],
        )
    logger.info("│   ✓ UNIT_VALIDATOR  unit consistent with schema (%s)", unit_aliases[0])
    return None


# ---------------------------------------------------------------------------
# Scale resolver — 5th specialist (numeric fields only)
# ---------------------------------------------------------------------------
#
# The proposer is instructed to *propose* scaled values rather than returning
# null_unresolved — e.g. "7.532" when the column header says
# "(million tonnes CO2e)".  This specialist detects that mismatch, does the
# arithmetic, and challenges the proposer with the correct normalised value.
#
# The "free-form math" loop:
#   Proposer → "7.532"
#   scale_resolver → "challenge: multiply by 1,000,000; correct value is 7532000"
#   Proposer (retry) → "7532000"   ← Society of Mind agrees → filled
#
# The specialist only challenges when there is a clear scale mismatch between
# the proposed value and the column/unit context.  When the unit context is
# absent or ambiguous, it responds "satisfied" so it never blocks resolution
# of straightforward raw-value tables.

_SCALE_SUFFIX_MAP: dict[str, float] = {
    "thousand": 1_000, "thousands": 1_000, "k": 1_000,
    "million": 1_000_000, "millions": 1_000_000, "m": 1_000_000, "mn": 1_000_000,
    "billion": 1_000_000_000, "billions": 1_000_000_000, "b": 1_000_000_000, "bn": 1_000_000_000,
    "mt": 1_000_000, "mmt": 1_000_000,        # mega-tonnes
    "kt": 1_000, "kmt": 1_000,                # kilo-tonnes
}
_SCALE_RE = re.compile(
    r"\b(million|millions|thousand|thousands|billion|billions|mn|bn|[kmb]t?)\b",
    re.IGNORECASE,
)


async def _scale_resolver(
    axis_tuple: dict[str, Any],
    evidence_blocks: list[dict[str, Any]],
    challenges: list[Challenge],
    llm: Any,
    field: Any = None,
    schema_unit: str = "",
) -> Challenge | None:
    """Detect scale mismatch between proposed value and column-unit context.

    If the column/unit context says 'million tonnes CO2e' but the proposed
    value is '7.532' (not 7,532,000), the specialist challenges with the
    correct normalised number so the proposer can retry with the right value.

    Only fires for numeric fields where the proposed value parses as a finite
    decimal and at least one evidence block or axis label contains a scale
    qualifier.
    """
    mode = _field_mode(field) if field is not None else "numeric"
    if mode != "numeric":
        logger.info("│   ─ SCALE_RESOLVER  skip (non-numeric field)")
        return None

    proposed_raw = str(axis_tuple.get("value", "") or "")
    if not proposed_raw:
        logger.info("│   ─ SCALE_RESOLVER  skip (no proposed value)")
        return None

    # Try to parse the proposed value as a number
    import re as _re
    numeric_clean = proposed_raw.replace(",", "").replace(" ", "")
    # Strip inline suffixes the proposer may have left (e.g. "7.5m" not yet resolved)
    suffix_match = _re.search(r"([kmb]n?|million|thousand|billion)$", numeric_clean, _re.IGNORECASE)
    inline_scale: float = 1.0
    if suffix_match:
        key = suffix_match.group(1).lower()
        inline_scale = _SCALE_SUFFIX_MAP.get(key, 1.0)
        numeric_clean = numeric_clean[:suffix_match.start()]
    try:
        proposed_num = float(numeric_clean)
    except (ValueError, TypeError):
        logger.info("│   ─ SCALE_RESOLVER  skip (non-numeric proposed value %r)", proposed_raw)
        return None

    # Gather all text we can see for scale detection
    unit_from_axis = str(axis_tuple.get("unit", "") or "")
    col_from_axis = str(axis_tuple.get("column_label", "") or "")
    evidence_text = " ".join(b.get("text", "") or "" for b in evidence_blocks)
    search_corpus = " ".join([unit_from_axis, col_from_axis, evidence_text])

    scale_hit = _SCALE_RE.search(search_corpus)
    if not scale_hit:
        logger.info("│   ─ SCALE_RESOLVER  no scale qualifier found in context")
        return None

    scale_word = scale_hit.group(1).lower()
    scale_factor = _SCALE_SUFFIX_MAP.get(scale_word, None)
    if scale_factor is None:
        logger.info("│   ─ SCALE_RESOLVER  unrecognised scale token %r", scale_word)
        return None

    total_scale = scale_factor * inline_scale
    normalised = proposed_num * total_scale

    # Check whether the schema unit implies raw tonnes (tCO2e family) and the
    # proposed value looks like millions/thousands rather than raw tonnes.
    # Heuristic: if proposed_num < 100 and total_scale >= 1_000, the value is
    # almost certainly in scaled form.
    if proposed_num < 100 and total_scale >= 1_000:
        # The LLM saw a small decimal and a "million tonnes" column header and
        # may have output the document value verbatim instead of normalising.
        normalised_int = int(normalised) if normalised == int(normalised) else normalised
        context_snippet = scale_hit.group(0) + " (from context)"
        hint = (
            f"The column/unit context contains '{context_snippet}'. "
            f"The proposed value {proposed_raw!r} looks like a scaled figure. "
            f"Multiply by {int(total_scale):,} → normalised value = {normalised_int:,}. "
            f"Re-propose with value={normalised_int}"
        )
        logger.info(
            "│   ✗ SCALE_RESOLVER  proposed=%r scale=%s factor=%s → normalised=%s",
            proposed_raw, scale_word, int(total_scale), normalised_int,
        )
        return Challenge(
            agent="scale_resolver",
            assumption=(
                f"proposed value {proposed_raw!r} appears un-normalised; "
                f"column unit says '{scale_word}', correct value is {normalised_int}"
            ),
            correction_hint=hint,
            block_ids_checked=[b["id"] for b in evidence_blocks],
        )

    logger.info("│   ✓ SCALE_RESOLVER  proposed value %r appears already normalised", proposed_raw)
    return None


# ---------------------------------------------------------------------------
# Proposer retry prompt formatter
# ---------------------------------------------------------------------------

def format_proposer_retry_prompt(challenges: list[Challenge]) -> str:
    """Format challenges as a structured retry directive for the Proposer.

    Each challenge includes banned block IDs so the Proposer cannot loop on
    the same insufficient evidence across retries.
    """
    if not challenges:
        return ""
    items = []
    for c in challenges:
        banned = ", ".join(c.block_ids_checked) if c.block_ids_checked else "none"
        items.append(
            f"- [{c.agent.upper()}] Failed assumption: {c.assumption}\n"
            f"  Correction hint: {c.correction_hint}\n"
            f"  Banned block IDs (do not re-cite): {banned}"
        )
    return (
        "The previous proposal was REJECTED by the verification panel.\n"
        "You must address ALL of the following failures in your updated proposal:\n\n"
        + "\n".join(items)
        + "\n\nReview the evidence stream and provide an updated proposal that "
        "fixes each failure above.\n"
    )


# ---------------------------------------------------------------------------
# Main reviewer entry point
# ---------------------------------------------------------------------------

async def run_review_graph(
    *,
    proposed: dict[str, Any],
    doc_graph: Any,
    field: Any,
    llm: Any,
    evidence_block_ids: list[str],
    axis_tuple: object | None = None,
    axis_candidates: list[object] | None = None,
    max_rounds: int = 3,
    perturbation_rate: float = _DEFAULT_PERTURBATION_RATE,
    reporting_year: int | None = None,
) -> dict[str, Any]:
    """Run the parallel Society-of-Mind review on a Proposer's output.

    Parameters
    ----------
    proposed:
        The Proposer's output dict (value, status, confidence, evidence_block_ids,
        reasoning).
    doc_graph:
        DocGraph used to resolve block text for hyper-truncated critic context.
    field:
        SchemaField — used to extract unit_aliases and disambiguation_rule.
    llm:
        LLMClient instance.
    evidence_block_ids:
        Block IDs the Proposer cited.
    axis_tuple:
        Top-ranked resolved AxisTuple (or None). Converted to dict for critic context.
    axis_candidates:
        Full pre-filtered ranked list of AxisTuples from the scout. When a
        review round raises challenges and more candidates remain, the review
        loop escalates to the next candidate's axis context rather than
        retrying the same wrong frame. Each escalation is logged in the
        returned ``escalation_log`` as a (wrong_axis, challenge_types, next_axis)
        triple — passive supervision signal for PRM training.
    max_rounds:
        Maximum review cycles (including escalations) before null_unresolved.
    perturbation_rate:
        Fraction [0, 1] of invocations where the axis tuple is replaced with a
        perturbed version.  Used during training cycles to generate SPC data.
    reporting_year:
        The document's declared reporting year (for temporal_guard).

    Returns
    -------
    dict with keys matching the existing critique_output schema:
        verdict:       "accept" | "revise" | "reject"
        contradicted:  bool
        notes:         str
        challenges:    list[Challenge]
        rounds:        int
        perturbation_type: str | None
    """
    # Build evidence block list for critic context (hyper-truncated window)
    cited_blocks: list[dict[str, Any]] = []
    for bid in (evidence_block_ids or []):
        blk = doc_graph.block(bid)
        if blk is not None and blk.text:
            cited_blocks.append({"id": bid, "text": blk.text})

    # Build axis dict for critic context
    axis_dict: dict[str, Any] = {}
    if axis_tuple is not None:
        try:
            for attr in ("value", "column_label", "row_label", "unit", "source"):
                v = getattr(axis_tuple, attr, None)
                if v is not None:
                    axis_dict[attr] = v
        except Exception:
            pass
    # Supplement with the Proposer's own output
    if not axis_dict.get("value"):
        axis_dict["value"] = str(proposed.get("value") or "")

    # Optional perturbation injection (30% during training cycles)
    perturbation_type: str | None = None
    if perturbation_rate > 0 and random.random() < perturbation_rate:
        try:
            from extract_policy.perturbation import apply_perturbation
            perturbed, perturbation_type = apply_perturbation(axis_dict)
            axis_dict = perturbed
            logger.debug(
                "review_graph: injected perturbation %s for %s/%s",
                perturbation_type,
                proposed.get("doc_id", "?"),
                field.name if hasattr(field, "name") else "?",
            )
        except Exception as exc:
            logger.debug("perturbation injection failed (skipping): %s", exc)

    # Extract field metadata for specialist hints
    unit_aliases: list[str] = []
    declared_unit = getattr(field, "unit", "") or ""
    if declared_unit:
        unit_aliases.append(declared_unit)
    extra_aliases = getattr(field, "unit_aliases", None) or []
    unit_aliases.extend(a for a in extra_aliases if a and a not in unit_aliases)

    # If the Proposer returned null status, skip review — nothing to verify
    prop_status = str(proposed.get("status", "null_unresolved")).lower()
    if prop_status in ("null_inferred", "null_unresolved"):
        return {
            "verdict": "accept",
            "contradicted": False,
            "notes": "proposer returned null — review skipped",
            "challenges": [],
            "rounds": 0,
            "perturbation_type": None,
        }

    # Run specialist review for fields with axis context.
    phys = getattr(field, "physical_type", "")
    is_numeric = phys in ("float64", "int64", "decimal")
    # Temporal guard only fires for time-series float64 fields.
    # int64 here encodes boolean flags (0/1) — year rows are absent.
    is_timeseries = phys in ("float64", "decimal")
    if not axis_dict:
        return {
            "verdict": "accept",
            "contradicted": False,
            "notes": "review skipped (no axis context)",
            "challenges": [],
            "rounds": 0,
            "perturbation_type": None,
        }

    all_challenges: list[Challenge] = []
    escalation_log: list[dict] = []
    rounds = 0
    field_label = field.name if hasattr(field, "name") else str(field)
    schema_label = (getattr(field, "label", None) or field_label).strip()
    field_mode = _field_mode(field)
    field_kws   = _field_keywords(field)

    # ── Dynamic specialist descriptions for the banner (field-type aware) ───
    if field_mode == "numeric":
        axis_desc  = "col/row/unit labels present verbatim in cited blocks?"
        disamb_desc = f"is '{schema_label}' isolated, not a combined/equity aggregate?"
        tguard_desc = f"does the row year match reporting year? (float64 timeseries)"
        unit_desc  = f"unit consistent with schema? ({unit_aliases[0] if unit_aliases else 'no unit'})"
    elif field_mode == "flag":
        kw_str = ", ".join(field_kws[:3]) if field_kws else schema_label
        axis_desc  = f"field keywords present in cited block? ({kw_str})"
        disamb_desc = f"is citation specifically about '{schema_label}', not a related topic?"
        tguard_desc = "skip — boolean flag, no year row expected"
        unit_desc  = "skip — no unit for flag field"
    else:
        axis_desc  = "cited text reads as verbatim quote, not paraphrase?"
        disamb_desc = f"quote specifically addresses '{schema_label}'?"
        tguard_desc = "skip — text field"
        unit_desc  = "skip — no unit for text field"

    # ── Axis candidate escalation state ─────────────────────────────────────
    # axis_candidates_list holds ALL pre-filtered candidates from the scout.
    # current_axis_idx tracks which one we're currently using in axis_dict.
    # When a round is challenged and a next candidate exists, we switch to it
    # rather than retrying the same wrong spatial frame.
    axis_candidates_list: list[object] = list(axis_candidates or [])
    current_axis_idx: int = 0
    # critic_challenges: challenges passed to specialists — reset on escalation
    # so the new candidate starts with a clean slate.
    critic_challenges: list[Challenge] = []

    # ── Banner ──────────────────────────────────────────────────────────────
    col  = axis_dict.get("column_label", "?") or "?"
    row  = axis_dict.get("row_label",    "?") or "?"
    unit = axis_dict.get("unit",         "?") or "?"
    val  = str(axis_dict.get("value",    "?"))
    src  = axis_dict.get("source",       "?") or "?"
    n_cands = len(axis_candidates_list)
    logger.info("┌─ REVIEW  %s  [%s]", schema_label, field_mode)
    logger.info("│  proposed : %-20s  source=%s  cited_blocks=%d", val[:40], src, len(cited_blocks))
    if field_mode == "numeric":
        logger.info("│  axis     : col=%-30s  row=%-20s  unit=%s", col[:30], row[:20], unit[:20])
    if n_cands > 1:
        logger.info("│  candidates: %d pre-filtered axis tuples available for escalation", n_cands)
    if perturbation_type:
        logger.info("│  ⚡ perturbation=%s applied (SPC training mode)", perturbation_type)
    _schema_unit = str(getattr(field, "unit", "") or "") if field is not None else ""
    logger.info("│  specialists (parallel):")
    logger.info("│    AXIS_AUDITOR   — %s", axis_desc)
    logger.info("│    DISAMBIGUATION — %s", disamb_desc)
    logger.info("│    TEMPORAL_GUARD — %s", tguard_desc)
    logger.info("│    UNIT_VALIDATOR — %s", unit_desc)
    logger.info("│    SCALE_RESOLVER — unit conversion math (numeric only)")

    for round_num in range(1, max_rounds + 1):
        rounds = round_num

        logger.info("│  ── round %d / %d ──────────────────────────────────────────", round_num, max_rounds)

        # Fire all 5 specialists in parallel (field-aware)
        results = await asyncio.gather(
            _axis_auditor(axis_dict, cited_blocks, critic_challenges, llm, label=field_label, field=field),
            _disambiguation_agent(axis_dict, cited_blocks, critic_challenges, llm, field),
            _temporal_guard(axis_dict, cited_blocks, critic_challenges, llm, reporting_year, is_numeric=is_timeseries),
            _unit_validator(axis_dict, cited_blocks, critic_challenges, llm, unit_aliases, field=field),
            _scale_resolver(axis_dict, cited_blocks, critic_challenges, llm, field=field, schema_unit=_schema_unit),
            return_exceptions=True,
        )

        new_challenges: list[Challenge] = []
        for r in results:
            if isinstance(r, Challenge):
                new_challenges.append(r)
            elif isinstance(r, Exception):
                logger.info("│   ! specialist error (treated as satisfied): %s", r)

        if not new_challenges:
            status_label = "accept"
            notes = f"all specialists satisfied after {round_num} round(s)"
            logger.info("└─ ✅ ACCEPT  — panel unanimous after round %d", round_num)
            break

        all_challenges.extend(new_challenges)

        if round_num >= max_rounds:
            status_label = "reject"
            agents_fired = sorted({c.agent for c in all_challenges})
            notes = (
                f"review escalated to null_unresolved after {round_num} round(s); "
                f"unresolved agents: {agents_fired}"
            )
            logger.info("└─ ❌ REJECT  — unresolved after %d round(s): %s", round_num, agents_fired)
            break

        # ── Axis candidate escalation ────────────────────────────────────────
        # When challenged and more pre-filtered candidates exist, switch to
        # the next candidate's axis context instead of retrying the same frame.
        # This resolves the "retry same wrong table" failure: the proposer may
        # have cited blocks from a table whose axis labels differ from the
        # top-ranked candidate — switching the axis context lets the auditors
        # re-validate the same cited blocks against a different axis frame.
        next_idx = current_axis_idx + 1
        if next_idx < len(axis_candidates_list):
            next_ax = axis_candidates_list[next_idx]
            new_axis_dict: dict[str, Any] = {}
            for attr in ("value", "column_label", "row_label", "unit", "source"):
                v = getattr(next_ax, attr, None)
                if v is not None:
                    new_axis_dict[attr] = v
            if not new_axis_dict.get("value"):
                new_axis_dict["value"] = str(proposed.get("value") or "")
            escalation_log.append({
                "from_idx": current_axis_idx,
                "from_col": axis_dict.get("column_label", ""),
                "from_row": axis_dict.get("row_label", ""),
                "challenges": [c.agent for c in new_challenges],
                "to_idx": next_idx,
                "to_col": new_axis_dict.get("column_label", ""),
                "to_row": new_axis_dict.get("row_label", ""),
            })
            current_axis_idx = next_idx
            axis_dict = new_axis_dict
            critic_challenges = []  # fresh context for new candidate
            logger.info(
                "│  ⟳  ESCALATE → candidate %d  col=%s  row=%s",
                next_idx,
                new_axis_dict.get("column_label", "?")[:35],
                new_axis_dict.get("row_label", "?")[:20],
            )
        else:
            # No more candidates — return revise so wonder can try wider search
            status_label = "revise"
            challenger_names = [c.agent for c in new_challenges]
            notes = (
                f"round {round_num}: {len(new_challenges)} challenge(s) from "
                f"{challenger_names}; no more axis candidates to try"
            )
            logger.info(
                "│  ↩  REVISE  — %d challenge(s), axis candidates exhausted",
                len(new_challenges),
            )
            break
    else:
        status_label = "accept"
        notes = "review loop exited without challenges"
        logger.info("└─ ✅ ACCEPT  — loop exited cleanly")

    # Map review status to critique_output verdict schema
    verdict = status_label  # "accept" | "revise" | "reject"
    contradicted = len(all_challenges) > 0

    # ── Counterfactual robustness probe (post-acceptance only) ───────────────
    # When the panel accepted the proposal, probe whether it would also correctly
    # REJECT abstract near-miss perturbations (year swap, scope combined, wrong
    # unit, prior candidate). This is the verifiable reward signal used for RLVR
    # trajectory export. Controlled by P2D_COUNTERFACTUAL_PROBE_RATE env var.
    cf_report_dict: dict[str, Any] = {}
    if verdict == "accept":
        try:
            import os as _os
            _probe_rate = float(_os.environ.get("P2D_COUNTERFACTUAL_PROBE_RATE", "0.25"))
            if _probe_rate > 0.0:
                from layout_extract.counterfactual_probe import run_counterfactual_probe
                _unit_aliases_list: list[str] = []
                if field is not None:
                    _unit_aliases_list = list(getattr(field, "unit_aliases", None) or [])
                _cf = await run_counterfactual_probe(
                    accepted_axis=axis_dict,
                    evidence_blocks=cited_blocks,
                    llm=llm,
                    field_id=field_label,
                    doc_id="",
                    reporting_year=reporting_year,
                    unit_aliases=_unit_aliases_list,
                    field=field,
                    axis_candidates=axis_candidates_list or None,
                    probe_rate=_probe_rate,
                )
                cf_report_dict = {
                    "robustness_score": _cf.robustness_score,
                    "probes": [
                        {
                            "type": p.perturbation_type,
                            "verdict": p.panel_verdict,
                            "rejecting_agents": p.rejecting_agents,
                        }
                        for p in _cf.probes
                    ],
                    "rlvr_entries": _cf.to_rlvr_entries(),
                }
                if _cf.probes:
                    escalation_log.append({
                        "type": "counterfactual_probe",
                        **cf_report_dict,
                    })
        except Exception as _ce:
            logger.debug("counterfactual probe error (non-fatal): %s", _ce)

    return {
        "verdict": verdict,
        "contradicted": contradicted,
        "notes": notes,
        "challenges": all_challenges,
        "rounds": rounds,
        "perturbation_type": perturbation_type,
        "escalation_log": escalation_log,
        "counterfactual_robustness": cf_report_dict.get("robustness_score", 1.0),
    }
