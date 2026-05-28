"""End-to-end orchestrator for one corpus run.

This is the glue that the T3 fitness suite and the Phase 8 scripts share.
It does not own any policy decisions — it samples from `PolicyStore` for
hop_radius and reads thresholds from the policy lookup. It does not own
any thresholds itself.

Pipeline shape (one run, per `run_id`):

  for each PDF:
    build_doc_graph  (skips encrypted / zero-block via CorpusIngestError)
    scout            (TOC primary, font-size fallback)
    bind_fields      (topology-agnostic BFS from anchors, hop_radius from bandit)
    field_chat       (per-field LangGraph: scout → propose → critique → finalize)

  drain wonder queue (asymmetric resolver, separate clean-context process semantics)

  for each (doc_id, field_id) with a finding:
    field_chat       (re-entrant, wonder_round bumped, finding_block_ids injected)

  persist slots, build CorpusGraph, congruency, health, sense_check
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import AbstractSet, Callable, Iterable, Literal, Mapping

from extract_policy.bandit import HopRadiusBandit
from extract_policy.policy_store import PolicyStore
from field_schema.budget import derive_evidence_budget
from layout_extract.context_budget import derive_window_budgets
from field_schema.contract import SchemaContract, SchemaField
from field_schema.dag import iter_waves
from layout_extract.concurrency import llm_semaphore, reset_llm_request_semaphore, set_llm_request_semaphore
from layout_extract.congruency import write_congruency_edges
from layout_extract.corpus_graph import CorpusGraph, merge_doc_graphs
from layout_extract.artifact_graph import build_text_artifact_doc_graph
from layout_extract.doc_graph import CorpusIngestError, DocGraph, build_doc_graph
from layout_extract.external_lookup import (
    ExternalLookupRequest,
    enqueue_request,
    iter_requests,
)
from layout_extract.field_chat import FieldChatState
from layout_extract.field_chat_graph import build_field_chat_graph, slot_from_state
from layout_extract.field_overlay import FieldBinding, bind_fields
from layout_extract.health import FieldPopulationReport, compute_field_health
from layout_extract.llm import LLMClient
from layout_extract.scout import ScoutResult, scout_doc
from layout_extract.sense_check import (
    write_minority_value_flags,
    write_section_context_flags,
)
from layout_extract.run_diagnostics import diagnostics_enabled, export_after_each_doc
from layout_extract.slot import FieldSlot
from layout_extract.slot_store import write_slots
from layout_extract.token_usage import llm_trace_ctx, push_llm_trace, reset_tracking
from layout_extract.wonder_resolver import drain_queue
from layout_extract.export_csv import to_legacy_csv, to_researcher_csv

logger = logging.getLogger(__name__)

# PDF stem → TSX ticker (optional `data/tsx_esg/ticker_map.json`); loaded lazily.
_TICKER_STEM_MAP: dict[str, str] | None = None


def _ticker_stem_lookup() -> dict[str, str]:
    global _TICKER_STEM_MAP
    if _TICKER_STEM_MAP is None:
        p = Path(__file__).resolve().parents[1] / "data" / "tsx_esg" / "ticker_map.json"
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                _TICKER_STEM_MAP = {
                    str(k): str(v) for k, v in raw.items() if k is not None and v is not None
                }
            except (json.JSONDecodeError, OSError, TypeError) as exc:
                logger.warning("ticker_map load failed (%s): %s", p, exc)
                _TICKER_STEM_MAP = {}
        else:
            _TICKER_STEM_MAP = {}
    return _TICKER_STEM_MAP


# structural-const: cold-start numeric-field prior spread
_NUMERIC_FIELD_PRIOR_STD: float = 0.8  # structural-const: prior spread
# structural-const: cold-start enum/bool prior spread
_ENUM_BOOL_FIELD_PRIOR_STD: float = 0.5  # structural-const: prior spread
ScheduleMode = Literal["doc_sequential", "corpus_wave"]


@dataclass
class DocRunResult:
    doc_id: str
    pdf_path: str
    doc_graph: DocGraph
    scout_result: ScoutResult
    binding: FieldBinding
    slots: list[FieldSlot] = field(default_factory=list)


@dataclass
class CorpusRunResult:
    run_id: str
    schema: SchemaContract
    state_root: Path
    docs: dict[str, DocRunResult] = field(default_factory=dict)
    failed_docs: list[tuple[str, str]] = field(default_factory=list)  # (pdf, reason)
    wonder_findings_count: int = 0
    external_lookup_request_count: int = 0
    corpus_graph: CorpusGraph | None = None
    population_reports: list[FieldPopulationReport] = field(default_factory=list)
    soft_filled_count: int = 0
    finalize_downgrade_count: int = 0
    null_inferred_promoted_to_wonder_count: int = 0
    rescued_by_wonder_count: int = 0


def _bandit_for_field(
    policy_store: PolicyStore,
    schema_field: SchemaField,
    *,
    seed: int,
) -> HopRadiusBandit:
    pol = policy_store.get(schema_field.name)
    bandit = policy_store.hop_radius_bandit_for(
        schema_field.name, max_radius=4, seed=seed
    )
    # Cold-start prior shift (non-persistent): schema-constrained numeric fields
    # usually need wider graph reach to bind nearby labels and values.
    if pol.runs_seen == 0 and not pol.bandit_alpha and not pol.bandit_beta:
        is_numeric = schema_field.physical_type in {"float64", "int64", "decimal"}
        has_unit = bool((schema_field.unit or "").strip())
        has_rule = schema_field.has_disambiguation_rule()
        has_dependencies = bool(schema_field.depends_on)
        requires_provenance = bool(schema_field.provenance_required)
        if is_numeric and (has_unit or has_rule or has_dependencies or requires_provenance):
            bandit.shift_prior(mean=3.0, std=_NUMERIC_FIELD_PRIOR_STD)
        elif schema_field.has_enum() or schema_field.physical_type == "bool":
            bandit.shift_prior(mean=1.5, std=_ENUM_BOOL_FIELD_PRIOR_STD)
    return bandit


class _PerFieldRadiusSampler:
    """Per-field sampler — returns one int per `bind_fields` call."""

    def __init__(self, policy_store: PolicyStore, fields: Iterable[SchemaField], seed: int) -> None:
        self._policy_store = policy_store
        self._field_by_name = {f.name: f for f in fields}
        self._bandits = {
            f.name: _bandit_for_field(policy_store, f, seed=seed + i)
            for i, f in enumerate(self._field_by_name.values())
        }
        self._fields = list(self._field_by_name)
        self._cursor = 0
        self._last_radius_by_field: dict[str, int] = {}

    def sample(self) -> int:
        # `bind_fields` iterates fields in the same order they were registered
        # in `field_anchor_map` (insertion-preserving dict). We mirror that
        # iteration with a cursor so each field gets its own bandit sample.
        if self._cursor >= len(self._fields):
            self._cursor = 0
        fname = self._fields[self._cursor]
        self._cursor += 1
        radius = self._bandits[fname].sample()
        sf = self._field_by_name.get(fname)
        if sf is not None:
            floor = self._policy_store.get(fname).min_sampled_hop_radius_floor(sf)
            if floor:
                radius = max(floor, int(radius))
        self._last_radius_by_field[fname] = radius
        return radius

    def feedback(self, field_id: str, slot: FieldSlot) -> None:
        """Intra-run update only (non-persistent): bias later docs in this run."""
        radius = self._last_radius_by_field.get(field_id)
        if radius is None:
            return
        if slot.status == "filled" and slot.evidence_block_ids:
            self._bandits[field_id].update(radius, success=True)
        elif slot.status == "null_unresolved":
            self._bandits[field_id].update(radius, success=False)

    def persist(self) -> None:
        for field_id, bandit in self._bandits.items():
            self._policy_store.persist_bandit(field_id, bandit)


def _doc_reporting_year(doc_graph: "DocGraph") -> int | None:
    """Extract the reporting year from a DocGraph without importing DocContext.

    Delegates to :func:`~layout_extract.doc_context._extract_reporting_year`
    when available; returns None on any failure so callers degrade gracefully.
    """
    try:
        from layout_extract.doc_context import _extract_reporting_year
        return _extract_reporting_year(doc_graph)
    except Exception:
        return None


@dataclass
class _DocExecutionState:
    doc_id: str
    pdf_path: str
    doc_graph: DocGraph
    scout_result: ScoutResult
    field_subgraphs: dict[str, object] = field(default_factory=dict)
    slots_by_field: dict[str, FieldSlot] = field(default_factory=dict)
    page_comprehension_cache: "object | None" = field(default=None, repr=False)
    signal_store: "object | None" = field(default=None, repr=False)


def _preseed_ticker_from_stem_map(doc_state: _DocExecutionState, schema: SchemaContract) -> None:
    """If schema has ``ticker`` and stem is listed in ``data/tsx_esg/ticker_map.json``, pre-fill."""
    if not any(f.name == "ticker" for f in schema.fields):
        return
    symbol = _ticker_stem_lookup().get(doc_state.doc_id)
    if not symbol:
        return
    doc_state.slots_by_field["ticker"] = FieldSlot(
        doc_id=doc_state.doc_id,
        field_id="ticker",
        value=symbol,
        confidence=1.0,
        status="filled",
        evidence_block_ids=(),
        extracted_at=datetime.now(timezone.utc).isoformat(),
    )


async def _run_one_field(
    *,
    sem,
    doc_graph: DocGraph,
    field_subgraph,
    schema_field: SchemaField,
    llm: LLMClient,
    state_root: str,
    run_id: str,
    schema_sha: str,
    wonder_round: int,
    finding_block_ids: list[str],
    policy_store: PolicyStore,
    peer_context: str = "",
    axis_tuple: object | None = None,
    axis_candidates: list[object] | None = None,
    reporting_year: int | None = None,
    page_comprehension_cache: "object | None" = None,
    signal_store: "object | None" = None,
) -> FieldSlot:
    scale = float(policy_store.evidence_budget_scale_for(schema_field.name))
    from layout_extract.runtime.config import get_settings as _get_settings

    _cfg = _get_settings()
    evidence_ceiling, completion_budget, _overhead = derive_window_budgets(
        _cfg.vllm_model_max_context_tokens
    )
    # Policy scale shrinks evidence only; never exceed derived window slice.
    schema_cap = derive_evidence_budget(schema_field)
    evidence_budget = max(
        200,
        min(evidence_ceiling, int(min(schema_cap, evidence_ceiling) * scale)),
    )

    state = FieldChatState(
        doc_id=doc_graph.doc_id,
        field_id=schema_field.name,
        run_id=run_id,
        schema_field={
            "name": schema_field.name,
            "type": schema_field.type,
            "physical_type": schema_field.physical_type,
        },
        evidence_budget_tokens=evidence_budget,
        finding_block_ids=list(finding_block_ids),
        wonder_round=wonder_round,
        max_wonder_rounds=1,
    )

    graph = build_field_chat_graph(
        doc_graph=doc_graph,
        field_subgraph=field_subgraph,
        schema_field=schema_field,
        llm=llm,
        state_root=state_root,
        schema_sha=schema_sha,
        peer_context=peer_context,
        evidence_budget_tokens=evidence_budget,
        completion_budget_tokens=completion_budget,
        axis_tuple=axis_tuple,
        axis_candidates=axis_candidates,
        reporting_year=reporting_year,
        page_comprehension_cache=page_comprehension_cache,
        signal_store=signal_store,
    )

    tk = push_llm_trace(doc_graph.doc_id, schema_field.name, "contributor")
    try:
        final_state_dict = await graph.ainvoke(state)
    finally:
        llm_trace_ctx.reset(tk)

    final_state = FieldChatState(
        doc_id=state.doc_id,
        field_id=state.field_id,
        run_id=state.run_id,
        schema_field=state.schema_field,
        evidence_budget_tokens=state.evidence_budget_tokens,
        prior_traversals=list(final_state_dict.get("prior_traversals", state.prior_traversals)),
        prior_reasoning_traces=list(
            final_state_dict.get("prior_reasoning_traces", state.prior_reasoning_traces)
        ),
        prior_hypotheses=list(final_state_dict.get("prior_hypotheses", state.prior_hypotheses)),
        finding_block_ids=list(state.finding_block_ids),
        current_hypothesis=str(final_state_dict.get("current_hypothesis", "")),
        current_confidence=float(final_state_dict.get("current_confidence", 0.0)),
        contradiction_flags=list(
            final_state_dict.get("contradiction_flags", state.contradiction_flags)
        ),
        final_value=final_state_dict.get("final_value"),
        final_status=str(final_state_dict.get("final_status") or "null_unresolved"),
        final_evidence_block_ids=list(final_state_dict.get("final_evidence_block_ids", [])),
        hop_count=int(final_state_dict.get("hop_count", 0)),
        wonder_round=wonder_round,
        max_wonder_rounds=state.max_wonder_rounds,
        wonder_enqueued=bool(final_state_dict.get("wonder_enqueued", False)),
    )
    return slot_from_state(
        final_state,
        policy_hop_radius=field_subgraph.hop_radius_used,
        wonder_enqueued_round0=bool(final_state_dict.get("wonder_enqueued", False)),
    )


def _synthetic_slot_for_doc(
    doc_id: str,
    field: SchemaField,
    *,
    status: str,
    value,
) -> FieldSlot:
    return FieldSlot(
        doc_id=doc_id,
        field_id=field.name,
        value=value,
        confidence=1.0,
        status=status,  # type: ignore[arg-type]
        evidence_block_ids=(),
        reasoning_trace_id=f"{doc_id}/{field.name}.jsonl",
        hop_count=0,
        wonder_round=0,
        precision=1.0,
        recall=1.0 if status == "filled" else 0.25,  # policy-param: synthetic slot fallback recall
        policy_hop_radius=0,
        wonder_triggered_post_round0=False,
        mesh_final_role="contributor",
    )


def _dependency_blocks(
    field: SchemaField, slots_by_field: dict[str, FieldSlot]
) -> bool:
    for dep in field.depends_on:
        dslot = slots_by_field.get(dep)
        if dslot is None:
            return True
        if dslot.status in {"null_unresolved", "external_needed"}:
            return True
        if dslot.value in (None, 0, 0.0, "0", False, "no", "n", "N"):
            if dslot.status == "null_inferred" and dslot.evidence_block_ids:
                return False
            return True
    return False


def _try_calculate(
    doc_id: str,
    field: SchemaField,
    slots_by_field: dict[str, FieldSlot],
) -> FieldSlot:
    f = (field.formula or "").strip().lower()
    if not f:
        return _synthetic_slot_for_doc(doc_id, field, status="null_inferred", value=None)
    # lightweight deterministic formulas only; no hardcoded domain thresholds.
    if "/" in f:
        lhs, rhs = [p.strip() for p in f.split("/", 1)]
        a = slots_by_field.get(lhs)
        b = slots_by_field.get(rhs)
        if (
            a
            and b
            and isinstance(a.value, (int, float))
            and isinstance(b.value, (int, float))
            and float(b.value) != 0.0
        ):
            return _synthetic_slot_for_doc(
                doc_id, field, status="filled", value=float(a.value) / float(b.value)
            )
        return _synthetic_slot_for_doc(doc_id, field, status="null_inferred", value=None)
    if "+" in f:
        lhs, rhs = [p.strip() for p in f.split("+", 1)]
        a = slots_by_field.get(lhs)
        b = slots_by_field.get(rhs)
        if (
            a
            and b
            and isinstance(a.value, (int, float))
            and isinstance(b.value, (int, float))
        ):
            return _synthetic_slot_for_doc(
                doc_id, field, status="filled", value=float(a.value) + float(b.value)
            )
        return _synthetic_slot_for_doc(doc_id, field, status="null_inferred", value=None)
    return _synthetic_slot_for_doc(doc_id, field, status="null_inferred", value=None)


def _external_query_for(
    doc_id: str, field: SchemaField, slots_by_field: dict[str, FieldSlot]
) -> str:
    company_slot = slots_by_field.get("company_name")
    ticker_slot = slots_by_field.get("ticker")
    context: list[str] = []
    context.append(doc_id)
    if company_slot and company_slot.value:
        context.append(str(company_slot.value))
    if ticker_slot and ticker_slot.value:
        context.append(f"ticker {ticker_slot.value}")
    context.append(field.name)
    if field.description:
        context.append(field.description)
    return " | ".join(context)


def _prepare_doc_state_sync(
    *,
    pdf_path: Path,
    schema: SchemaContract,
    policy_store: PolicyStore,
    sampler: _PerFieldRadiusSampler,
    affinity_dir: "Path | None" = None,
) -> _DocExecutionState | tuple[None, str]:
    try:
        if pdf_path.suffix.lower() == ".pdf":
            doc_graph = build_doc_graph(pdf_path)
        else:
            doc_graph = build_text_artifact_doc_graph(pdf_path)
    except CorpusIngestError as exc:
        return None, exc.reason

    # Resolve search-envelope parameters per field.
    # Priority (highest → lowest):
    #   1. BO_ANCHOR_MAX_CANDIDATES / BO_AXIS_SCAN_X_TOL_PT env vars
    #      (set by bayesian_policy_optimizer.py during Optuna trials).
    #   2. Per-field SearchBandit posterior sample (Thompson sampling).
    #   3. Schema field default (anchor_max_candidates / axis_scan_x_tol_pt).
    import os as _os
    _bo_anc_global: int | None = int(_os.environ["BO_ANCHOR_MAX_CANDIDATES"]) if "BO_ANCHOR_MAX_CANDIDATES" in _os.environ else None
    _bo_xtol_global: int | None = int(_os.environ["BO_AXIS_SCAN_X_TOL_PT"]) if "BO_AXIS_SCAN_X_TOL_PT" in _os.environ else None

    field_search_overrides: dict[str, dict[str, int]] = {}
    for _f in schema.fields:
        _pol = policy_store.get(_f.name)
        _params = _pol.resolve_search_params(_f) if _pol is not None else {}
        if _bo_anc_global is not None:
            _params["anchor_max_candidates"] = _bo_anc_global
        if _bo_xtol_global is not None:
            _params["axis_scan_x_tol_pt"] = _bo_xtol_global
        if _params:
            field_search_overrides[_f.name] = _params

    scout_result = scout_doc(
        doc_graph,
        schema.fields,
        affinity_dir=affinity_dir,
        field_search_overrides=field_search_overrides,
    )
    initial_field_subgraphs: dict[str, object] = {}
    initial_binding = bind_fields(
        doc_graph=doc_graph,
        field_anchor_map=scout_result.field_anchor_map,
        radius_sampler=sampler,
        policy_lookup=policy_store.get,
    )
    for fs in initial_binding.bindings:
        initial_field_subgraphs[fs.field_id] = fs

    # Warm the page-comprehension cache with deterministic data (no LLM).
    # LLM enrichment runs lazily, per page, when _run_one_field first needs it.
    from layout_extract.page_comprehension import PageComprehensionCache as _PCC
    _pcc = _PCC()
    _pcc.warm_from_deterministic(doc_graph)

    return _DocExecutionState(
        doc_id=doc_graph.doc_id,
        pdf_path=str(pdf_path),
        doc_graph=doc_graph,
        scout_result=scout_result,
        field_subgraphs=initial_field_subgraphs,
        page_comprehension_cache=_pcc,
    )


async def _prepare_doc_state(
    *,
    pdf_path: Path,
    schema: SchemaContract,
    policy_store: PolicyStore,
    sampler: _PerFieldRadiusSampler,
    affinity_dir: "Path | None" = None,
) -> _DocExecutionState | tuple[None, str]:
    """CPU-heavy ingest (PDF parse, scout, bind) off the event loop."""
    return await asyncio.to_thread(
        _prepare_doc_state_sync,
        pdf_path=pdf_path,
        schema=schema,
        policy_store=policy_store,
        sampler=sampler,
        affinity_dir=affinity_dir,
    )


def _slot_from_log(
    state_root: str,
    doc_id: str,
    field_id: str,
    run_id: str,
) -> FieldSlot | None:
    """Reconstruct a FieldSlot from an existing traversal log for resume.

    Returns None if no completed outcome exists for this (doc, field, run_id).
    """
    from layout_extract.traversal_log import load_run_filtered, log_path
    from layout_extract.slot import geometric_confidence

    p = log_path(state_root, doc_id, field_id)
    if not p.exists():
        return None
    _hdr, steps, outcome = load_run_filtered(p, run_id=run_id)
    if outcome is None:
        return None

    status = outcome.get("status", "null_unresolved")
    value = outcome.get("value")
    evidence_block_ids = tuple(outcome.get("evidence_block_ids") or [])
    hop_count = int(outcome.get("hop_count", 0))
    wonder_round = int(outcome.get("wonder_round", 0))
    salvage_flags = tuple(outcome.get("salvage_flags") or [])
    finalize_downgraded = bool(outcome.get("finalize_downgraded", False))
    promoted = bool(outcome.get("promoted_null_inferred_to_wonder", False))
    final_at = str(outcome.get("final_at", ""))

    # Confidence: prefer stored value, fall back to last step record.
    confidence = float(outcome.get("confidence") or 0.0)
    if confidence == 0.0 and steps:
        confidence = float(steps[-1].get("confidence") or 0.0)

    # Reconstruct precision/recall proxies consistent with slot_from_state.
    if status == "filled" and evidence_block_ids:
        precision = max(0.0, min(1.0, confidence))
        recall = min(1.0, len(evidence_block_ids) / max(1, 3))
    elif status == "null_inferred":
        precision = max(0.0, min(1.0, confidence))
        recall = 1.0
    else:
        precision = max(0.0, min(1.0, confidence))
        recall = min(confidence, 0.35)
    conf = geometric_confidence(precision, recall)

    return FieldSlot(
        doc_id=doc_id,
        field_id=field_id,
        value=value,
        confidence=float(conf),
        status=status,  # type: ignore[arg-type]
        evidence_block_ids=evidence_block_ids,
        reasoning_trace_id=f"{doc_id}/{field_id}.jsonl",
        hop_count=hop_count,
        wonder_round=wonder_round,
        extracted_at=final_at,
        precision=precision,
        recall=recall,
        salvage_flags=salvage_flags,
        finalize_downgraded=finalize_downgraded,
        promoted_null_inferred_to_wonder=promoted,
    )


def _build_peer_context_by_field(
    doc_states: list[_DocExecutionState],
    schema: SchemaContract,
    wave_field_ids: list[str],
) -> dict[str, str]:
    """Compact calibration string per field from completed peer slots.

    Only fields that have been resolved by at least one peer doc produce a
    non-empty entry. The summary is injected into the propose prompt at
    graph-construction time as a closure variable — it is never stored on
    FieldChatState (per doc-local contract).
    """
    from collections import Counter

    field_by_name = {f.name: f for f in schema.fields}
    ctx: dict[str, str] = {}
    for field_id in wave_field_ids:
        sf = field_by_name.get(field_id)
        if sf is None:
            continue
        filled_values = [
            ds.slots_by_field[field_id].value
            for ds in doc_states
            if field_id in ds.slots_by_field
            and ds.slots_by_field[field_id].status == "filled"
            and ds.slots_by_field[field_id].value is not None
        ]
        n = len(filled_values)
        if n == 0:
            continue
        if sf.physical_type in {"float64", "int64", "decimal"}:
            try:
                nums = sorted(float(v) for v in filled_values)
                lo, hi, med = nums[0], nums[-1], nums[len(nums) // 2]
                ctx[field_id] = (
                    f"Peer calibration ({n} docs): range {lo:g}–{hi:g}, "
                    f"median ~{med:g}. Flag if your extraction differs >2× from this range."
                )
            except (ValueError, TypeError):
                pass
        elif sf.enum:
            dist = Counter(str(v) for v in filled_values)
            top_str = ", ".join(f"{v}={c}" for v, c in dist.most_common(3))
            ctx[field_id] = f"Peer calibration ({n} docs): distribution {top_str}."
        elif sf.physical_type == "text":
            ctx[field_id] = f"Peer calibration: {n} of {len(doc_states)} docs filled this field."
    return ctx


async def _run_wave_for_doc(
    *,
    doc_state: _DocExecutionState,
    wave: list[str],
    schema: SchemaContract,
    schema_sha: str,
    llm: LLMClient,
    sem,
    policy_store: PolicyStore,
    state_root: str,
    run_id: str,
    sampler: _PerFieldRadiusSampler,
    resume: bool = False,
    peer_context_by_field: dict[str, str] | None = None,
) -> None:
    field_by_name = {f.name: f for f in schema.fields}
    wave_anchor_map: dict[str, list[str]] = {
        field_id: list(doc_state.scout_result.field_anchor_map.get(field_id, []))
        for field_id in wave
    }
    wave_binding = bind_fields(
        doc_graph=doc_state.doc_graph,
        field_anchor_map=wave_anchor_map,
        radius_sampler=sampler,
        policy_lookup=policy_store.get,
    )
    for fs in wave_binding.bindings:
        doc_state.field_subgraphs[fs.field_id] = fs

    tasks: list = []
    task_field_ids: list[str] = []
    for field_id in wave:
        f = field_by_name[field_id]
        _existing = doc_state.slots_by_field.get(field_id)
        if (
            field_id == "ticker"
            and _existing is not None
            and _existing.status == "filled"
            and float(_existing.confidence) >= 0.999
        ):
            sampler.feedback(field_id, _existing)
            continue
        if f.depends_on and _dependency_blocks(f, doc_state.slots_by_field):
            doc_state.slots_by_field[field_id] = _synthetic_slot_for_doc(
                doc_state.doc_id, f, status="null_inferred", value=None
            )
            continue
        if f.external_lookup_enabled:
            # Deferred by contract to external evidence tier.
            doc_state.slots_by_field[field_id] = _synthetic_slot_for_doc(
                doc_state.doc_id, f, status="external_needed", value=None
            )
            req = ExternalLookupRequest(
                run_id=run_id,
                doc_id=doc_state.doc_id,
                field_id=field_id,
                schema_field_description=f.description,
                query=_external_query_for(doc_state.doc_id, f, doc_state.slots_by_field),
                priority=1.0 if f.required else 0.5,  # policy-param: external priority
                evidence_hint=f.evidence_hint,
            )
            enqueue_request(state_root, req)
            continue
        if f.calculated:
            doc_state.slots_by_field[field_id] = _try_calculate(
                doc_state.doc_id, f, doc_state.slots_by_field
            )
            continue

        if resume:
            cached = _slot_from_log(state_root, doc_state.doc_id, field_id, run_id)
            if cached is not None:
                doc_state.slots_by_field[field_id] = cached
                sampler.feedback(field_id, cached)
                continue

        fs = doc_state.field_subgraphs.get(field_id)
        if fs is None:
            doc_state.slots_by_field[field_id] = _synthetic_slot_for_doc(
                doc_state.doc_id, f, status="null_unresolved", value=None
            )
            continue
        # Thread parent evidence into child agents: blocks that grounded the
        # parent's answer are the highest-signal starting point for dependent
        # fields (e.g. the blocks proving nature_flag=1 are where nature_exact_quote lives).
        parent_block_ids: list[str] = []
        for dep in f.depends_on:
            dep_slot = doc_state.slots_by_field.get(dep)
            if dep_slot and dep_slot.evidence_block_ids:
                parent_block_ids.extend(dep_slot.evidence_block_ids)

        task_field_ids.append(field_id)
        tasks.append(
            _run_one_field(
                sem=sem,
                doc_graph=doc_state.doc_graph,
                field_subgraph=fs,
                schema_field=f,
                llm=llm,
                state_root=state_root,
                run_id=run_id,
                schema_sha=schema_sha,
                wonder_round=0,
                finding_block_ids=parent_block_ids,
                policy_store=policy_store,
                peer_context=(peer_context_by_field or {}).get(field_id, ""),
                axis_tuple=doc_state.scout_result.field_axis_map.get(field_id),
                axis_candidates=doc_state.scout_result.field_axis_candidates.get(field_id),
                reporting_year=_doc_reporting_year(doc_state.doc_graph),
                page_comprehension_cache=doc_state.page_comprehension_cache,
                signal_store=doc_state.signal_store,
            )
        )
    if tasks:
        new_slots = list(await asyncio.gather(*tasks))
        for fid, slot in zip(task_field_ids, new_slots):
            doc_state.slots_by_field[fid] = slot
            sampler.feedback(fid, slot)
            # Update search-envelope bandits with extraction outcome.
            # "success" = any filled slot; "failure" = null_unresolved.
            # The bandit never sees document content — only the binary outcome.
            _pol = policy_store.get(fid)
            if _pol is not None and (
                _pol.last_anchor_max_candidates is not None
                or _pol.last_axis_scan_x_tol_pt is not None
            ):
                _success = getattr(slot, "status", "") == "filled"
                _pol.update_search_bandits(_success)
                policy_store.put(_pol)


def _doc_result_from_state(
    doc_state: _DocExecutionState,
    schema: SchemaContract,
) -> DocRunResult:
    bindings = tuple(
        doc_state.field_subgraphs[f.name]
        for f in schema.fields
        if f.name in doc_state.field_subgraphs
    )
    slots = [
        doc_state.slots_by_field[f.name]
        for f in schema.fields
        if f.name in doc_state.slots_by_field
    ]
    return DocRunResult(
        doc_id=doc_state.doc_id,
        pdf_path=doc_state.pdf_path,
        doc_graph=doc_state.doc_graph,
        scout_result=doc_state.scout_result,
        binding=FieldBinding(doc_id=doc_state.doc_id, bindings=bindings),
        slots=slots,
    )


async def run_doc(
    *,
    pdf_path: Path,
    schema: SchemaContract,
    schema_sha: str,
    llm: LLMClient,
    sem,
    policy_store: PolicyStore,
    state_root: str,
    run_id: str,
    sampler: _PerFieldRadiusSampler,
    resume: bool = False,
    affinity_dir: "Path | None" = None,
    prepared: _DocExecutionState | None = None,
    signal_store: "object | None" = None,
) -> DocRunResult | tuple[None, str]:
    if prepared is None:
        prepared = await _prepare_doc_state(
            pdf_path=pdf_path,
            schema=schema,
            policy_store=policy_store,
            sampler=sampler,
            affinity_dir=affinity_dir,
        )
    if isinstance(prepared, tuple):
        return prepared
    doc_state = prepared
    if signal_store is not None:
        doc_state.signal_store = signal_store
    _preseed_ticker_from_stem_map(doc_state, schema)
    for wave in iter_waves(schema):
        await _run_wave_for_doc(
            doc_state=doc_state,
            wave=list(wave),
            schema=schema,
            schema_sha=schema_sha,
            llm=llm,
            sem=sem,
            policy_store=policy_store,
            state_root=state_root,
            run_id=run_id,
            sampler=sampler,
            resume=resume,
        )

    return _doc_result_from_state(doc_state, schema)


async def _wonder_round(
    *,
    schema: SchemaContract,
    schema_sha: str,
    llm: LLMClient,
    sem,
    policy_store: PolicyStore,
    state_root: str,
    run_id: str,
    docs: dict[str, DocRunResult],
    sampler: _PerFieldRadiusSampler,
    wonder_locked_field_ids: Mapping[str, AbstractSet[str]] | None = None,
) -> tuple[int, int]:
    """Drain the queue, then re-invoke field_chat for any (doc_id, field_id)
    that received a finding. Returns the number of findings written.
    """
    doc_graphs = {doc_id: dr.doc_graph for doc_id, dr in docs.items()}
    findings = await drain_queue(
        state_root=state_root,
        run_id=run_id,
        doc_graphs=doc_graphs,
        schema=schema,
        llm=llm,
    )
    if not findings:
        return 0, 0

    by_target: dict[tuple[str, str], list[str]] = {}
    for f in findings:
        by_target.setdefault((f.doc_id, f.field_id), []).extend(f.block_ids)

    tasks = []
    targets: list[tuple[str, str]] = []
    _locks = wonder_locked_field_ids or {}
    for (doc_id, field_id), block_ids in by_target.items():
        if field_id in _locks.get(doc_id, frozenset()):
            continue
        dr = docs.get(doc_id)
        if dr is None:
            continue
        try:
            sf = schema.by_name(field_id)
        except KeyError:
            continue
        fs = dr.binding.by_field(field_id)
        if fs is None:
            continue
        targets.append((doc_id, field_id))
        _doc_state_for_wonder = None
        for _ds in getattr(_run_one_field, "_doc_states", {}).values():
            if getattr(_ds, "doc_id", None) == doc_id:
                _doc_state_for_wonder = _ds
                break
        tasks.append(
            _run_one_field(
                sem=sem,
                doc_graph=dr.doc_graph,
                field_subgraph=fs,
                schema_field=sf,
                llm=llm,
                state_root=state_root,
                run_id=run_id,
                schema_sha=schema_sha,
                wonder_round=1,
                finding_block_ids=list(block_ids),
                policy_store=policy_store,
                axis_tuple=dr.scout_result.field_axis_map.get(field_id),
                axis_candidates=dr.scout_result.field_axis_candidates.get(field_id),
                reporting_year=_doc_reporting_year(dr.doc_graph),
                page_comprehension_cache=(
                    getattr(_doc_state_for_wonder, "page_comprehension_cache", None)
                    if _doc_state_for_wonder else None
                ),
                signal_store=getattr(_doc_state_for_wonder, "signal_store", None),
            )
        )

    new_slots = await asyncio.gather(*tasks)
    rescued_by_wonder = 0
    for (doc_id, field_id), slot in zip(targets, new_slots):
        dr = docs[doc_id]
        prior_slot = next((s for s in dr.slots if s.field_id == field_id), None)
        if prior_slot is not None and prior_slot.status != "filled" and slot.status == "filled":
            rescued_by_wonder += 1
        # Preserve confident round-0 fills: do not replace with null / failed wonder.
        if (
            prior_slot is not None
            and prior_slot.status == "filled"
            and float(prior_slot.confidence) >= 0.3
            and slot.status != "filled"
        ):
            import logging

            logging.getLogger(__name__).warning(
                "wonder nullified filled: %s/%s (prior_conf=%.2f)",
                doc_id,
                field_id,
                float(prior_slot.confidence),
            )
            continue
        # Replace the wonder_round=0 slot with the wonder_round=1 slot
        dr.slots = [s for s in dr.slots if s.field_id != field_id] + [slot]
        sampler.feedback(field_id, slot)

    return len(findings), rescued_by_wonder


def _clear_run_artifacts(state_root: Path, run_id: str) -> None:
    """Idempotency: delete all per-run derived artifacts before re-execution.

    The runner writes wonder requests, findings, slots, and traversal
    logs into directories under `state_root`. When a re-run uses the
    same `state_root` (e.g. T3_KEEP_STATE=1 + T3_RUN_ID=<existing>),
    leftover queue entries from the previous invocation pollute the
    current run's audit (e.g. wonder requests get re-drained from a
    previous round-0 state that the current run no longer matches).

    Policies are NOT cleared — those persist across runs by design.
    """
    import shutil
    for sub in ("slots", "findings"):
        p = state_root / sub
        if p.is_dir():
            shutil.rmtree(p)
    for sub in ("wonder_queue", "field_chat", "scout", "external_lookup_queue", "external_findings"):
        p = state_root / sub / run_id
        if p.is_dir():
            shutil.rmtree(p)
    # field_chat logs live at state_root/field_chat/<doc>/<field>.jsonl
    # (run_id lives in headers, not the path) — clear them all so the
    # re-run starts from a clean traversal log.
    fc = state_root / "field_chat"
    if fc.is_dir():
        shutil.rmtree(fc)


def _rebuild_corpus_state(
    *,
    result: CorpusRunResult,
    policy_store: PolicyStore,
) -> None:
    all_slots: list[FieldSlot] = []
    for dr in result.docs.values():
        all_slots.extend(dr.slots)
    corpus = merge_doc_graphs(result.schema, all_slots)
    write_congruency_edges(corpus, policy_lookup=policy_store)
    result.population_reports = compute_field_health(corpus, gap_floor_lookup=policy_store)
    write_minority_value_flags(corpus)
    write_section_context_flags(
        corpus, doc_graphs={d: dr.doc_graph for d, dr in result.docs.items()}
    )
    result.corpus_graph = corpus


def _interim_wave_rewards(result: CorpusRunResult) -> dict[str, float]:
    if result.corpus_graph is None:
        return {}
    from extract_policy.reward import field_reward

    return {
        field_id: float(field_reward(result.corpus_graph, field_id))
        for field_id in result.corpus_graph.field_ids()
    }


async def run_corpus(
    *,
    pdfs: list[Path],
    schema: SchemaContract,
    schema_sha: str,
    state_root: str | Path,
    run_id: str,
    policy_store: PolicyStore | None = None,
    llm: LLMClient | None = None,
    max_concurrent: int | None = None,
    sampler_seed: int = 0,
    schedule_mode: ScheduleMode = "doc_sequential",
    resume: bool = False,
    on_doc_complete: Callable[[str, DocRunResult], None] | None = None,
    skip_wonder: bool = False,
    affinity_dir: "Path | None" = None,
    prepared_doc: _DocExecutionState | None = None,
    sampler: _PerFieldRadiusSampler | None = None,
    wonder_locked_field_ids: Mapping[str, AbstractSet[str]] | None = None,
) -> CorpusRunResult:
    """Run the full pipeline end-to-end for one corpus and one run_id.

    When ``resume=True`` the run reuses an existing state directory: previously
    completed field JSONL logs are loaded from disk instead of re-running the
    LLM, and the wonder/findings queues are NOT cleared so unprocessed wonder
    requests from the prior session are drained first.

    When ``skip_wonder=True`` the wonder round is bypassed entirely.  Use this
    in online per-doc mode where the wonder drain is deferred to the end of the
    full epoch (after all PDFs have been processed with the evolved policy).
    """
    state_root_p = Path(state_root)
    state_root_p.mkdir(parents=True, exist_ok=True)
    reset_tracking()
    if not resume:
        _clear_run_artifacts(state_root_p, run_id)
    policy_store = policy_store or PolicyStore(state_root_p / "policies")
    llm = llm or LLMClient()
    sem = llm_semaphore(max_concurrent)
    sem_token = set_llm_request_semaphore(sem)

    result = CorpusRunResult(run_id=run_id, schema=schema, state_root=state_root_p)
    active_sampler = sampler or _PerFieldRadiusSampler(
        policy_store, schema.fields, seed=sampler_seed
    )

    try:
        return await _run_corpus_body(
            pdfs=pdfs,
            schema=schema,
            schema_sha=schema_sha,
            state_root_p=state_root_p,
            run_id=run_id,
            policy_store=policy_store,
            llm=llm,
            sem=sem,
            sampler=active_sampler,
            schedule_mode=schedule_mode,
            resume=resume,
            on_doc_complete=on_doc_complete,
            skip_wonder=skip_wonder,
            affinity_dir=affinity_dir,
            prepared_doc=prepared_doc,
            result=result,
            wonder_locked_field_ids=wonder_locked_field_ids,
        )
    finally:
        reset_llm_request_semaphore(sem_token)


async def _run_corpus_body(
    *,
    pdfs: list[Path],
    schema: SchemaContract,
    schema_sha: str,
    state_root_p: Path,
    run_id: str,
    policy_store: PolicyStore,
    llm: LLMClient,
    sem,
    sampler: _PerFieldRadiusSampler,
    schedule_mode: ScheduleMode,
    resume: bool,
    on_doc_complete: Callable[[str, DocRunResult], None] | None,
    skip_wonder: bool,
    affinity_dir: "Path | None",
    prepared_doc: _DocExecutionState | None,
    result: CorpusRunResult,
    wonder_locked_field_ids: Mapping[str, AbstractSet[str]] | None = None,
) -> CorpusRunResult:
    # Corpus-level signal store — shared across all documents in this run.
    # Signals written by earlier documents are immediately available as
    # attention context for later documents (cross-doc memory).
    from layout_extract.signal_store import SignalStore as _SS
    _corpus_signal_store = _SS(state_root_p / "signals")
    logger.info("signal_store: %d prior signals loaded", _corpus_signal_store.size())

    if schedule_mode == "doc_sequential":
        for idx, pdf in enumerate(pdfs):
            prepared = prepared_doc if idx == 0 else None
            if prepared is not None:
                prepared.signal_store = _corpus_signal_store
            outcome = await run_doc(
                pdf_path=pdf,
                schema=schema,
                schema_sha=schema_sha,
                llm=llm,
                sem=sem,
                policy_store=policy_store,
                state_root=str(state_root_p),
                run_id=run_id,
                sampler=sampler,
                resume=resume,
                affinity_dir=affinity_dir,
                prepared=prepared,
                signal_store=_corpus_signal_store,
            )
            if isinstance(outcome, DocRunResult):
                result.docs[outcome.doc_id] = outcome
                # Eager write: slot store is live-queryable during a long run.
                # Wonder may update some slots later; those get re-written at
                # end of run_corpus. The fast_export path reads from here.
                write_slots(state_root_p, outcome.doc_id, outcome.slots)
                if on_doc_complete is not None:
                    on_doc_complete(outcome.doc_id, outcome)
                if diagnostics_enabled():
                    export_after_each_doc(
                        state_root=state_root_p,
                        run_id=run_id,
                        doc_result=outcome,
                    )
            else:
                _none, reason = outcome
                result.failed_docs.append((str(pdf), reason))
                logger.warning("doc ingest failed: %s (%s)", pdf, reason)
    elif schedule_mode == "corpus_wave":
        doc_states: list[_DocExecutionState] = []
        for pdf in pdfs:
            prepared = await _prepare_doc_state(
                pdf_path=pdf,
                schema=schema,
                policy_store=policy_store,
                sampler=sampler,
                affinity_dir=affinity_dir,
            )
            if isinstance(prepared, tuple):
                _none, reason = prepared
                result.failed_docs.append((str(pdf), reason))
                logger.warning("doc ingest failed: %s (%s)", pdf, reason)
                continue
            prepared.signal_store = _corpus_signal_store
            doc_states.append(prepared)
        # Peer context starts empty; populated from completed wave k before wave k+1.
        peer_ctx: dict[str, str] = {}
        for wave in iter_waves(schema):
            if not doc_states:
                break
            wave_list = list(wave)
            await asyncio.gather(
                *[
                    _run_wave_for_doc(
                        doc_state=doc_state,
                        wave=wave_list,
                        schema=schema,
                        schema_sha=schema_sha,
                        llm=llm,
                        sem=sem,
                        policy_store=policy_store,
                        state_root=str(state_root_p),
                        run_id=run_id,
                        sampler=sampler,
                        peer_context_by_field=peer_ctx,
                    )
                    for doc_state in doc_states
                ]
            )
            # Eager slot writes after each wave — write the full accumulated
            # slot picture so the file is always self-consistent (write_slots
            # opens in "w" mode; writing only the current wave would drop prior
            # waves from disk).
            for ds in doc_states:
                if ds.slots_by_field:
                    write_slots(state_root_p, ds.doc_id, list(ds.slots_by_field.values()))
            result.docs = {
                state.doc_id: _doc_result_from_state(state, schema)
                for state in doc_states
            }
            _rebuild_corpus_state(result=result, policy_store=policy_store)
            logger.info(
                "corpus_wave interim rewards (fields=%d)",
                len(_interim_wave_rewards(result)),
            )
            # Build peer context from this wave's results for the next wave.
            # Next-wave agents see what peer docs found before proposing.
            peer_ctx = _build_peer_context_by_field(doc_states, schema, wave_list)
        for doc_state in doc_states:
            if diagnostics_enabled():
                export_after_each_doc(
                    state_root=state_root_p,
                    run_id=run_id,
                    doc_result=_doc_result_from_state(doc_state, schema),
                )
    else:
        raise ValueError(f"Unknown schedule_mode={schedule_mode!r}")

    if not result.docs:
        return result

    result.external_lookup_request_count = sum(
        1 for _ in iter_requests(state_root_p, run_id)
    )

    if skip_wonder:
        result.wonder_findings_count = 0
        result.rescued_by_wonder_count = 0
    else:
        result.wonder_findings_count, result.rescued_by_wonder_count = await _wonder_round(
            schema=schema,
            schema_sha=schema_sha,
            llm=llm,
            sem=sem,
            policy_store=policy_store,
            state_root=str(state_root_p),
            run_id=run_id,
            docs=result.docs,
            sampler=sampler,
            wonder_locked_field_ids=wonder_locked_field_ids,
        )

    for doc_id, dr in result.docs.items():
        write_slots(state_root_p, doc_id, dr.slots)

    _rebuild_corpus_state(result=result, policy_store=policy_store)
    all_slots = [s for dr in result.docs.values() for s in dr.slots]
    result.soft_filled_count = sum(
        1 for s in all_slots if "SOFT_FILLED_LOW_GROUNDING" in s.salvage_flags
    )
    result.finalize_downgrade_count = sum(
        1 for s in all_slots if bool(getattr(s, "finalize_downgraded", False))
    )
    result.null_inferred_promoted_to_wonder_count = sum(
        1 for s in all_slots if bool(getattr(s, "promoted_null_inferred_to_wonder", False))
    )
    sampler.persist()

    return result


def finalize_run_csv(
    *,
    result: CorpusRunResult,
    out_path: str | Path | None = None,
) -> Path:
    """Write run-scoped legacy CSV as the terminal extraction artifact."""
    if result.corpus_graph is None:
        raise ValueError("Cannot export CSV without a built corpus graph")
    export_path = Path(out_path) if out_path is not None else result.state_root / "spatial_export.csv"
    return to_legacy_csv(
        corpus=result.corpus_graph,
        doc_graphs={doc_id: dr.doc_graph for doc_id, dr in result.docs.items()},
        out_path=export_path,
        labeled_headers=True,
    )


def finalize_researcher_csv(
    *,
    result: CorpusRunResult,
    out_path: str | Path | None = None,
) -> Path:
    """Write a human-readable researcher CSV alongside the machine export.

    One row per company, one column per field (value only), plus a ``pg``
    citation column for fields that require provenance. No pipeline metrics,
    no evidence quotes.
    """
    if result.corpus_graph is None:
        raise ValueError("Cannot export CSV without a built corpus graph")
    export_path = (
        Path(out_path) if out_path is not None else result.state_root / "results.csv"
    )
    return to_researcher_csv(
        corpus=result.corpus_graph,
        doc_graphs={doc_id: dr.doc_graph for doc_id, dr in result.docs.items()},
        out_path=export_path,
    )
