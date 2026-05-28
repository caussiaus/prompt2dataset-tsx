"""Wonder resolver — runs in a separate process from FieldAgent.

Asymmetric-context guarantee, structurally enforced:

  - This module IMPORTS only from `dataset_studio.layout_extract.wonder`,
    `dataset_studio.layout_extract.finding`, `dataset_studio.layout_extract.doc_graph`,
    `dataset_studio.layout_extract.quote`, `dataset_studio.layout_extract.llm`, and
    `dataset_studio.schema.contract`.
  - It MUST NOT import `dataset_studio.layout_extract.field_chat` or
    `dataset_studio.layout_extract.field_chat_graph`. Tests assert this via AST scan.

The resolver receives only the spatial_hint and the schema field. It has
no access to the originating hypothesis, prior_traversals, or
FieldChatState. It searches the doc graph for blocks whose text matches
the hint and writes a `FindingNode` back to the graph for the next
agent invocation.

State layout: state/findings/{doc_id}/{field_id}.jsonl
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from field_schema.contract import SchemaField, SchemaContract
from layout_extract.doc_graph import DocGraph
from layout_extract.finding import FindingNode
from layout_extract.llm import LLMClient
from layout_extract.token_usage import llm_trace_ctx, push_llm_trace
from layout_extract.wonder import WonderRequest, iter_queue

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")
_PAGE_RANGE_RE = re.compile(r"\bpages?\s+(\d+)(?:\s*[-–to]+\s*(\d+))?", re.IGNORECASE)
_OUTSIDE_RE = re.compile(r"\boutside\b", re.IGNORECASE)
# structural-const: max LLM-refined candidate IDs to keep from resolver filter
_MAX_KEEP_BLOCK_IDS: int = 8


def _extract_page_constraints(spatial_hint: str) -> tuple[set[int] | None, set[int]]:
    """Parse `spatial_hint` for an explicit page anchor and an "outside" exclusion.

    Returns (allowed_pages, excluded_pages). Either may be empty/None.
    Pages are 1-indexed in hints; the caller converts to BlockNode 0-indexed
    `page` attribute when filtering.
    """
    allowed: set[int] | None = None
    excluded: set[int] = set()
    matches = list(_PAGE_RANGE_RE.finditer(spatial_hint))
    if not matches:
        return None, excluded
    parsed: set[int] = set()
    for m in matches:
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) else lo
        for p in range(min(lo, hi), max(lo, hi) + 1):
            parsed.add(p)
    if _OUTSIDE_RE.search(spatial_hint):
        excluded = parsed
    else:
        allowed = parsed
    return allowed, excluded


def findings_dir(state_root: str | Path, doc_id: str) -> Path:
    return Path(state_root) / "findings" / doc_id


def findings_path(state_root: str | Path, doc_id: str, field_id: str) -> Path:
    return findings_dir(state_root, doc_id) / f"{field_id}.jsonl"


def write_finding(state_root: str | Path, finding: FindingNode) -> Path:
    p = findings_path(state_root, finding.doc_id, finding.field_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(finding.to_dict(), ensure_ascii=False) + "\n")
    return p


def load_findings(
    state_root: str | Path,
    *,
    doc_id: str,
    field_id: str,
    run_id: str | None = None,
) -> list[FindingNode]:
    p = findings_path(state_root, doc_id, field_id)
    if not p.exists():
        return []
    out: list[FindingNode] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            f = FindingNode.from_dict(rec)
            if run_id is None or f.run_id == run_id:
                out.append(f)
    return out


def _hint_tokens(hint: str, schema_field: SchemaField) -> set[str]:
    body = " ".join(
        [
            hint or "",
            schema_field.evidence_hint or "",
            schema_field.description or "",
            schema_field.name or "",
        ]
    )
    toks = {t.lower() for t in _TOKEN_RE.findall(body) if len(t) >= 3}
    if schema_field.enum:
        for v in schema_field.enum:
            for t in _TOKEN_RE.findall(str(v)):
                if len(t) >= 3:
                    toks.add(t.lower())
    return toks


def _candidate_blocks(
    doc_graph: DocGraph,
    request: WonderRequest,
    schema_field: SchemaField,
    *,
    excluded_block_ids: Iterable[str] = (),
    top_k: int = 16,
) -> list[str]:
    excluded = set(excluded_block_ids)
    tokens = _hint_tokens(request.spatial_hint, schema_field)
    if not tokens:
        return []

    # Spatial constraint pre-filter — without this, the resolver is just a
    # corpus-wide keyword search and the spatial hint carries no weight.
    allowed_pages, excluded_pages = _extract_page_constraints(request.spatial_hint)

    scored: list[tuple[int, str]] = []
    for blk in doc_graph.iter_blocks():
        if blk.id in excluded:
            continue
        page_1idx = blk.page + 1
        if allowed_pages is not None and page_1idx not in allowed_pages:
            continue
        if page_1idx in excluded_pages:
            continue
        text_tokens = {t.lower() for t in _TOKEN_RE.findall(blk.text) if len(t) >= 3}
        if not text_tokens:
            continue
        overlap = len(tokens & text_tokens)
        if overlap == 0:
            continue
        scored.append((overlap, blk.id))

    scored.sort(key=lambda kv: -kv[0])
    return [bid for _score, bid in scored[:top_k]]


async def resolve_request(
    request: WonderRequest,
    *,
    doc_graph: DocGraph,
    schema_field: SchemaField,
    state_root: str | Path,
    llm: LLMClient | None = None,
    excluded_block_ids: Iterable[str] = (),
    top_k: int = 16,
) -> FindingNode | None:
    """Resolve one wonder request. Returns the written FindingNode or None.

    The resolver does NOT read FieldChatState. It does NOT see the
    originating hypothesis. It only sees:
      - The spatial hint from the request
      - The schema field (for description/enum/evidence_hint)
      - The doc graph
    """
    block_ids = _candidate_blocks(
        doc_graph,
        request,
        schema_field,
        excluded_block_ids=excluded_block_ids,
        top_k=top_k,
    )
    if not block_ids:
        return None

    note = f"resolver_match tokens={len(_hint_tokens(request.spatial_hint, schema_field))}"
    if llm is not None:
        try:
            tk = push_llm_trace(request.origin_doc_id, request.origin_field_id, "wonder_resolver")
            try:
                _wonder_schema: dict = {
                    "type": "object",
                    "properties": {
                        "keep_block_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": _MAX_KEEP_BLOCK_IDS,
                        }
                    },
                    "required": ["keep_block_ids"],
                    "additionalProperties": False,
                }
                obj = await llm.json_completion(
                    system=(
                        "You are a search assistant. Given a spatial hint and "
                        "candidate evidence blocks, return a JSON object: "
                        "{\"keep_block_ids\": [string]} listing only the most "
                        f"relevant block IDs (at most {_MAX_KEEP_BLOCK_IDS}). "
                        "Do NOT propose values; you are not "
                        "the extraction agent."
                    ),
                    user=(
                        f"Spatial hint: {request.spatial_hint}\n"
                        f"Field: {schema_field.name} ({schema_field.description})\n"
                        f"Candidate blocks ({len(block_ids)}):\n"
                        + "\n".join(
                            f"- {bid}: { (doc_graph.block(bid).text if doc_graph.block(bid) else '') [:240] }"
                            for bid in block_ids
                        )
                    ),
                    max_tokens=512,
                    json_schema=_wonder_schema,
                )
            finally:
                llm_trace_ctx.reset(tk)
            keep = [
                bid for bid in (obj.get("keep_block_ids") or [])
                if isinstance(bid, str) and bid in block_ids
            ][:_MAX_KEEP_BLOCK_IDS]
            if keep:
                block_ids = keep
                note = "resolver_match llm_filtered"
        except Exception as exc:
            logger.warning("wonder resolver LLM filter failed: %s", exc)

    finding = FindingNode(
        id=FindingNode.make_id(
            request.origin_doc_id, request.origin_field_id, request.run_id, tuple(block_ids)
        ),
        doc_id=request.origin_doc_id,
        field_id=request.origin_field_id,
        run_id=request.run_id,
        block_ids=tuple(block_ids),
        note=note,
    )
    write_finding(state_root, finding)
    return finding


async def drain_queue(
    *,
    state_root: str | Path,
    run_id: str,
    doc_graphs: dict[str, DocGraph],
    schema: SchemaContract,
    llm: LLMClient | None = None,
    excluded_per_field: dict[tuple[str, str], list[str]] | None = None,
) -> list[FindingNode]:
    """Process every request in the run's queue. Returns produced findings.

    Returns a list (not an async generator) since the resolver runs to
    completion in a separate process and the caller wants the full set.
    """
    excluded_per_field = excluded_per_field or {}
    out: list[FindingNode] = []
    for req in iter_queue(state_root, run_id):
        dg = doc_graphs.get(req.origin_doc_id)
        if dg is None:
            logger.warning("wonder request for unknown doc %s — skipping", req.origin_doc_id)
            continue
        try:
            sf = schema.by_name(req.origin_field_id)
        except KeyError:
            logger.warning("wonder request for unknown field %s — skipping", req.origin_field_id)
            continue
        excl = excluded_per_field.get((req.origin_doc_id, req.origin_field_id), [])
        finding = await resolve_request(
            req,
            doc_graph=dg,
            schema_field=sf,
            state_root=state_root,
            llm=llm,
            excluded_block_ids=excl,
        )
        if finding is not None:
            out.append(finding)
    return out
