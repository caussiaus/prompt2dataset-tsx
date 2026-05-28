"""Per-(doc, field) JSONL traversal sidecar.

Layout: state/field_chat/{doc_id}/{field_id}.jsonl

Format:
  - Line 1: header record `{"kind":"header","run_id":"...","doc_id":"...",
            "field_id":"...","schema_sha":"...","created_at":"..."}`
  - Line 2..N: traversal records `{"kind":"step", "step": int, ...}`
  - Final line: outcome `{"kind":"outcome","status":"...","value":...,
            "evidence_block_ids":[...],"final_at":"..."}`

The header carries `run_id` so the loader can filter stale logs from field_schema-changed re-runs. **Compaction debt note**: each new corpus run
appends a sibling JSONL file (or rewrites the existing one). On a
50-PDF × 50-field corpus that is 2,500 files per run; on the third
re-run with schema changes there are 7,500 files. Compaction (merging
older runs into a single archived JSONL with run_id prefixes) is
deferred to post-v1.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Iterator

from layout_extract.field_chat import FieldChatState, TraversalRecord


def _now() -> str:
    return _dt.datetime.utcnow().isoformat() + "Z"


def log_dir(state_root: str | Path, doc_id: str) -> Path:
    return Path(state_root) / "field_chat" / doc_id


def log_path(state_root: str | Path, doc_id: str, field_id: str) -> Path:
    return log_dir(state_root, doc_id) / f"{field_id}.jsonl"


def write_header(
    state_root: str | Path,
    state: FieldChatState,
    *,
    schema_sha: str = "",
) -> Path:
    """Append a header record for this (run_id, wonder_round) invocation.

    The file is opened in append mode so re-entrant invocations after a
    wonder resolution add a fresh header. `load_run_filtered` walks all
    header records and uses the *last* one matching `run_id` (and
    optionally `wonder_round`) so prior invocations of the same run are
    not lost but the most recent state is the active one.
    """
    p = log_path(state_root, state.doc_id, state.field_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "header",
        "run_id": state.run_id,
        "doc_id": state.doc_id,
        "field_id": state.field_id,
        "wonder_round": state.wonder_round,
        "schema_sha": schema_sha,
        "created_at": _now(),
    }
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")
    return p


def append_step(
    state_root: str | Path,
    doc_id: str,
    field_id: str,
    rec: TraversalRecord,
) -> None:
    p = log_path(state_root, doc_id, field_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"kind": "step", **rec}
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def append_outcome(
    state_root: str | Path,
    state: FieldChatState,
) -> None:
    p = log_path(state_root, state.doc_id, state.field_id)
    confidence = float(state.current_confidence or 0.0)
    payload = {
        "kind": "outcome",
        "status": state.final_status,
        "value": state.final_value,
        "confidence": confidence,
        "evidence_block_ids": state.final_evidence_block_ids,
        "hop_count": state.hop_count,
        "wonder_round": state.wonder_round,
        "contradiction_flags": state.contradiction_flags,
        "salvage_flags": list(state.salvage_flags),
        "finalize_downgraded": bool(state.finalize_downgraded),
        "promoted_null_inferred_to_wonder": bool(state.promoted_null_inferred_to_wonder),
        "final_at": _now(),
    }
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def iter_records(path: str | Path) -> Iterator[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_run_filtered(
    path: str | Path,
    *,
    run_id: str,
    wonder_round: int | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any] | None]:
    """Return (header, steps, outcome) for the latest matching invocation.

    A re-entrant invocation (post-wonder) appends a fresh header to the
    same file. The latest header that matches `run_id` (and `wonder_round`
    if specified) anchors the active window: only step/outcome records
    that follow it are returned.

    Logs with no matching header return `(None, [], None)` — the caller
    MUST treat this as cold-start state and NOT inject any
    prior_traversals from the file.
    """
    records = list(iter_records(path))
    last_header_idx: int | None = None
    last_header: dict[str, Any] | None = None
    for i, rec in enumerate(records):
        if rec.get("kind") != "header":
            continue
        if rec.get("run_id") != run_id:
            continue
        if wonder_round is not None and int(rec.get("wonder_round", 0)) != wonder_round:
            continue
        last_header_idx = i
        last_header = rec

    if last_header is None or last_header_idx is None:
        return None, [], None

    steps: list[dict[str, Any]] = []
    outcome: dict[str, Any] | None = None
    for rec in records[last_header_idx + 1 :]:
        kind = rec.get("kind")
        if kind == "header":
            break  # next invocation; stop the window here
        if kind == "step":
            steps.append(rec)
        elif kind == "outcome":
            outcome = rec
    return last_header, steps, outcome
