"""External lookup request queue and findings persistence.

This module defines a deterministic handoff contract between prompt2dataset
and browser-side acquisition agents (e.g., Camoufox local_agent.py):

- prompt2dataset enqueues `ExternalLookupRequest` when a field is routed to
  `external_needed` by schema extract_policy.
- a browser agent consumes requests and writes `ExternalLookupFinding` records.

No hardcoded public URLs are embedded here; source discovery happens outside
the extraction core.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator


def _now() -> str:
    return _dt.datetime.utcnow().isoformat() + "Z"


@dataclass(frozen=True)
class ExternalLookupRequest:
    run_id: str
    doc_id: str
    field_id: str
    schema_field_description: str
    query: str
    priority: float = 0.5  # policy-param: external lookup request priority
    evidence_hint: str = ""
    created_at: str = field(default_factory=_now)


@dataclass(frozen=True)
class ExternalLookupFinding:
    run_id: str
    doc_id: str
    field_id: str
    value: str | None
    source_url: str = ""
    source_title: str = ""
    quote: str = ""
    confidence: float = 0.0
    created_at: str = field(default_factory=_now)


def queue_dir(state_root: str | Path, run_id: str) -> Path:
    return Path(state_root) / "external_lookup_queue" / run_id


def queue_path(state_root: str | Path, run_id: str, doc_id: str) -> Path:
    return queue_dir(state_root, run_id) / f"{doc_id}.jsonl"


def enqueue_request(state_root: str | Path, req: ExternalLookupRequest) -> Path:
    p = queue_path(state_root, req.run_id, req.doc_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(req), ensure_ascii=False) + "\n")
    return p


def iter_requests(state_root: str | Path, run_id: str) -> Iterator[ExternalLookupRequest]:
    root = queue_dir(state_root, run_id)
    if not root.exists():
        return
    for jsonl in sorted(root.glob("*.jsonl")):
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                yield ExternalLookupRequest(**rec)


def findings_dir(state_root: str | Path, run_id: str, doc_id: str) -> Path:
    return Path(state_root) / "external_findings" / run_id / doc_id


def findings_path(state_root: str | Path, run_id: str, doc_id: str, field_id: str) -> Path:
    return findings_dir(state_root, run_id, doc_id) / f"{field_id}.jsonl"


def write_finding(state_root: str | Path, finding: ExternalLookupFinding) -> Path:
    p = findings_path(state_root, finding.run_id, finding.doc_id, finding.field_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(finding), ensure_ascii=False) + "\n")
    return p


def load_findings(
    state_root: str | Path, *, run_id: str, doc_id: str, field_id: str
) -> list[ExternalLookupFinding]:
    p = findings_path(state_root, run_id, doc_id, field_id)
    if not p.exists():
        return []
    out: list[ExternalLookupFinding] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(ExternalLookupFinding(**json.loads(line)))
    return out


def summarize_run(state_root: str | Path, run_id: str) -> dict[str, object]:
    """Return status-friendly external lookup summary for one run."""
    requests = list(iter_requests(state_root, run_id))
    requests_by_doc: dict[str, list[ExternalLookupRequest]] = {}
    for req in requests:
        requests_by_doc.setdefault(req.doc_id, []).append(req)

    findings_total = 0
    findings_by_doc_field: dict[tuple[str, str], int] = {}
    root = Path(state_root) / "external_findings" / run_id
    if root.is_dir():
        for doc_dir in sorted(root.iterdir()):
            if not doc_dir.is_dir():
                continue
            for f in sorted(doc_dir.glob("*.jsonl")):
                field_id = f.stem
                with f.open("r", encoding="utf-8") as fh:
                    count = sum(1 for line in fh if line.strip())
                findings_total += count
                findings_by_doc_field[(doc_dir.name, field_id)] = count

    unresolved: list[dict[str, str]] = []
    resolved_count = 0
    for req in requests:
        key = (req.doc_id, req.field_id)
        if findings_by_doc_field.get(key, 0) > 0:
            resolved_count += 1
        else:
            unresolved.append({"doc_id": req.doc_id, "field_id": req.field_id})

    return {
        "run_id": run_id,
        "request_count": len(requests),
        "resolved_request_count": resolved_count,
        "unresolved_request_count": len(unresolved),
        "findings_count": findings_total,
        "requests_by_doc_count": {doc: len(items) for doc, items in requests_by_doc.items()},
        "unresolved": unresolved,
    }
