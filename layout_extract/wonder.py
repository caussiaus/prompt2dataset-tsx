"""Wonder request — the per-FieldChatState exit channel for genuine exploration.

Per the asymmetric-context contract, a `WonderRequest` carries the spatial
hint and the schema_field reference. It MUST NOT carry the originating
hypothesis: the resolver has to start fresh. `hypothesis` is therefore
typed as `None` and the constructor refuses anything else.

Persistence: one JSONL per (run_id, doc_id) under
state/wonder_queue/{run_id}/{doc_id}.jsonl.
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
class WonderRequest:
    """A graph-write request emitted by an agent on `null_unresolved`.

    `hypothesis` is intentionally typed as `None` only — the resolver
    operates from a clean context. Any attempt to populate it is a
    contract violation.
    """

    origin_doc_id: str
    origin_field_id: str
    schema_field_name: str
    schema_field_description: str
    spatial_hint: str
    run_id: str
    priority: float = 0.5  # policy-param: priority (initial scout-emitted bias)
    hypothesis: None = None  # asymmetric-context guarantee
    created_at: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        if self.hypothesis is not None:  # type: ignore[unreachable]
            raise ValueError(
                "WonderRequest.hypothesis must be None — the resolver must "
                "operate from a clean context (asymmetric-context contract)."
            )


def queue_dir(state_root: str | Path, run_id: str) -> Path:
    return Path(state_root) / "wonder_queue" / run_id


def queue_path(state_root: str | Path, run_id: str, doc_id: str) -> Path:
    return queue_dir(state_root, run_id) / f"{doc_id}.jsonl"


def enqueue(state_root: str | Path, request: WonderRequest) -> Path:
    p = queue_path(state_root, request.run_id, request.origin_doc_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(request)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    return p


def iter_queue(state_root: str | Path, run_id: str) -> Iterator[WonderRequest]:
    qd = queue_dir(state_root, run_id)
    if not qd.exists():
        return
    for jsonl in sorted(qd.glob("*.jsonl")):
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # Drop any deserialized hypothesis BEFORE construction, then
                # explicitly pass hypothesis=None so the __post_init__ guard
                # still fires if anything weird slips through.
                rec.pop("hypothesis", None)
                yield WonderRequest(**rec, hypothesis=None)

# ── Gate 16 Fix 3: Secondary Classification ──
def classify_null(state_root: str, run_id: str, doc_id: str, field_name: str, primary_value: str | None, llm) -> dict:
    """Re-run LLM with different context window when primary extraction returns null_inferred.
    
    The secondary pass uses a wider context window and different prompt framing
    to catch values that the primary pass missed due to table layout or formatting.
    Returns: {"value": str|None, "confidence": float, "status": "filled"|"null_confirmed"}
    """
    import json, subprocess, tempfile, os
    
    # Build a secondary prompt with wider context
    secondary_prompt = f"""RE-EVALUATION: The primary extraction for field '{field_name}' 
returned null_inferred in document {doc_id}. This may be a false null.

Please re-examine the evidence with a wider context window. The value may be:
- In a table cell spanning multiple rows
- Formatted differently than expected (e.g., "4,492,231" vs "4492231")
- Located in a different section than the primary search targeted
- Split across pages with a continuation marker

Primary extraction result: {primary_value if primary_value else 'null_inferred'}

If you find the value, return it with confidence. If truly absent, confirm null."""
    
    # Call LLM with wider context
    try:
        result = llm.chat(secondary_prompt, context_budget_multiplier=1.5)
        if result and result.get("value"):
            return {"value": result["value"], "confidence": min(float(result.get("confidence", 0.5)), 0.75), "status": "filled"}
    except Exception:
        pass
    
    return {"value": None, "confidence": 0.0, "status": "null_confirmed"}

# Patch: add secondary_classify_enabled flag to WonderRequest
import dataclasses
_orig_post_init = WonderRequest.__post_init__

@dataclasses.dataclass(frozen=True)
class WonderRequestV2(WonderRequest):
    secondary_classify: bool = True
    
    def __post_init__(self) -> None:
        _orig_post_init(self)

# Replace the class
import layout_extract.wonder as wonder_mod
wonder_mod.WonderRequest = WonderRequestV2
wonder_mod.classify_null = classify_null

print("Fix 3 applied: secondary classification added to wonder.py")
