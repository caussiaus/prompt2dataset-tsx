"""Accumulate OpenAI-compatible token usage totals per corpus run."""

from __future__ import annotations

import contextvars
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RunTokenTotals:
    by_doc: dict[str, dict[str, dict[str, dict[str, int]]]] = field(default_factory=lambda: defaultdict(dict))
    global_prompt: int = 0
    global_completion: int = 0

    def record(
        self,
        *,
        doc_id: str,
        field_id: str,
        role: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        self.global_prompt += int(prompt_tokens)
        self.global_completion += int(completion_tokens)
        fld = self.by_doc[doc_id].setdefault(field_id, {})
        cur = fld.setdefault(role, {"prompt_tokens": 0, "completion_tokens": 0})
        cur["prompt_tokens"] = int(cur["prompt_tokens"]) + int(prompt_tokens)
        cur["completion_tokens"] = int(cur["completion_tokens"]) + int(completion_tokens)

    def to_jsonable(self) -> dict[str, object]:
        return {
            "global_prompt_tokens": self.global_prompt,
            "global_completion_tokens": self.global_completion,
            "global_total_tokens": self.global_prompt + self.global_completion,
            "by_doc": {doc: inner for doc, inner in self.by_doc.items()},
        }


_current: RunTokenTotals | None = None


def reset_tracking() -> None:
    global _current
    _current = RunTokenTotals()


def current_tracker() -> RunTokenTotals | None:
    return _current


def record_llm_completion(
    *,
    doc_id: str,
    field_id: str,
    role: str = "contributor",
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> None:
    tracker = current_tracker()
    if tracker is None:
        return
    tracker.record(
        doc_id=doc_id,
        field_id=field_id,
        role=role,
        prompt_tokens=int(prompt_tokens or 0),
        completion_tokens=int(completion_tokens or 0),
    )


def write_token_usage_json(path: Path, tracker: RunTokenTotals | None) -> Path | None:
    if tracker is None:
        out = Path(path)
        empty = RunTokenTotals()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(empty.to_jsonable(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tracker.to_jsonable(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


llm_trace_ctx: contextvars.ContextVar[tuple[str, str, str] | None] = contextvars.ContextVar(
    "llm_trace_ctx",
    default=None,
)


def push_llm_trace(doc_id: str, field_id: str, role: str = "contributor") -> contextvars.Token:
    """Return token for ``llm_trace_ctx.reset`` in a ``finally`` block."""
    return llm_trace_ctx.set((doc_id, field_id, role))
