"""Derived LLM window budgets for spatial field extraction.

Single source of truth: evidence, completion, and overhead are computed from
``vllm_model_max_context_tokens`` so a model/context change propagates without
silent overflow from mismatched constants.

The overhead cap is raised to 1024 (from 512) to reserve space for the axis
tuple block that :mod:`layout_extract.axis_resolver` prepends to the propose
prompt for numeric (float64) fields: the structured ``AXIS RESOLUTION`` block
plus the disambiguation directive runs to ~400 tokens once row/column/unit
strings are inlined. Keeping it under the overhead reservation guarantees we
never silently push the evidence window below the schema-derived floor.
"""

from __future__ import annotations

# Extraction JSON is short (value + status + evidence ids + brief reasoning).
MAX_EXTRACTION_COMPLETION_TOKENS: int = 512

# System prompt + field instructions + JSON schema wrapper + axis tuple block.
EXTRACTION_PROMPT_OVERHEAD_TOKENS: int = 1024


def derive_window_budgets(context_window: int) -> tuple[int, int, int]:
    """Return ``(evidence_tokens, completion_tokens, overhead_tokens)``.

    For a 4096 window:  evidence=2560, completion=512, overhead=1024.
    For a 16384 window: evidence=14848, completion=512, overhead=1024.
    """
    ctx = max(1024, int(context_window))
    completion = min(MAX_EXTRACTION_COMPLETION_TOKENS, max(128, ctx // 8))
    overhead = min(EXTRACTION_PROMPT_OVERHEAD_TOKENS, max(256, ctx // 8))
    evidence = max(256, ctx - completion - overhead)
    return evidence, completion, overhead
