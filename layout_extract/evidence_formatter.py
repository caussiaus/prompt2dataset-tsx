"""Pack spatial evidence blocks to a hard token budget."""

from __future__ import annotations

from dataset_studio.utils.chunking import estimate_tokens
from layout_extract.doc_graph import DocGraph


def _chunk_token_estimate(text: str) -> int:
    """Conservative vs. vLLM BPE (financial PDF text often counts higher)."""
    return max(estimate_tokens(text), (len(text) + 2) // 3)


def format_evidence_blocks(
    doc_graph: DocGraph,
    block_ids: list[str],
    *,
    token_budget: int,
) -> str:
    """Pack whole blocks until ``token_budget`` is exhausted.

    Hard stop: never include a partial block. Skip any block that does not fit
    in the remaining budget; stop at the first overflow.
    """
    parts: list[str] = []
    used = 0
    budget = max(0, int(token_budget))

    for bid in block_ids:
        blk = doc_graph.block(bid)
        if blk is None:
            continue
        text = (blk.text or "").strip()
        if not text:
            continue
        header = (
            f"[block id={bid} page={blk.page + 1} "
            f"section={blk.section_path or ''!r}]\n"
        )
        chunk = f"{header}{text}"
        chunk_tokens = _chunk_token_estimate(chunk)
        if chunk_tokens > budget - used:
            break
        parts.append(chunk)
        used += chunk_tokens

    return "\n\n".join(parts)
