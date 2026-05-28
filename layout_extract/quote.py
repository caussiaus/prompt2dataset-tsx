"""Verbatim quote derivation.

The FieldSlot stores only block IDs as evidence. The quote is reconstructed
on demand from the graph via this helper. This keeps state lean and prevents
the stored value from drifting from the source.
"""

from __future__ import annotations

from typing import Iterable

from layout_extract.doc_graph import DocGraph
from layout_extract.nodes import BlockNode


def derive_quote(doc_graph: DocGraph, block_ids: Iterable[str], *, joiner: str = " ") -> str:
    """Concatenate the verbatim text of the given blocks in reading order."""
    blocks: list[BlockNode] = []
    for bid in block_ids:
        blk = doc_graph.block(bid)
        if blk is not None:
            blocks.append(blk)
    blocks.sort(key=lambda b: (b.page, b.bbox[1], b.bbox[0]))
    return joiner.join(b.text for b in blocks if b.text)


def derive_pages(doc_graph: DocGraph, block_ids: Iterable[str]) -> list[int]:
    pages: set[int] = set()
    for bid in block_ids:
        blk = doc_graph.block(bid)
        if blk is not None:
            pages.add(blk.page + 1)  # human-readable 1-indexed
    return sorted(pages)


def derive_section(doc_graph: DocGraph, block_ids: Iterable[str]) -> str:
    sections: list[str] = []
    for bid in block_ids:
        blk = doc_graph.block(bid)
        if blk is not None and blk.section_path:
            sections.append(blk.section_path)
    if not sections:
        return ""
    seen: set[str] = set()
    out: list[str] = []
    for s in sections:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return " | ".join(out)
