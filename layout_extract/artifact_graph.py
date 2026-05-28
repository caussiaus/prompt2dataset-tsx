"""Build a spatial ``DocGraph`` from a non-PDF local file pointer.

Produces a deterministic single-page synthetic spatial layout — one paragraph
block per ~2k-char chunk — so downstream field-overlay + LLM scaffolding can reuse
PDF-native machinery without probabilistic OCR chunkers.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import networkx as nx

from layout_extract.doc_graph import CorpusIngestError, DocGraph
from layout_extract.nodes import BlockNode


def _sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def _chunk_text(raw: str, *, max_chars: int = 2000) -> list[str]:
    if not raw.strip():
        return []
    chunks: list[str] = []
    cur: list[str] = []
    n = 0
    for para in raw.splitlines():
        if n + len(para) > max_chars and cur:
            chunks.append("\n".join(cur).strip())
            cur = []
            n = 0
        cur.append(para)
        n += len(para) + 1
    if cur:
        chunks.append("\n".join(cur).strip())
    return [c for c in chunks if c]


def build_text_artifact_doc_graph(path: str | Path, *, doc_id: str | None = None) -> DocGraph:
    """Treat a plaintext / md / html-ish download as stacked spatial blocks."""

    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise CorpusIngestError(p, "not_found")
    suffix = p.suffix.lower()
    mime_guess = "text/plain"
    if suffix in {".md", ".markdown"}:
        mime_guess = "text/markdown"
    elif suffix in {".html", ".htm"}:
        mime_guess = "text/html"

    data = p.read_bytes()
    if not data:
        raise CorpusIngestError(p, "zero_bytes")
    digest = _sha256_bytes(data)

    did = doc_id or p.stem
    raw = data.decode("utf-8", errors="replace")

    chunks = _chunk_text(raw)
    if not chunks:
        raise CorpusIngestError(p, "zero_text_blocks")

    g = nx.DiGraph()
    y = 12.0
    last_id: str | None = None
    for idx, text in enumerate(chunks):
        bbox = (36.0, y, 540.0, y + 18.0)
        blk = BlockNode(
            id=BlockNode.make_id(did, 0, bbox),
            doc_id=did,
            page=0,
            bbox=bbox,
            text=text,
            font_size=11.0,
            font_weight=0,
            section_path=f"artifact::{mime_guess}",
        )
        g.add_node(blk.id, atom=blk)
        if last_id is not None:
            g.add_edge(last_id, blk.id, type="ARTIFACT_READING_ORDER")
        last_id = blk.id
        y += 24.0

    # Persist digest on graph via node attribute for downstream manifest writers.
    meta_id = f"artifact_meta::{digest[:16]}"
    g.graph["artifact_local_path"] = str(p)
    g.graph["artifact_mime"] = mime_guess
    g.graph["artifact_sha256"] = digest

    _ = meta_id

    return DocGraph(
        doc_id=did,
        pdf_path=str(p),
        page_count=1,
        graph=g,
    )
