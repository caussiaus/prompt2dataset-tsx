"""Atomic spatial node types.

Frozen dataclasses with content-hashed IDs for deterministic identity across
runs. All bbox coordinates are PyMuPDF-native (top-left origin, points).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

# structural-const: bbox proximity tolerance for ADJACENT_BELOW edge (points)
BBOX_TOLERANCE_PT: float = 3.0

# structural-const: line-alignment tolerance for SAME_ROW edge (points)
LINE_ALIGN_TOLERANCE_PT: float = 2.0

NodeKind = Literal["block", "span", "drawing", "finding", "artifact"]


def _content_hash(parts: tuple[object, ...]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class BlockNode:
    id: str
    doc_id: str
    page: int  # 0-indexed
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 (top-left origin)
    text: str
    font_size: float
    font_weight: int  # PyMuPDF flags bit 4 = bold (16). 0 if no bold.
    section_path: str = ""  # populated by scout once header detection runs

    kind: NodeKind = "block"

    @staticmethod
    def make_id(doc_id: str, page: int, bbox: tuple[float, float, float, float]) -> str:
        return _content_hash((doc_id, page, tuple(round(c, 2) for c in bbox)))


@dataclass(frozen=True)
class SpanNode:
    id: str
    parent_block_id: str
    bbox: tuple[float, float, float, float]
    text: str
    font_name: str
    font_size: float
    font_flags: int  # raw PyMuPDF flags (bit 4 = bold)
    color: int  # sRGB packed int

    kind: NodeKind = "span"

    @staticmethod
    def make_id(parent_block_id: str, bbox: tuple[float, float, float, float], text: str) -> str:
        return _content_hash((parent_block_id, tuple(round(c, 2) for c in bbox), text))


@dataclass(frozen=True)
class DrawingNode:
    id: str
    doc_id: str
    page: int
    bbox: tuple[float, float, float, float]
    path_type: str  # 'rect', 'line', 'curve', etc.
    stroke_width: float

    kind: NodeKind = "drawing"

    @staticmethod
    def make_id(doc_id: str, page: int, bbox: tuple[float, float, float, float], path_type: str) -> str:
        return _content_hash((doc_id, page, tuple(round(c, 2) for c in bbox), path_type))


@dataclass(frozen=True)
class ExternalArtifactNode:
    """Imported file pointer (Camoufox download or non-PDF corpus member).

    Provenance-first: stores local path refs; ingestion may synthesize spatial blocks.
    """

    id: str
    doc_id: str
    local_path: str
    mime: str = ""
    source_hint: str = ""
    content_sha256: str = ""

    kind: NodeKind = "artifact"

    @staticmethod
    def make_id(doc_id: str, local_path: str, mime: str = "") -> str:
        return _content_hash(("artifact", doc_id, local_path, mime))


def is_bold(font_flags: int) -> bool:
    """PyMuPDF flag bit 4 = bold."""
    return bool(font_flags & 16)
