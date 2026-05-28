"""Optional learned block-ranker backend for scout anchor selection.

This module provides a lightweight bi-encoder backend that can be plugged into
`scout_doc()` via the ScoutBackend protocol. If no trained model exists at
`state/block_ranker/model`, the loader returns None and the heuristic scout
path remains active.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from field_schema.contract import SchemaField
from layout_extract.doc_graph import DocGraph

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")


@dataclass
class _DocEmbeddingCache:
    block_ids: list[str]
    block_tokens: list[set[str]]
    embeddings: np.ndarray


class BiEncoderBlockRanker:
    """Bi-encoder ranker over blocks for one document."""

    def __init__(self, model_dir: Path) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(str(model_dir))
        self._cache: dict[str, _DocEmbeddingCache] = {}

    def _query_text(self, field: SchemaField) -> str:
        parts = [
            field.label or field.name,
            field.unit or "",
            field.description or "",
        ]
        return " ".join(p for p in parts if p).strip()

    def _build_doc_cache(self, doc_graph: DocGraph) -> _DocEmbeddingCache:
        block_ids: list[str] = []
        block_texts: list[str] = []
        block_tokens: list[set[str]] = []

        for blk in doc_graph.iter_blocks():
            text = (blk.text or "").strip()
            if not text:
                continue
            block_ids.append(blk.id)
            block_texts.append(text)
            block_tokens.append(
                {t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 3}
            )

        if not block_texts:
            return _DocEmbeddingCache([], [], np.zeros((0, 1), dtype=np.float32))

        embs = self._model.encode(
            block_texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)
        return _DocEmbeddingCache(block_ids, block_tokens, embs.astype(np.float32))

    def rank(
        self,
        doc_graph: DocGraph,
        field: SchemaField,
        *,
        max_anchor_blocks: int,
        affinity_prior: dict[str, float] | None = None,
    ) -> list[str]:
        if doc_graph.doc_id not in self._cache:
            self._cache[doc_graph.doc_id] = self._build_doc_cache(doc_graph)
        cache = self._cache[doc_graph.doc_id]
        if not cache.block_ids:
            return []

        q = self._query_text(field)
        q_emb = self._model.encode(
            [q],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)[0]
        sims = cache.embeddings @ q_emb

        if affinity_prior:
            boosts = np.ones_like(sims, dtype=np.float32)
            for i, toks in enumerate(cache.block_tokens):
                if not toks:
                    continue
                matched = toks & set(affinity_prior.keys())
                if matched:
                    boosts[i] = float(sum(affinity_prior[t] for t in matched) / len(matched))
            sims = sims * boosts

        ranked_idx = np.argsort(-sims)
        out: list[str] = []
        for idx in ranked_idx:
            bid = cache.block_ids[int(idx)]
            if bid in out:
                continue
            out.append(bid)
            if len(out) >= max_anchor_blocks:
                break
        return out


class TfidfBiEncoderRanker:
    """Lightweight local bi-encoder using a shared TF-IDF space."""

    def __init__(self, vectorizer_path: Path) -> None:
        self._vectorizer = joblib.load(vectorizer_path)

    def _query_text(self, field: SchemaField) -> str:
        parts = [
            field.label or field.name,
            field.unit or "",
            field.description or "",
        ]
        return " ".join(p for p in parts if p).strip()

    def rank(
        self,
        doc_graph: DocGraph,
        field: SchemaField,
        *,
        max_anchor_blocks: int,
        affinity_prior: dict[str, float] | None = None,
    ) -> list[str]:
        block_ids: list[str] = []
        block_texts: list[str] = []
        block_tokens: list[set[str]] = []
        for blk in doc_graph.iter_blocks():
            text = (blk.text or "").strip()
            if not text:
                continue
            block_ids.append(blk.id)
            block_texts.append(text)
            block_tokens.append(
                {t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 3}
            )
        if not block_ids:
            return []

        doc_mat = self._vectorizer.transform(block_texts)
        query_mat = self._vectorizer.transform([self._query_text(field)])
        sims = (doc_mat @ query_mat.T).toarray().reshape(-1).astype(np.float32)

        if affinity_prior:
            boosts = np.ones_like(sims, dtype=np.float32)
            for i, toks in enumerate(block_tokens):
                matched = toks & set(affinity_prior.keys())
                if matched:
                    boosts[i] = float(sum(affinity_prior[t] for t in matched) / len(matched))
            sims = sims * boosts

        ranked_idx = np.argsort(-sims)
        out: list[str] = []
        for idx in ranked_idx:
            bid = block_ids[int(idx)]
            if bid in out:
                continue
            out.append(bid)
            if len(out) >= max_anchor_blocks:
                break
        return out


def load_block_ranker_backend(state_dir: Path) -> object | None:
    """Load trained ranker backend if available."""
    model_dir = Path(state_dir) / "model"
    if model_dir.exists():
        try:
            return BiEncoderBlockRanker(model_dir)
        except Exception:
            pass

    tfidf_path = Path(state_dir) / "tfidf_vectorizer.joblib"
    if tfidf_path.exists():
        try:
            return TfidfBiEncoderRanker(tfidf_path)
        except Exception:
            return None
    return None
