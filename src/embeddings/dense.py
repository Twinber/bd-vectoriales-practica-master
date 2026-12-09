"""Encoders de embeddings densos y búsqueda exacta por similitud coseno."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.data.loader import build_document_text, clean_optional_str
from src.data.schemas import SearchResult


class DenseEncoder:
    """Wrapper reproducible para generar embeddings normalizados L2."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str | None = None,
        passage_prefix: str = "passage: ",
        query_prefix: str = "query: ",
        normalize_embeddings: bool = True,
        max_seq_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.passage_prefix = passage_prefix
        self.query_prefix = query_prefix
        self.normalize_embeddings = normalize_embeddings
        self.max_seq_length = max_seq_length
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.dimension = int(self.model.get_embedding_dimension())

    def encode_passages(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Codifica documentos del catálogo aplicando el prefijo de pasaje."""
        prefixed = [f"{self.passage_prefix}{t}" for t in texts]
        vectors = self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(
        self,
        queries: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Codifica consultas de búsqueda aplicando el prefijo de query."""
        prefixed = [f"{self.query_prefix}{q}" for q in queries]
        vectors = self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def exact_matrix_search(
    catalog_df: pd.DataFrame,
    doc_vectors: np.ndarray,
    query_vector: np.ndarray,
    top_k: int = 10,
    brand: str | None = None,
    active_only: bool = True,
) -> tuple[list[SearchResult], float]:
    """Oráculo exacto por producto escalar sobre vectores normalizados L2."""
    t0 = time.perf_counter()
    scores = doc_vectors @ query_vector

    mask = np.ones(len(catalog_df), dtype=bool)
    if active_only:
        mask &= catalog_df["active"].to_numpy()
    if brand is not None:
        mask &= catalog_df["brand"].fillna("").to_numpy() == brand

    candidate_idx = np.flatnonzero(mask)
    if candidate_idx.size == 0:
        return [], (time.perf_counter() - t0) * 1000.0

    masked_scores = scores[candidate_idx]
    k = min(top_k, candidate_idx.size)
    top_local = np.argpartition(masked_scores, -k)[-k:]
    top_local = top_local[np.argsort(masked_scores[top_local])[::-1]]

    results: list[SearchResult] = []
    for rank, local_pos in enumerate(top_local, start=1):
        row = catalog_df.iloc[int(candidate_idx[local_pos])]
        results.append(
            SearchResult(
                product_id=row["product_id"],
                record_id=row["record_id"],
                rank=rank,
                title=row["title"],
                brand=clean_optional_str(row["brand"]),
                color=clean_optional_str(row["color"]),
                active=bool(row["active"]),
                score=float(masked_scores[local_pos]),
            )
        )

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return results, latency_ms


def build_catalog_texts(catalog_df: pd.DataFrame, text_mode: str = "base") -> list[str]:
    """Genera la lista de textos del catálogo según la plantilla elegida."""
    return [
        build_document_text(row, mode=text_mode)  # type: ignore[arg-type]
        for _, row in catalog_df.iterrows()
    ]
