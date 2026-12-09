"""Baseline léxico interpretable basado en TF-IDF y similitud coseno."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.data.loader import build_document_text, clean_optional_str
from src.data.schemas import SearchResult


class TfidfRetriever:
    """Recuperador léxico sobre n-gramas TF-IDF normalizados L2."""

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        text_mode: str = "base",
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
    ) -> None:
        self.catalog_df = catalog_df.reset_index(drop=True)
        self.text_mode = text_mode
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            norm="l2",
        )
        documents = [
            build_document_text(row, mode=text_mode)  # type: ignore[arg-type]
            for _, row in self.catalog_df.iterrows()
        ]
        self.doc_matrix = self.vectorizer.fit_transform(documents)

    def search(
        self,
        query: str,
        top_k: int = 10,
        brand: Optional[str] = None,
        active_only: bool = True,
    ) -> tuple[list[SearchResult], float]:
        """Ejecuta una consulta léxica y devuelve los resultados y la latencia en ms."""
        t0 = time.perf_counter()
        q_vec = self.vectorizer.transform([query])
        scores = linear_kernel(q_vec, self.doc_matrix).ravel()

        mask = np.ones(len(self.catalog_df), dtype=bool)
        if active_only:
            mask &= self.catalog_df["active"].to_numpy()
        if brand is not None:
            mask &= self.catalog_df["brand"].fillna("").to_numpy() == brand

        candidate_idx = np.flatnonzero(mask)
        if candidate_idx.size == 0:
            return [], (time.perf_counter() - t0) * 1000.0

        masked_scores = scores[candidate_idx]
        k = min(top_k, candidate_idx.size)
        top_local = np.argpartition(masked_scores, -k)[-k:]
        top_local = top_local[np.argsort(masked_scores[top_local])[::-1]]

        results: list[SearchResult] = []
        for rank, local_pos in enumerate(top_local, start=1):
            row = self.catalog_df.iloc[int(candidate_idx[local_pos])]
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
