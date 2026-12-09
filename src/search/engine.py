"""Interfaz común de búsqueda semántica, filtrada y exacta sobre Qdrant."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from qdrant_client.models import FieldCondition, Filter, MatchValue, SearchParams

from src.data.loader import clean_optional_str
from src.data.schemas import SearchResult
from src.embeddings.dense import DenseEncoder
from src.storage.qdrant_store import QdrantCatalogStore, QdrantUnavailableError


class QdrantSearchEngine:
    """Motor de recuperación vectorial con soporte de filtros nativos y modo exacto."""

    def __init__(
        self,
        store: QdrantCatalogStore,
        encoder: DenseEncoder,
        default_hnsw_ef: int = 128,
    ) -> None:
        self.store = store
        self.encoder = encoder
        self.default_hnsw_ef = default_hnsw_ef

    def _build_filter(
        self,
        brand: Optional[str] = None,
        active_only: bool = True,
    ) -> Filter | None:
        conditions: list[FieldCondition] = []
        if active_only:
            conditions.append(
                FieldCondition(key="active", match=MatchValue(value=True))
            )
        if brand is not None:
            conditions.append(
                FieldCondition(key="brand", match=MatchValue(value=brand))
            )
        return Filter(must=conditions) if conditions else None

    def search_by_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        brand: Optional[str] = None,
        active_only: bool = True,
        exact: bool = False,
        hnsw_ef: Optional[int] = None,
    ) -> tuple[list[SearchResult], float]:
        """Busca en Qdrant a partir de un vector ya codificado."""
        t0 = time.perf_counter()
        try:
            if not self.store.client.collection_exists(self.store.collection_name):
                return [], (time.perf_counter() - t0) * 1000.0
            info = self.store.client.get_collection(self.store.collection_name)
            if (info.points_count or 0) == 0:
                return [], (time.perf_counter() - t0) * 1000.0

            query_filter = self._build_filter(brand=brand, active_only=active_only)
            ef = hnsw_ef if hnsw_ef is not None else self.default_hnsw_ef
            search_params = SearchParams(hnsw_ef=ef, exact=exact)

            response = self.store.client.query_points(
                collection_name=self.store.collection_name,
                query=query_vector.tolist(),
                query_filter=query_filter,
                limit=top_k,
                search_params=search_params,
                with_payload=True,
            )
        except QdrantUnavailableError:
            raise
        except Exception as exc:
            raise QdrantUnavailableError(
                f"Fallo al consultar Qdrant en {self.store.url}: {exc}"
            ) from exc

        results: list[SearchResult] = []
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            results.append(
                SearchResult(
                    product_id=str(payload.get("product_id", "")),
                    record_id=str(payload.get("record_id", point.id)),
                    rank=rank,
                    title=str(payload.get("title", "")),
                    brand=clean_optional_str(payload.get("brand")),
                    color=clean_optional_str(payload.get("color")),
                    active=bool(payload.get("active", True)),
                    score=float(point.score),
                )
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms

    def search(
        self,
        query: str,
        top_k: int = 10,
        brand: Optional[str] = None,
        active_only: bool = True,
        exact: bool = False,
        hnsw_ef: Optional[int] = None,
    ) -> tuple[list[SearchResult], float]:
        """Codifica una consulta en texto y ejecuta la recuperación en Qdrant."""
        t0 = time.perf_counter()
        q_vec = self.encoder.encode_queries([query])[0]
        results, _ = self.search_by_vector(
            query_vector=q_vec,
            top_k=top_k,
            brand=brand,
            active_only=active_only,
            exact=exact,
            hnsw_ef=hnsw_ef,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return results, total_ms
