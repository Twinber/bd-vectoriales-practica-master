"""Almacenamiento vectorial sobre Qdrant usando el SDK nativo."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from src.data.loader import build_document_text, clean_optional_str


DISTANCE_MAP = {
    "Cosine": Distance.COSINE,
    "Dot": Distance.DOT,
    "Euclid": Distance.EUCLID,
}

PAYLOAD_SCHEMA_MAP = {
    "keyword": PayloadSchemaType.KEYWORD,
    "bool": PayloadSchemaType.BOOL,
    "integer": PayloadSchemaType.INTEGER,
}


class QdrantUnavailableError(RuntimeError):
    """Error explícito cuando el servicio Qdrant no está accesible."""


class QdrantCatalogStore:
    """Gestiona la colección, índices de payload e ingesta idempotente en Qdrant."""

    def __init__(
        self,
        url: str = "http://localhost:6335",
        collection_name: str = "aurum_products",
        timeout: float = 30.0,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.client = QdrantClient(url=url, timeout=timeout)

    def check_health(self) -> None:
        """Verifica que el servidor Qdrant responde antes de operar."""
        try:
            self.client.get_collections()
        except Exception as exc:
            raise QdrantUnavailableError(
                f"No se pudo conectar con Qdrant en {self.url}: {exc}"
            ) from exc

    def ensure_collection(
        self,
        vector_size: int = 384,
        distance: str = "Cosine",
        m: int = 16,
        ef_construct: int = 100,
        full_scan_threshold: int = 1000,
        payload_indexes: Sequence[dict[str, str]] | None = None,
        allow_reset: bool = False,
    ) -> None:
        """Crea la colección si no existe (o la recrea si allow_reset=True) e indexa metadatos."""
        self.check_health()
        dist_enum = DISTANCE_MAP[distance]
        exists = self.client.collection_exists(self.collection_name)

        if exists and allow_reset:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=dist_enum),
                hnsw_config=HnswConfigDiff(
                    m=m,
                    ef_construct=ef_construct,
                    full_scan_threshold=full_scan_threshold,
                ),
                optimizers_config=OptimizersConfigDiff(indexing_threshold=100),
            )

        indexes = payload_indexes or [
            {"field_name": "brand", "field_schema": "keyword"},
            {"field_name": "active", "field_schema": "bool"},
            {"field_name": "locale", "field_schema": "keyword"},
        ]
        for idx in indexes:
            schema = PAYLOAD_SCHEMA_MAP[idx["field_schema"]]
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=idx["field_name"],
                field_schema=schema,
                wait=True,
            )

    def upsert_products(
        self,
        catalog_df: pd.DataFrame,
        vectors: np.ndarray,
        text_mode: str = "enriched",
        batch_size: int = 256,
        wait: bool = True,
    ) -> int:
        """Inserta o actualiza productos por lotes de forma idempotente usando record_id."""
        if len(catalog_df) != len(vectors):
            raise ValueError(
                f"Longitud inconsistente: {len(catalog_df)} filas vs {len(vectors)} vectores."
            )

        total_upserted = 0
        df = catalog_df.reset_index(drop=True)
        for start in range(0, len(df), batch_size):
            end = min(start + batch_size, len(df))
            points: list[PointStruct] = []
            for idx in range(start, end):
                row = df.iloc[idx]
                payload = {
                    "record_id": str(row["record_id"]),
                    "product_id": str(row["product_id"]),
                    "title": str(row["title"]),
                    "brand": clean_optional_str(row["brand"]),
                    "color": clean_optional_str(row["color"]),
                    "locale": str(row["locale"]),
                    "catalog_version": int(row["catalog_version"]),
                    "active": bool(row["active"]),
                    "text_indexed": build_document_text(row, mode=text_mode),  # type: ignore[arg-type]
                }
                points.append(
                    PointStruct(
                        id=str(row["record_id"]),
                        vector=vectors[idx].tolist(),
                        payload=payload,
                    )
                )
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=wait,
            )
            total_upserted += len(points)
        return total_upserted

    def delete_by_record_ids(self, record_ids: Sequence[str], wait: bool = True) -> None:
        """Elimina puntos de la colección por su record_id (UUIDv5)."""
        if not record_ids:
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=list(record_ids)),
            wait=wait,
        )

    def get_by_id(self, record_id: str) -> dict[str, Any] | None:
        """Recupera un punto directamente por su record_id; devuelve None si no existe."""
        try:
            records = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[record_id],
                with_payload=True,
                with_vectors=False,
            )
        except UnexpectedResponse:
            return None
        if not records:
            return None
        return dict(records[0].payload or {})

    def wait_until_indexed(self, timeout_sec: float = 30.0) -> dict[str, Any]:
        """Espera a que la colección quede en estado green y con HNSW indexado."""
        import time

        deadline = time.perf_counter() + timeout_sec
        while True:
            status = self.get_status()
            if (
                status.get("exists")
                and "green" in str(status.get("status", "")).lower()
                and (status.get("points_count", 0) == 0 or status.get("indexed_vectors_count", 0) > 0)
            ):
                return status
            if time.perf_counter() >= deadline:
                return status
            time.sleep(0.5)

    def get_status(self) -> dict[str, Any]:
        """Devuelve el estado actual de la colección, recuento e índices."""
        self.check_health()
        if not self.client.collection_exists(self.collection_name):
            return {"exists": False, "points_count": 0}
        info = self.client.get_collection(self.collection_name)
        return {
            "exists": True,
            "collection_name": self.collection_name,
            "status": str(info.status),
            "points_count": int(info.points_count or 0),
            "indexed_vectors_count": int(info.indexed_vectors_count or 0),
            "payload_schema": list((info.payload_schema or {}).keys()),
        }

    def apply_catalog_events(
        self,
        events_df: pd.DataFrame,
        encoder: Any,
        text_mode: str = "enriched",
        wait: bool = True,
    ) -> dict[str, Any]:
        """Aplica eventos ordenados por sequence (altas, actualizaciones y bajas) de forma idempotente."""
        self.check_health()
        ordered = events_df.sort_values("sequence", kind="mergesort").reset_index(drop=True)

        updated_ids: list[str] = []
        inserted_ids: list[str] = []
        deleted_ids: list[str] = []

        for _, row in ordered.iterrows():
            op = str(row["operation"]).strip().upper()
            record_id = str(row["record_id"])
            if op == "UPSERT":
                existed = self.get_by_id(record_id) is not None
                text = build_document_text(row, mode=text_mode)  # type: ignore[arg-type]
                vec = encoder.encode_passages([text], batch_size=1, show_progress_bar=False)
                self.upsert_products(
                    pd.DataFrame([row]),
                    vec,
                    text_mode=text_mode,
                    batch_size=1,
                    wait=wait,
                )
                if existed:
                    updated_ids.append(record_id)
                else:
                    inserted_ids.append(record_id)
            elif op == "DELETE":
                self.delete_by_record_ids([record_id], wait=wait)
                deleted_ids.append(record_id)
            else:
                raise ValueError(f"Operación no soportada en eventos: {op}")

        status = self.get_status()
        return {
            "events_processed": len(ordered),
            "updated_count": len(updated_ids),
            "inserted_count": len(inserted_ids),
            "deleted_count": len(deleted_ids),
            "updated_ids": updated_ids,
            "inserted_ids": inserted_ids,
            "deleted_ids": deleted_ids,
            "final_points_count": status["points_count"],
        }

    def safe_cleanup(self, confirm_token: str | None) -> bool:
        """Elimina la colección solo si el token coincide con DELETE:<collection_name>."""
        expected = f"DELETE:{self.collection_name}"
        if confirm_token != expected:
            return False
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
            return True
        return False
