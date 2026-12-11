"""Pruebas mínimas de contratos, idempotencia, filtros, mutaciones y formato de salida."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

from src.data.loader import build_document_text, clean_optional_str, load_catalog
from src.data.schemas import SearchResult
from src.storage.qdrant_store import QdrantCatalogStore, QdrantUnavailableError


load_dotenv()


def test_null_sanitization_never_produces_nan_literal() -> None:
    assert clean_optional_str(float("nan")) is None
    assert clean_optional_str("nan") is None
    assert clean_optional_str("  None ") is None
    assert clean_optional_str("NIKE") == "NIKE"

    row = pd.Series({"title": "Zapatilla", "brand": float("nan"), "color": None, "text": ""})
    doc = build_document_text(row, mode="enriched")
    assert "nan" not in doc.lower()
    assert "Marca:" not in doc


def test_catalog_sample_ids_are_unique_uuids() -> None:
    data_dir = Path(os.getenv("DATA_DIR", "../datos"))
    df = load_catalog(data_dir / "catalogo_muestra.csv")
    assert len(df) == 1500
    assert df["record_id"].nunique() == 1500
    assert df["product_id"].nunique() == 1500


def test_qdrant_batch_idempotency_and_mutations() -> None:
    url = os.getenv("QDRANT_URL", "http://localhost:6335")
    store = QdrantCatalogStore(url=url, collection_name="aurum_test_unit")
    try:
        store.check_health()
    except QdrantUnavailableError:
        pytest.skip("Qdrant no está disponible en este entorno")

    try:
        store.ensure_collection(vector_size=4, distance="Cosine", allow_reset=True)
        df = pd.DataFrame(
            [
                {
                    "record_id": "00000000-0000-5000-8000-000000000001",
                    "product_id": "P1",
                    "title": "Producto 1",
                    "brand": "NIKE",
                    "color": None,
                    "locale": "es",
                    "text": "Zapatilla deportiva",
                    "catalog_version": 1,
                    "active": True,
                },
                {
                    "record_id": "00000000-0000-5000-8000-000000000002",
                    "product_id": "P2",
                    "title": "Producto 2",
                    "brand": "Apple",
                    "color": "Negro",
                    "locale": "es",
                    "text": "Tableta ligera",
                    "catalog_version": 1,
                    "active": True,
                },
            ]
        )
        vecs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)

        # Ingesta por lotes (batch_size=1) e idempotencia al repetir
        store.upsert_products(df, vecs, batch_size=1, wait=True)
        assert store.get_status()["points_count"] == 2
        store.upsert_products(df, vecs, batch_size=1, wait=True)
        assert store.get_status()["points_count"] == 2

        # Actualización + borrado
        df_upd = df.iloc[[0]].copy()
        df_upd["catalog_version"] = 2
        store.upsert_products(df_upd, vecs[:1], batch_size=1, wait=True)
        assert store.get_by_id("00000000-0000-5000-8000-000000000001")["catalog_version"] == 2

        store.delete_by_record_ids(["00000000-0000-5000-8000-000000000002"], wait=True)
        assert store.get_by_id("00000000-0000-5000-8000-000000000002") is None
        assert store.get_status()["points_count"] == 1
    finally:
        store.safe_cleanup("DELETE:aurum_test_unit")


def test_search_result_contract() -> None:
    res = SearchResult(
        product_id="B001",
        record_id="uuid-1",
        rank=1,
        title="Demo",
        brand=None,
        color=None,
        active=True,
        score=0.91,
    )
    assert res.rank == 1
    assert res.brand is None


def test_generated_artifacts_format() -> None:
    busqueda = Path("artifacts/resultados_busqueda.csv")
    duplicados = Path("artifacts/resultados_duplicados.csv")
    metricas = Path("artifacts/metricas_desarrollo.json")

    if not (busqueda.exists() and duplicados.exists() and metricas.exists()):
        pytest.skip("Artefactos aún no generados; ejecutar scripts/run_pipeline.py primero")

    # 1. resultados_busqueda.csv: 12 consultas x 10 filas = 120 filas, sin product_id repetido por query
    with busqueda.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120
    by_q: dict[str, list[str]] = {}
    for r in rows:
        by_q.setdefault(r["evaluation_id"], []).append(r["product_id"])
    assert len(by_q) == 12
    for qid, pids in by_q.items():
        assert len(pids) == 10
        assert len(set(pids)) == 10, f"IDs repetidos en {qid}"

    # 2. resultados_duplicados.csv: 14 filas, booleanos en minúsculas, matched vacío si false
    with duplicados.open(encoding="utf-8") as f:
        drows = list(csv.DictReader(f))
    assert len(drows) == 14
    for r in drows:
        assert r["predicted_duplicate"] in {"true", "false"}
        if r["predicted_duplicate"] == "false":
            assert r["matched_product_id"] == ""
        else:
            assert r["matched_product_id"] != ""

    # 3. metricas_desarrollo.json: claves mínimas obligatorias
    m = json.loads(metricas.read_text(encoding="utf-8"))
    for key in ["ndcg_at_10", "recall_at_10", "mrr_at_10", "latency_p50_ms", "latency_p95_ms"]:
        assert key in m
    for fc in m["filtered_queries"]:
        assert fc["all_match_brand"] is True
