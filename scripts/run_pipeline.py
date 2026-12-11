"""Script único para reproducir ingesta, evaluación, eventos y artefactos finales."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import yaml
from dotenv import load_dotenv

from src.data.loader import (
    load_catalog,
    load_catalog_events,
    load_dev_queries,
    load_duplicate_cases,
    load_eval_queries,
    load_filtered_queries,
)
from src.embeddings.dense import DenseEncoder, build_catalog_texts
from src.evaluation.metrics import (
    ann_fidelity_at_k,
    evaluate_ranking,
    summarize_latencies_ms,
)
from src.search.duplicates import DuplicateDetector, evaluate_duplicate_predictions
from src.search.engine import QdrantSearchEngine
from src.storage.qdrant_store import QdrantCatalogStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline completo Aurum Market")
    parser.add_argument("--config", default="config.yaml", help="Ruta a config.yaml")
    parser.add_argument("--sample", action="store_true", help="Usar catalogo_muestra.csv (1.500)")
    args = parser.parse_args()

    load_dotenv()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    data_dir = Path(os.getenv("DATA_DIR", cfg["data"]["data_dir"]))
    catalog_path = data_dir / (
        "catalogo_muestra.csv" if args.sample else "catalogo_productos.csv.gz"
    )
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6335")
    collection_name = os.getenv("QDRANT_COLLECTION", cfg["qdrant"]["collection_name"])
    allow_reset = os.getenv("ALLOW_COLLECTION_RESET", "false").lower() == "true"

    emb_cfg = cfg["embeddings"]
    qd_cfg = cfg["qdrant"]
    ev_cfg = cfg["evaluation"]

    # 1. Cargar catálogo y generar/cargar embeddings
    catalog = load_catalog(catalog_path)
    encoder = DenseEncoder(
        model_name=emb_cfg["model_name"],
        device=os.getenv("EMBEDDING_DEVICE", emb_cfg["device"]),
        passage_prefix=emb_cfg["passage_prefix"],
        query_prefix=emb_cfg["query_prefix"],
        normalize_embeddings=emb_cfg["normalize_embeddings"],
        max_seq_length=emb_cfg["max_seq_length"],
    )

    cache_dir = Path(".cache/embeddings")
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = emb_cfg["model_name"].replace("/", "__")
    tag = "sample" if args.sample else "full"
    vec_cache = cache_dir / f"{safe_name}__{emb_cfg['text_mode']}__len{emb_cfg['max_seq_length']}.npy"

    if not args.sample and vec_cache.exists():
        doc_vectors = np.load(vec_cache)
    else:
        texts = build_catalog_texts(catalog, text_mode=emb_cfg["text_mode"])
        doc_vectors = encoder.encode_passages(
            texts, batch_size=emb_cfg["batch_size"], show_progress_bar=True
        )
        if not args.sample:
            np.save(vec_cache, doc_vectors)

    # 2. Configurar colección Qdrant e ingesta idempotente
    store = QdrantCatalogStore(url=qdrant_url, collection_name=collection_name)
    store.ensure_collection(
        vector_size=emb_cfg["dimension"],
        distance=qd_cfg["distance"],
        m=qd_cfg["hnsw"]["m"],
        ef_construct=qd_cfg["hnsw"]["ef_construct"],
        full_scan_threshold=qd_cfg["hnsw"]["full_scan_threshold"],
        payload_indexes=qd_cfg["payload_indexes"],
        allow_reset=allow_reset,
    )
    store.upsert_products(
        catalog,
        doc_vectors,
        text_mode=emb_cfg["text_mode"],
        batch_size=256,
        wait=True,
    )
    index_status = store.wait_until_indexed(timeout_sec=30.0)

    engine = QdrantSearchEngine(
        store=store,
        encoder=encoder,
        default_hnsw_ef=qd_cfg["search"]["hnsw_ef"],
    )

    # 3. Evaluación en desarrollo + fidelidad ANN + latencia
    dev_queries, dev_qrels = load_dev_queries(data_dir)
    q_vecs = encoder.encode_queries(dev_queries["query_text"].tolist())

    hnsw_preds = {}
    exact_preds = {}
    fidelities = []
    for idx, q in dev_queries.iterrows():
        res_hnsw, _ = engine.search_by_vector(
            q_vecs[idx], top_k=ev_cfg["top_k"], exact=False, hnsw_ef=qd_cfg["search"]["hnsw_ef"]
        )
        res_exact, _ = engine.search_by_vector(
            q_vecs[idx], top_k=ev_cfg["top_k"], exact=True
        )
        hnsw_ids = [r.product_id for r in res_hnsw]
        exact_ids = [r.product_id for r in res_exact]
        hnsw_preds[q["query_id"]] = hnsw_ids
        exact_preds[q["query_id"]] = exact_ids
        fidelities.append(ann_fidelity_at_k(exact_ids, hnsw_ids, k=ev_cfg["top_k"]))

    ranking_report = evaluate_ranking(
        hnsw_preds,
        dev_qrels,
        k=ev_cfg["top_k"],
        min_relevance=ev_cfg["min_relevance_for_binary_metrics"],
    )

    # Latencias reproducibles con calentamiento
    for _ in range(ev_cfg["latency_warmup_runs"]):
        engine.search(dev_queries.iloc[0]["query_text"], top_k=ev_cfg["top_k"])
    latencies_e2e = []
    latencies_qdrant = []
    for _ in range(ev_cfg["latency_repeats"]):
        for idx, q in dev_queries.iterrows():
            _, lat_e2e = engine.search(q["query_text"], top_k=ev_cfg["top_k"])
            _, lat_qd = engine.search_by_vector(q_vecs[idx], top_k=ev_cfg["top_k"])
            latencies_e2e.append(lat_e2e)
            latencies_qdrant.append(lat_qd)

    lat_e2e_summary = summarize_latencies_ms(latencies_e2e)
    lat_qd_summary = summarize_latencies_ms(latencies_qdrant)

    # 4. Consultas filtradas por marca
    filtered_df = load_filtered_queries(data_dir)
    filtered_checks = []
    for _, fq in filtered_df.iterrows():
        res_f, _ = engine.search(
            fq["query_text"], top_k=ev_cfg["top_k"], brand=fq["filter_value"]
        )
        all_match = len(res_f) > 0 and all(r.brand == fq["filter_value"] for r in res_f)
        filtered_checks.append(
            {
                "workload_id": fq["workload_id"],
                "brand": fq["filter_value"],
                "returned": len(res_f),
                "all_match_brand": all_match,
            }
        )

    # 5. Duplicados en desarrollo y evaluación ciega
    threshold = float(ev_cfg["duplicates"]["score_threshold"])
    detector = DuplicateDetector(
        engine=engine,
        score_threshold=threshold,
        text_mode=emb_cfg["text_mode"],
        candidate_top_k=ev_cfg["duplicates"]["candidate_top_k"],
    )
    dev_dup_df = load_duplicate_cases(data_dir, split="dev")
    dev_dup_decs = detector.predict_batch(dev_dup_df)
    dup_metrics = evaluate_duplicate_predictions(dev_dup_decs, dev_dup_df)

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 6. Generar resultados_busqueda.csv (12 consultas ciegas x top-10)
    eval_queries = load_eval_queries(data_dir)
    busqueda_path = artifacts_dir / "resultados_busqueda.csv"
    with busqueda_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["evaluation_id", "rank", "product_id", "score"])
        for _, eq in eval_queries.iterrows():
            res_eq, _ = engine.search(eq["query_text"], top_k=ev_cfg["top_k"])
            seen: set[str] = set()
            rank_num = 1
            for r in res_eq:
                if r.product_id in seen:
                    continue
                seen.add(r.product_id)
                writer.writerow([eq["evaluation_id"], rank_num, r.product_id, round(r.score, 6)])
                rank_num += 1

    # 7. Generar resultados_duplicados.csv (14 casos ciegos)
    eval_dup_df = load_duplicate_cases(data_dir, split="eval")
    eval_dup_decs = detector.predict_batch(eval_dup_df)
    duplicados_path = artifacts_dir / "resultados_duplicados.csv"
    with duplicados_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["incoming_id", "predicted_duplicate", "matched_product_id", "score"])
        for d in eval_dup_decs:
            writer.writerow(
                [
                    d.incoming_id,
                    "true" if d.predicted_duplicate else "false",
                    d.matched_product_id or "",
                    round(d.score, 6),
                ]
            )

    # 8. Aplicar 24 eventos ordenados y verificar idempotencia
    events_df = load_catalog_events(data_dir)
    ev_pass1 = store.apply_catalog_events(events_df, encoder, text_mode=emb_cfg["text_mode"])
    ev_pass2 = store.apply_catalog_events(events_df, encoder, text_mode=emb_cfg["text_mode"])

    # 9. Guardar metricas_desarrollo.json
    metrics_payload = {
        "catalog_mode": tag,
        "catalog_records_loaded": len(catalog),
        "index_status": index_status,
        "model": emb_cfg["model_name"],
        "text_mode": emb_cfg["text_mode"],
        "distance": qd_cfg["distance"],
        "hnsw_ef": qd_cfg["search"]["hnsw_ef"],
        "ndcg_at_10": ranking_report["ndcg_at_10"],
        "recall_at_10": ranking_report["recall_at_10"],
        "mrr_at_10": ranking_report["mrr_at_10"],
        "min_relevance_for_binary_metrics": ev_cfg["min_relevance_for_binary_metrics"],
        "ann_fidelity_at_10": round(float(np.mean(fidelities)), 4),
        "latency_p50_ms": lat_e2e_summary["latency_p50_ms"],
        "latency_p95_ms": lat_e2e_summary["latency_p95_ms"],
        "qdrant_only_latency_p50_ms": lat_qd_summary["latency_p50_ms"],
        "qdrant_only_latency_p95_ms": lat_qd_summary["latency_p95_ms"],
        "filtered_queries": filtered_checks,
        "duplicates_dev": {
            "score_threshold": threshold,
            **dup_metrics,
        },
        "events_verification": {
            "pass_1_final_count": ev_pass1["final_points_count"],
            "pass_2_final_count": ev_pass2["final_points_count"],
            "idempotent": ev_pass1["final_points_count"] == ev_pass2["final_points_count"],
        },
    }
    metrics_path = artifacts_dir / "metricas_desarrollo.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Pipeline completado:")
    print(f" - {busqueda_path}")
    print(f" - {duplicados_path}")
    print(f" - {metrics_path}")
    print(json.dumps({k: metrics_payload[k] for k in ["ndcg_at_10", "recall_at_10", "mrr_at_10", "ann_fidelity_at_10", "latency_p50_ms", "latency_p95_ms"]}, indent=2))


if __name__ == "__main__":
    main()
