"""Comparativa controlada de representaciones (léxico vs. embeddings densos) en desarrollo."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from dotenv import load_dotenv

from src.data.loader import load_catalog, load_dev_queries
from src.embeddings.dense import DenseEncoder, build_catalog_texts, exact_matrix_search
from src.embeddings.lexical import TfidfRetriever
from src.evaluation.metrics import evaluate_ranking, summarize_latencies_ms


def run_dense_experiment(
    catalog,
    queries,
    qrels,
    model_name: str,
    text_mode: str,
    passage_prefix: str,
    query_prefix: str,
    max_seq_length: int,
    cache_dir: Path,
) -> dict:
    """Codifica el catálogo (con caché local) y evalúa sobre las consultas de desarrollo."""
    safe_name = model_name.replace("/", "__")
    vec_path = cache_dir / f"{safe_name}__{text_mode}__len{max_seq_length}.npy"

    encoder = DenseEncoder(
        model_name=model_name,
        device="cpu",
        passage_prefix=passage_prefix,
        query_prefix=query_prefix,
        normalize_embeddings=True,
        max_seq_length=max_seq_length,
    )
    t0 = time.perf_counter()
    if vec_path.exists():
        doc_vectors = np.load(vec_path)
        encode_sec = 0.0
    else:
        texts = build_catalog_texts(catalog, text_mode=text_mode)
        doc_vectors = encoder.encode_passages(texts, batch_size=64, show_progress_bar=True)
        np.save(vec_path, doc_vectors)
        encode_sec = time.perf_counter() - t0

    q_vectors = encoder.encode_queries(queries["query_text"].tolist())

    preds = {}
    latencies = []
    for idx, q in queries.iterrows():
        res, lat = exact_matrix_search(catalog, doc_vectors, q_vectors[idx], top_k=10)
        preds[q["query_id"]] = [r.product_id for r in res]
        latencies.append(lat)

    report = evaluate_ranking(preds, qrels, k=10, min_relevance=2)
    lat_summary = summarize_latencies_ms(latencies)
    return {
        "name": f"{model_name} ({text_mode}, len={max_seq_length})",
        "model": model_name,
        "text_mode": text_mode,
        "max_seq_length": max_seq_length,
        "dimension": encoder.dimension,
        "encode_seconds": round(encode_sec, 2),
        "ndcg_at_10": report["ndcg_at_10"],
        "recall_at_10": report["recall_at_10"],
        "mrr_at_10": report["mrr_at_10"],
        "latency_p50_ms": lat_summary["latency_p50_ms"],
        "latency_p95_ms": lat_summary["latency_p95_ms"],
        "per_query": report["per_query"],
    }


def main() -> None:
    load_dotenv()
    data_dir = Path("../datos")
    cache_dir = Path(".cache/embeddings")
    cache_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(data_dir / "catalogo_productos.csv.gz")
    queries, qrels = load_dev_queries(data_dir)

    results = []

    # 1. Baseline léxico TF-IDF
    tfidf = TfidfRetriever(catalog, text_mode="base")
    preds_lex, lat_lex = {}, []
    for _, q in queries.iterrows():
        res, lat = tfidf.search(q["query_text"], top_k=10)
        preds_lex[q["query_id"]] = [r.product_id for r in res]
        lat_lex.append(lat)
    rep_lex = evaluate_ranking(preds_lex, qrels, k=10, min_relevance=2)
    lat_lex_sum = summarize_latencies_ms(lat_lex)
    results.append(
        {
            "name": "TF-IDF (base)",
            "model": "tfidf-ngram-1-2",
            "text_mode": "base",
            "max_seq_length": None,
            "dimension": int(tfidf.doc_matrix.shape[1]),
            "encode_seconds": 0.0,
            "ndcg_at_10": rep_lex["ndcg_at_10"],
            "recall_at_10": rep_lex["recall_at_10"],
            "mrr_at_10": rep_lex["mrr_at_10"],
            "latency_p50_ms": lat_lex_sum["latency_p50_ms"],
            "latency_p95_ms": lat_lex_sum["latency_p95_ms"],
            "per_query": rep_lex["per_query"],
        }
    )

    # 2. Comparativa densa:
    #    a) MiniLM-L12-v2 (sin prefijos, 128 tokens)
    #    b) multilingual-e5-small (prefijos E5, texto base, 256 tokens)
    #    c) multilingual-e5-small (prefijos E5, texto enriquecido, 256 tokens)
    experiments = [
        ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "base", "", "", 128),
        ("intfloat/multilingual-e5-small", "base", "passage: ", "query: ", 256),
        ("intfloat/multilingual-e5-small", "enriched", "passage: ", "query: ", 256),
    ]
    for model_name, mode, p_pref, q_pref, max_len in experiments:
        res = run_dense_experiment(
            catalog, queries, qrels, model_name, mode, p_pref, q_pref, max_len, cache_dir
        )
        results.append(res)

    out_path = cache_dir / "representation_comparison.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== COMPARATIVA EN DESARROLLO (15.000 productos) ===")
    for r in results:
        print(
            f"{r['name']:62s} | dim={r['dimension']:5d} | "
            f"nDCG@10={r['ndcg_at_10']:.4f} | Recall@10={r['recall_at_10']:.4f} | "
            f"MRR@10={r['mrr_at_10']:.4f} | encode={r['encode_seconds']}s"
        )


if __name__ == "__main__":
    main()
