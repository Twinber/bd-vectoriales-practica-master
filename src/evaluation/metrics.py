"""Cálculo de métricas de ranking, fidelidad ANN, latencia y duplicados."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def dcg_at_k(relevances: Sequence[int], k: int = 10) -> float:
    """Calcula DCG@k con ganancia exponencial (2^rel - 1) sobre relevancias graduadas."""
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        total += ((2**rel) - 1) / math.log2(idx + 1)
    return total


def ndcg_at_k(
    ranked_product_ids: Sequence[str],
    qrels_map: dict[str, int],
    k: int = 10,
) -> float:
    """Calcula nDCG@k para una consulta dados sus juicios ESCI (E=3, S=2, C=1, I=0)."""
    predicted_rels = [qrels_map.get(pid, 0) for pid in ranked_product_ids[:k]]
    ideal_rels = sorted(qrels_map.values(), reverse=True)[:k]
    idcg = dcg_at_k(ideal_rels, k=k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(predicted_rels, k=k) / idcg


def recall_at_k(
    ranked_product_ids: Sequence[str],
    qrels_map: dict[str, int],
    k: int = 10,
    min_relevance: int = 2,
) -> float:
    """Calcula Recall@k considerando relevantes las etiquetas >= min_relevance (E/S por defecto)."""
    relevant_ids = {pid for pid, rel in qrels_map.items() if rel >= min_relevance}
    if not relevant_ids:
        return 0.0
    hits = len(set(ranked_product_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def mrr_at_k(
    ranked_product_ids: Sequence[str],
    qrels_map: dict[str, int],
    k: int = 10,
    min_relevance: int = 2,
) -> float:
    """Calcula Reciprocal Rank@k para el primer resultado con relevancia >= min_relevance."""
    for idx, pid in enumerate(ranked_product_ids[:k], start=1):
        if qrels_map.get(pid, 0) >= min_relevance:
            return 1.0 / idx
    return 0.0


def evaluate_ranking(
    predictions_by_query: dict[int | str, list[str]],
    qrels_df: pd.DataFrame,
    k: int = 10,
    min_relevance: int = 2,
) -> dict[str, object]:
    """Evalúa nDCG@k, Recall@k y MRR@k sobre un conjunto de consultas con qrels."""
    per_query: list[dict[str, object]] = []
    for query_id, group in qrels_df.groupby("query_id"):
        qrels_map = dict(zip(group["product_id"], group["relevance"]))
        ranked = predictions_by_query.get(query_id, [])
        per_query.append(
            {
                "query_id": int(query_id) if str(query_id).isdigit() else query_id,
                "ndcg_at_10": ndcg_at_k(ranked, qrels_map, k=k),
                "recall_at_10": recall_at_k(ranked, qrels_map, k=k, min_relevance=min_relevance),
                "mrr_at_10": mrr_at_k(ranked, qrels_map, k=k, min_relevance=min_relevance),
            }
        )

    ndcg_mean = float(np.mean([r["ndcg_at_10"] for r in per_query]))
    recall_mean = float(np.mean([r["recall_at_10"] for r in per_query]))
    mrr_mean = float(np.mean([r["mrr_at_10"] for r in per_query]))

    return {
        "ndcg_at_10": round(ndcg_mean, 4),
        "recall_at_10": round(recall_mean, 4),
        "mrr_at_10": round(mrr_mean, 4),
        "min_relevance_threshold": min_relevance,
        "per_query": per_query,
    }


def summarize_latencies_ms(latencies_ms: Iterable[float]) -> dict[str, float]:
    """Resume latencias en milisegundos (p50, p95 y media)."""
    arr = np.asarray(list(latencies_ms), dtype=float)
    if arr.size == 0:
        return {"latency_p50_ms": 0.0, "latency_p95_ms": 0.0, "latency_mean_ms": 0.0}
    return {
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "latency_mean_ms": round(float(np.mean(arr)), 3),
    }


def ann_fidelity_at_k(
    exact_ids: Sequence[str],
    approx_ids: Sequence[str],
    k: int = 10,
) -> float:
    """Fracción de IDs del top-k exacto recuperados por el índice aproximado."""
    exact_top = set(exact_ids[:k])
    if not exact_top:
        return 0.0
    return len(exact_top & set(approx_ids[:k])) / len(exact_top)
