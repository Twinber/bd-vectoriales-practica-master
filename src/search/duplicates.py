"""Detección de altas potencialmente duplicadas usando Qdrant como generador de candidatos."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader import build_document_text
from src.data.schemas import DuplicateDecision
from src.search.engine import QdrantSearchEngine


class DuplicateDetector:
    """Evalúa si una ficha entrante duplica un producto existente en el catálogo."""

    def __init__(
        self,
        engine: QdrantSearchEngine,
        score_threshold: float = 0.88,
        text_mode: str = "enriched",
        candidate_top_k: int = 5,
    ) -> None:
        self.engine = engine
        self.score_threshold = score_threshold
        self.text_mode = text_mode
        self.candidate_top_k = candidate_top_k

    def predict_batch(self, incoming_df: pd.DataFrame) -> list[DuplicateDecision]:
        """Genera la decisión de duplicado para cada ficha entrante."""
        texts = [
            build_document_text(row, mode=self.text_mode)  # type: ignore[arg-type]
            for _, row in incoming_df.iterrows()
        ]
        # En detección de duplicados comparamos ficha contra ficha (espacio de pasajes)
        vectors = self.engine.encoder.encode_passages(
            texts, batch_size=32, show_progress_bar=False
        )

        decisions: list[DuplicateDecision] = []
        for idx, row in incoming_df.reset_index(drop=True).iterrows():
            candidates, _ = self.engine.search_by_vector(
                query_vector=vectors[idx],
                top_k=self.candidate_top_k,
                active_only=True,
            )
            if not candidates:
                decisions.append(
                    DuplicateDecision(
                        incoming_id=str(row["incoming_id"]),
                        predicted_duplicate=False,
                        matched_product_id=None,
                        score=0.0,
                    )
                )
                continue

            top1 = candidates[0]
            is_dup = top1.score >= self.score_threshold
            decisions.append(
                DuplicateDecision(
                    incoming_id=str(row["incoming_id"]),
                    predicted_duplicate=is_dup,
                    matched_product_id=top1.product_id if is_dup else None,
                    score=round(float(top1.score), 6),
                )
            )
        return decisions


def evaluate_duplicate_predictions(
    decisions: list[DuplicateDecision],
    dev_df: pd.DataFrame,
) -> dict[str, float | int]:
    """Calcula Precision, Recall, F1, FP y FN sobre el conjunto de desarrollo."""
    y_true = dev_df["is_duplicate"].astype(bool).tolist()
    y_pred = [d.predicted_duplicate for d in decisions]

    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Comprobamos también si en los TP coincide exactamente el product_id esperado
    ref_ids = dev_df["reference_product_id"].fillna("").astype(str).tolist()
    exact_id_hits = sum(
        1
        for d, t, ref in zip(decisions, y_true, ref_ids)
        if t and d.predicted_duplicate and d.matched_product_id == ref
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "exact_id_hits": exact_id_hits,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def calibrate_threshold(
    scores: list[float],
    y_true: list[bool],
    step: float = 0.005,
) -> tuple[float, dict[str, float]]:
    """Busca en desarrollo el umbral que maximiza F1 (desempatando por menor FP)."""
    best_thresh = 0.85
    best_f1 = -1.0
    best_fp = 10**9
    best_stats: dict[str, float] = {}

    low = max(0.5, float(np.min(scores)) - 0.01)
    high = min(0.99, float(np.max(scores)) + 0.01)
    for th in np.arange(low, high + step, step):
        preds = [s >= th for s in scores]
        tp = sum(1 for t, p in zip(y_true, preds) if t and p)
        fp = sum(1 for t, p in zip(y_true, preds) if not t and p)
        fn = sum(1 for t, p in zip(y_true, preds) if t and not p)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-9 and fp < best_fp):
            best_f1 = f1
            best_fp = fp
            best_thresh = round(float(th), 4)
            best_stats = {
                "threshold": best_thresh,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
    return best_thresh, best_stats
