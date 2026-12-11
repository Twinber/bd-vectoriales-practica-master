"""CLI rápida para ejecutar búsquedas semánticas y filtradas contra Qdrant."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import yaml
from dotenv import load_dotenv

from src.embeddings.dense import DenseEncoder
from src.search.engine import QdrantSearchEngine
from src.storage.qdrant_store import QdrantCatalogStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Búsqueda semántica en Aurum Market")
    parser.add_argument("query", help="Texto de búsqueda")
    parser.add_argument("--top-k", type=int, default=5, help="Número de resultados")
    parser.add_argument("--brand", default=None, help="Filtrar por marca exacta")
    parser.add_argument("--exact", action="store_true", help="Forzar búsqueda exacta (sin HNSW)")
    parser.add_argument("--config", default="config.yaml", help="Ruta a config.yaml")
    args = parser.parse_args()

    load_dotenv()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    emb_cfg = cfg["embeddings"]
    qd_cfg = cfg["qdrant"]

    store = QdrantCatalogStore(
        url=os.getenv("QDRANT_URL", "http://localhost:6335"),
        collection_name=os.getenv("QDRANT_COLLECTION", qd_cfg["collection_name"]),
    )
    encoder = DenseEncoder(
        model_name=emb_cfg["model_name"],
        device=os.getenv("EMBEDDING_DEVICE", emb_cfg["device"]),
        passage_prefix=emb_cfg["passage_prefix"],
        query_prefix=emb_cfg["query_prefix"],
        normalize_embeddings=emb_cfg["normalize_embeddings"],
        max_seq_length=emb_cfg["max_seq_length"],
    )
    engine = QdrantSearchEngine(
        store=store,
        encoder=encoder,
        default_hnsw_ef=qd_cfg["search"]["hnsw_ef"],
    )

    results, latency_ms = engine.search(
        query=args.query,
        top_k=args.top_k,
        brand=args.brand,
        exact=args.exact,
    )

    print(f"\nConsulta: '{args.query}' | marca={args.brand or 'todas'} | {latency_ms:.1f} ms")
    if not results:
        print("Sin resultados.")
        return

    for r in results:
        brand_txt = r.brand or "Sin marca"
        print(f"  #{r.rank:2d} [{r.score:.4f}] ({r.product_id} · {brand_txt}) {r.title}")


if __name__ == "__main__":
    main()
