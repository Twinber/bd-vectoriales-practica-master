"""Carga y saneamiento de los conjuntos de datos de Aurum Market."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import pandas as pd


NULL_SENTINELS = {"", "nan", "none", "null", "na", "n/a"}


def clean_optional_str(value: object) -> Optional[str]:
    """Convierte valores nulos o centinelas de texto en None."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text.lower() in NULL_SENTINELS:
        return None
    return text


def clean_required_str(value: object, fallback: str = "") -> str:
    """Normaliza un campo textual obligatorio evitando literales 'nan'."""
    cleaned = clean_optional_str(value)
    return cleaned if cleaned is not None else fallback


def build_document_text(
    row: pd.Series | dict,
    mode: Literal["base", "enriched"] = "base",
) -> str:
    """Construye el texto indexable de un producto según la estrategia elegida.

    - ``base``: usa el campo ``text`` saneado (con respaldo a ``title`` si está vacío).
    - ``enriched``: antepone metadatos explícitos saneados (título, marca, color)
      al cuerpo descriptivo, evitando duplicar campos vacíos.
    """
    title = clean_required_str(row.get("title"))
    brand = clean_optional_str(row.get("brand"))
    color = clean_optional_str(row.get("color"))
    raw_text = clean_required_str(row.get("text"))

    if mode == "base":
        return raw_text if raw_text else title

    parts: list[str] = []
    if title:
        parts.append(f"Producto: {title}")
    if brand:
        parts.append(f"Marca: {brand}")
    if color:
        parts.append(f"Color: {color}")
    if raw_text and raw_text != title:
        parts.append(f"Descripción: {raw_text}")
    return ". ".join(parts)


def load_catalog(csv_path: str | Path) -> pd.DataFrame:
    """Carga el catálogo completo o de muestra aplicando saneamiento de nulos."""
    df = pd.read_csv(csv_path, keep_default_na=True)
    df["record_id"] = df["record_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["title"] = df["title"].map(clean_required_str)
    df["brand"] = df["brand"].map(clean_optional_str)
    df["color"] = df["color"].map(clean_optional_str)
    df["locale"] = df["locale"].map(lambda v: clean_required_str(v, fallback="es"))
    df["text"] = df["text"].map(clean_required_str)
    df["catalog_version"] = df["catalog_version"].astype(int)
    df["active"] = df["active"].astype(bool)
    return df


def load_dev_queries(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga las consultas de desarrollo y sus juicios ESCI."""
    base = Path(data_dir)
    queries = pd.read_csv(base / "consultas_desarrollo.csv")
    qrels = pd.read_csv(base / "relevancias_desarrollo.csv")
    queries["query_text"] = queries["query_text"].map(clean_required_str)
    qrels["product_id"] = qrels["product_id"].astype(str).str.strip()
    qrels["relevance"] = qrels["relevance"].astype(int)
    return queries, qrels


def load_eval_queries(data_dir: str | Path) -> pd.DataFrame:
    """Carga las consultas ciegas de evaluación."""
    df = pd.read_csv(Path(data_dir) / "consultas_evaluacion.csv")
    df["query_text"] = df["query_text"].map(clean_required_str)
    return df


def load_filtered_queries(data_dir: str | Path) -> pd.DataFrame:
    """Carga las consultas con restricción de marca."""
    df = pd.read_csv(Path(data_dir) / "consultas_filtradas.csv")
    df["query_text"] = df["query_text"].map(clean_required_str)
    df["filter_value"] = df["filter_value"].map(clean_required_str)
    return df


def load_catalog_events(data_dir: str | Path) -> pd.DataFrame:
    """Carga los eventos ordenados por sequence manteniendo saneamiento."""
    df = pd.read_csv(Path(data_dir) / "eventos_catalogo.csv")
    df = df.sort_values("sequence", kind="mergesort").reset_index(drop=True)
    df["record_id"] = df["record_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["title"] = df["title"].map(clean_required_str)
    df["brand"] = df["brand"].map(clean_optional_str)
    df["color"] = df["color"].map(clean_optional_str)
    df["locale"] = df["locale"].map(lambda v: clean_required_str(v, fallback="es"))
    df["text"] = df["text"].map(clean_required_str)
    df["catalog_version"] = df["catalog_version"].astype(int)
    df["active"] = df["active"].astype(bool)
    return df


def load_duplicate_cases(
    data_dir: str | Path, split: Literal["dev", "eval"] = "dev"
) -> pd.DataFrame:
    """Carga los casos de altas para desarrollo o evaluación."""
    filename = "altas_desarrollo.csv" if split == "dev" else "altas_evaluacion.csv"
    df = pd.read_csv(Path(data_dir) / filename)
    df["incoming_id"] = df["incoming_id"].astype(str).str.strip()
    df["title"] = df["title"].map(clean_required_str)
    df["brand"] = df["brand"].map(clean_optional_str)
    df["color"] = df["color"].map(clean_optional_str)
    df["text"] = df["text"].map(clean_required_str)
    return df
