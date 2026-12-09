"""Esquemas y contratos de datos del sistema."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class ProductRecord(BaseModel):
    """Registro normalizado de un producto del catálogo."""

    record_id: str
    product_id: str
    title: str
    brand: Optional[str] = None
    color: Optional[str] = None
    locale: str = "es"
    text: str
    catalog_version: int = 1
    active: bool = True


class SearchResult(BaseModel):
    """Resultado normalizado devuelto por cualquier motor de recuperación."""

    product_id: str
    record_id: str
    rank: int = Field(..., ge=1)
    title: str
    brand: Optional[str] = None
    color: Optional[str] = None
    active: bool = True
    score: float


class DuplicateDecision(BaseModel):
    """Decisión de control de duplicados para una ficha entrante."""

    incoming_id: str
    predicted_duplicate: bool
    matched_product_id: Optional[str] = None
    score: float
