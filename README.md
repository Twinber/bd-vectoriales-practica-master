# Aurum Market — Motor de Búsqueda Semántica y Control de Catálogo

Sistema de descubrimiento semántico y detección de altas duplicadas sobre un catálogo e-commerce de 15.000 productos en español, construido con `intfloat/multilingual-e5-small` y **Qdrant** (SDK nativo `qdrant-client`).

---

## 1. Requisitos

- **Python** `>= 3.12`
- **uv** (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **Docker** y **Docker Compose** (`docker compose` o `docker-compose`) para levantar Qdrant en local
- ~2 GB de disco libre (dependencias, modelo `multilingual-e5-small` y almacenamiento de Qdrant)
- Carpeta `datos/` con los CSV del caso (por defecto se espera en `../datos`, configurable mediante `DATA_DIR` en `.env`)

---

## 2. Instalación y arranque rápido

Desde la raíz del repositorio (`aurum-market/`):

```bash
# 1. Crear entorno e instalar dependencias fijadas en uv.lock
uv sync

# 2. Copiar plantilla de variables de entorno (sin secretos)
cp .env.example .env
# Si los CSV están en otra ruta distinta a ../datos, editar DATA_DIR en .env

# 3. Levantar Qdrant local (puerto 6335 HTTP / 6336 gRPC)
docker compose up -d   # o `docker-compose up -d` según la versión instalada
curl -sSf http://localhost:6335/readyz
```

---

## 3. Variables de entorno (`.env`)

| Variable | Valor por defecto | Descripción |
| :--- | :--- | :--- |
| `QDRANT_URL` | `http://localhost:6335` | URL del servicio Qdrant local |
| `QDRANT_COLLECTION` | `aurum_products` | Nombre de la colección vectorial |
| `DATA_DIR` | `../datos` | Carpeta con los CSV de entrada |
| `CONFIG_PATH` | `config.yaml` | Configuración reproducible del experimento |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Modelo de embeddings densos |
| `EMBEDDING_DEVICE` | `cpu` | Dispositivo de inferencia (`cpu` o `cuda`) |
| `ALLOW_COLLECTION_RESET` | `false` | Evita recrear la colección por accidente |
| `CONFIRM_CLEANUP` | *(vacío)* | Debe ser `DELETE:<colección>` para borrar |

---

## 4. Comandos principales y tiempos aproximados

```bash
# Prueba rápida sobre la muestra de 1.500 productos (~50 s en CPU)
uv run aurum-run --sample

# Ejecución completa en entorno limpio sobre los 15.000 productos (~8 min en CPU; <20 s con caché)
uv run aurum-run

# Si la colección ya existía y quieres recrearla desde cero:
ALLOW_COLLECTION_RESET=true uv run aurum-run

# Comparativa de representaciones en desarrollo (TF-IDF vs MiniLM vs E5-small base/enriched)
uv run aurum-compare

# Búsqueda interactiva desde terminal (global, filtrada o exacta)
uv run aurum-search "estantes sin taladro" --top-k 5
uv run aurum-search "zapatillas correr" --brand NIKE --top-k 5
uv run aurum-search "estantes sin taladro" --exact --config config.yaml

# Suite de pruebas unitarias e integración
uv run pytest -v
```

#### Referencia de flags CLI

- **`aurum-run`**
  - `--config <ruta>`: fichero de configuración YAML (por defecto `config.yaml`).
  - `--sample`: ejecuta el flujo sobre `catalogo_muestra.csv` (1.500 productos) en lugar del catálogo completo.
- **`aurum-search <query>`**
  - `--top-k <n>`: número máximo de resultados a devolver (por defecto `5`).
  - `--brand <marca>`: filtra por coincidencia exacta de marca dentro de Qdrant.
  - `--exact`: desactiva HNSW y ejecuta búsqueda exacta (`exact=True`) como oráculo.
  - `--config <ruta>`: fichero de configuración YAML (por defecto `config.yaml`).
- **`aurum-compare`**
  - No recibe flags; compara en desarrollo `TF-IDF`, `MiniLM-L12-v2` y `multilingual-e5-small` (`base` y `enriched`).

### Salidas generadas en `artifacts/`
- `resultados_busqueda.csv`: top-10 por cada consulta de `consultas_evaluacion.csv` (120 filas, IDs únicos por consulta).
- `resultados_duplicados.csv`: predicción y candidato más cercano para `altas_evaluacion.csv` (14 filas).
- `metricas_desarrollo.json`: `ndcg_at_10`, `recall_at_10`, `mrr_at_10`, fidelidad ANN, latencias `p50`/`p95`, métricas de duplicados y verificación de eventos.

---

## 5. Estructura del proyecto

```text
├── config.yaml                 # Configuración final (modelo, HNSW, payload indexes, umbral)
├── docker-compose.yml          # Servicio Qdrant v1.20.2 con volumen local ./qdrant_storage
├── src/
│   ├── data/                   # Carga de CSV, saneamiento de nulos y plantillas textuales
│   ├── embeddings/             # Baseline léxico TF-IDF y encoder denso E5 (prefijos + L2)
│   ├── storage/                # Cliente nativo Qdrant: colección, upsert idempotente y eventos
│   ├── search/                 # Interfaz común de búsqueda (global, filtrada, exacta, duplicados)
│   └── evaluation/             # Métricas ESCI (nDCG@10, Recall@10, MRR@10), latencia y fidelidad
├── scripts/                    # Ejecución reproducible (run_pipeline.py, compare_representations.py)
├── tests/                      # Pruebas de contratos, idempotencia, filtros, mutaciones y CSVs
├── artifacts/                  # Resultados finales generados
└── docs/                       # Diagrama de arquitectura (arquitectura.svg) e informe PDF
```

---

## 6. Limpieza segura y solución de fallos comunes

- **`docker compose` vs `docker-compose`:** en sistemas con Compose v1 usa `docker-compose up -d`; con plugin v2 usa `docker compose up -d`.
- **No encuentra los CSV:** verifica `DATA_DIR` en `.env` (por defecto `../datos` relativo a `aurum-market/`).
- **Puerto ocupado:** si el puerto `6335` estuviera en uso, cambia `6335:6333` en `docker-compose.yml` y `QDRANT_URL` en `.env`.
- **Qdrant no responde:** verifica con `docker compose ps` (o `docker-compose ps`) y `docker compose logs qdrant`.
- **Caché de embeddings:** la primera ejecución completa codifica los 15.000 productos en `.cache/embeddings/` (~22 MB); si cambias el modelo o la plantilla, borra `.cache/embeddings/` y lanza con `ALLOW_COLLECTION_RESET=true`.
- **Detener y limpiar:** `docker compose down` detiene el contenedor conservando los datos; `docker compose down -v` elimina los volúmenes locales.
