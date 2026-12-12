# CreditFraud-Detection

A credit card fraud detection system built as an end-to-end **MLOps** project: data preprocessing, model training, experiment tracking, packaging and serving.

## Live Demo (Google Cloud Run)

The serving API (`FastAPI` + `ONNX Runtime`, backed by a GCS-mounted model volume) is deployed live on **Google Cloud Run**:

- **Interactive Swagger UI (Test in Browser):** [https://credit-fraud-api-iydxdp5w2a-as.a.run.app/docs](https://credit-fraud-api-iydxdp5w2a-as.a.run.app/docs)
- **Health Check:** [https://credit-fraud-api-iydxdp5w2a-as.a.run.app/health](https://credit-fraud-api-iydxdp5w2a-as.a.run.app/health)
- **Model Metadata & Test Metrics:** [https://credit-fraud-api-iydxdp5w2a-as.a.run.app/model-info](https://credit-fraud-api-iydxdp5w2a-as.a.run.app/model-info)

> *Note: The service runs serverless with `min-instances=0`, so the first request after an idle period may take a few seconds to cold-start.*

## Overview

- **Task:** Binary classification of credit card transactions (`0`: legitimate, `1`: fraud).
- **Data:** [Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) with **568,630** transactions, 28 anonymized features (`V1`–`V28`) and the transaction amount (`Amount`). After cleaning and leakage-safe deduplication, **552,035** rows are stratified into **70% train / 15% valid / 15% test**.
- **Models:** **Logistic Regression** (baseline) vs. **LightGBM**.

### Dataset description

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | int | Row identifier. Dropped before training because it leaks the label. |
| `V1`–`V28` | float | 28 features (variables) transformed with **Principal Component Analysis (PCA)**. The original transaction attributes are not disclosed for privacy reasons. |
| `Amount` | float | Transaction amount. It is the only feature not produced by PCA, so it is scaled (`StandardScaler`, fitted on train) together with `V1`–`V28`. |
| `Class` | int | Label: `0` = legitimate, `1` = fraud. The 2023 dataset is balanced (about 50/50). |

```text
CreditFraud-Detection/
├── .github/workflows/  # CI/CD (cicd.yml) and Continuous Training (retrain.yml)
├── data/               # Raw & processed data (tracked by DVC on GCS, not Git)
├── fe/                 # Next.js web frontend (dashboard, single and CSV batch prediction)
├── infra/              # Terraform IaC for GCP (Artifact Registry, GCS, IAM, WIF)
├── models/             # Trained models (.pkl, fraud_pipeline.onnx) and metrics.json
├── monitoring/         # Prometheus & Grafana configuration and dashboards
├── reports/figures/    # Learning curves and confusion matrix plots
├── src/                # preprocess.py, train.py, tracking.py, gate.py, serve.py, monitor.py
├── tests/              # Unit & integration tests
├── Dockerfile          # Multi-stage: serve (ONNX, default) and train targets
├── docker-compose.yml  # Local stack (MLflow, API, frontend, Prometheus, Grafana, train)
├── dvc.yaml            # Reproducible pipeline: preprocess -> train
├── params.yaml         # Preprocessing, training, gate and monitoring parameters
└── pyproject.toml      # Dependency groups (serve by default, [train], [dev])
```

## Results (Test Set)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(baseline)* | 0.9938 | 0.9949 | 0.9783 | 0.9515 | 0.9647 |
| **LightGBM** | **1.0000** | **0.9999** | **0.9996** | **1.0000** | **0.9998** |

*(Full valid and test results are written to `models/metrics.json` after training.)*

![Learning curves: train vs test](reports/figures/learning_curves.png)

## Getting Started

### 1. Get the data
Download `creditcard_2023.csv` from Kaggle into `data/creditcard_2023.csv`, or use the Kaggle CLI:

```bash
kaggle datasets download -d nelgiriyewithana/credit-card-fraud-detection-dataset-2023 -p data --unzip
```

### 2. Run locally

```bash
pip install -e ".[train,dev]"

# Clean, split and scale the data
python -m src.preprocess

# Train, evaluate and export ONNX (hyper-parameters are read from params.yaml)
python -m src.train

# Run the test suite
python -m pytest -v
```

### 3. Reproducible pipeline with DVC

`dvc.yaml` chains `preprocess -> train`, and every parameter lives in `params.yaml`. Edit a value (e.g. `train.lightgbm.learning_rate`) and DVC re-runs only the affected stages:

```bash
pip install "dvc[gs]"
dvc init
dvc repro          # run the pipeline
dvc metrics show   # compare metrics
```

### 4. Run with Docker

The Dockerfile uses a multi-stage build with two targets (dependencies read directly from `pyproject.toml`). The serving image stays small because it runs on ONNX Runtime instead of shipping `scikit-learn`, `scipy`, `pandas`, `lightgbm` and `mlflow`:

| Target | Dependency group (`pyproject.toml`) | Contents | Used for |
| :--- | :--- | :--- | :--- |
| `serve` *(default)* | `dependencies` (`fastapi`, `uvicorn`, `numpy`, `onnxruntime`) | `src/serve.py` only, non-root user, `HEALTHCHECK` | Serving the API |
| `train` | `.[train]` | All of `src/`, LightGBM, MLflow, ONNX export | Preprocessing and training |

```bash
docker build -t credit-fraud:serve .
docker build -t credit-fraud:train --target train .

# Preprocess and train (MLflow data in the container is stored in ./mlflow-docker)
docker run --rm -v "${PWD}/data:/app/data" credit-fraud:train python -m src.preprocess
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/models:/app/models" \
    -v "${PWD}/mlflow-docker:/app/mlflow" credit-fraud:train

# Serve the API with models mounted read-only from models/
docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" credit-fraud:serve
```

The train container does not share the host `mlflow.db`, because the artifact paths stored there point to host locations. With an MLflow tracking server, pass `-e MLFLOW_TRACKING_URI=http://<host>:5000` so every run logs to the same place.

#### Docker Compose

`docker-compose.yml` runs the whole stack with one command:

| Service | Image | Port | Purpose |
| :--- | :--- | :--- | :--- |
| `mlflow` | `ghcr.io/mlflow/mlflow` | 5000 | Tracking server and artifact store (named volume `mlflow-data`) |
| `api` | `credit-fraud:serve` | 8000 | FastAPI + ONNX Runtime, reads `./models` read-only |
| `fe` | `credit-fraud:fe` | 3001 | Next.js web frontend, proxies `/api/*` to `api:8000` (see [Web Frontend](#web-frontend-nextjs)) |
| `prometheus` | `prom/prometheus` | 9090 | Scrapes `api:8000/metrics` every 15s (named volume `prometheus-data`) |
| `grafana` | `grafana/grafana` | 3000 | Provisioned "Fraud API Monitoring" dashboard (named volume `grafana-data`) |
| `train` | `credit-fraud:train` | - | One-off training job (profile `train`, not started by `up`), logs to the `mlflow` service |

```bash
docker compose up -d --build        # build and start mlflow and api
# MLflow UI: http://localhost:5000   API docs: http://localhost:8000/docs

docker compose --profile train build train                 # build the train image (skipped by a plain `build`)
docker compose run --rm train                              # train (needs data/processed)
docker compose run --rm train python -m src.preprocess     # preprocess first if needed
docker compose restart api           # reload the model after retraining

docker compose down                  # stop containers, keep MLflow history
docker compose down -v               # WARNING: also deletes the mlflow-data volume (all runs)
```

Data and model versioning stay on the host: use `dvc repro` for the reproducible pipeline. The compose `train` service is meant for logging runs into the shared MLflow server; it writes to `./data` and `./models` like the local run does.

## Experiment Tracking (MLflow, local)

Each `python -m src.train` run is logged to MLflow, stored in `mlflow.db` (SQLite) and `mlruns/` (artifacts). Neither is committed to Git.

| Run | What is logged |
| :--- | :--- |
| `training` (parent) | Data directory, preprocessing timestamp, feature count, scaler type, threshold, rows per split; `metrics.json` and `metadata.json` |
| `logistic_regression` (child) | Hyper-parameters; ROC-AUC, PR-AUC, precision, recall, F1 and the 4 confusion-matrix cells on valid/test; the model |
| `lightgbm` (child) | Same as above, plus `best_iteration` and per-round loss/PR-AUC learning curves (`curve_*`) |

The LightGBM pipeline (scaler + model) is registered in the Model Registry as **`credit-fraud-lightgbm`** and accepts raw features.

```bash
python -m src.train                                   # log to sqlite:///mlflow.db
python -m src.train --experiment-name new-experiment  # use another experiment
python -m src.train --no-mlflow                       # disable logging
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://127.0.0.1:5000
```

Change the backend with `--tracking-uri` or the `MLFLOW_TRACKING_URI` environment variable.

## Serving API (FastAPI + ONNX Runtime)

The API loads `models/fraud_pipeline.onnx` (scaler + LightGBM) and the decision threshold from `models/metrics.json`. Inputs are **unscaled** transactions (`V1`–`V28` and `Amount`); the ONNX pipeline applies the same scaling used in training.

```bash
uvicorn src.serve:app --host 0.0.0.0 --port 8000   # docs: http://localhost:8000/docs
```

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| GET | `/health` | API status and whether the model is loaded |
| GET | `/model-info` | Model name, training time, threshold, feature list, test metrics |
| POST | `/predict` | Score a single transaction |
| POST | `/predict/batch` | Score up to 1000 transactions per request |

Example `/predict` request against the deployed Cloud Run API (you can also paste this JSON payload directly into `POST /predict` -> **Try it out** at [/docs](https://credit-fraud-api-iydxdp5w2a-as.a.run.app/docs)):

```bash
curl -X POST "https://credit-fraud-api-iydxdp5w2a-as.a.run.app/predict" \
  -H "Content-Type: application/json" \
  -d '{"V1":0.2631,"V2":0.0255,"V3":-0.1573,"V4":0.0962,"V5":-0.1146,"V6":-0.5677,"V7":-0.0917,"V8":-0.0997,"V9":-0.198,"V10":-0.3763,"V11":0.5736,"V12":-0.4885,"V13":-0.2122,"V14":-0.6018,"V15":1.0763,"V16":-0.6181,"V17":-0.4885,"V18":-0.738,"V19":-0.4056,"V20":0.1461,"V21":0.0946,"V22":-0.1524,"V23":-0.0844,"V24":0.8796,"V25":0.7378,"V26":0.6258,"V27":0.4316,"V28":0.5068,"Amount":7045.76}'
```

Example `/predict` response:

```json
{
  "fraud_probability": 0.9999446868896484,
  "is_fraud": true,
  "threshold": 0.6706289246072397
}
```

Wrong types, missing or extra fields, `NaN`/`inf` values or a negative `Amount` are rejected with `422`. If no model is available, the API still starts and returns `503` on prediction endpoints. Set the model directory with the `MODEL_DIR` environment variable.

## Web Frontend (Next.js)

`fe/` is a Next.js 16 app (TypeScript, Tailwind, shadcn/ui) with a dashboard and a Predict page (single transaction form and CSV batch upload). The browser only talks to the Next.js server; a server-side proxy (`fe/src/app/api/[...path]/route.ts`) forwards an allowlist of endpoints (`GET /health`, `GET /model-info`, `POST /predict`, `POST /predict/batch`) to the FastAPI service, so the API needs no CORS configuration.

Requirements: **Node 24** and a running API (`uvicorn src.serve:app --port 8000` or `docker compose up -d api`).

```powershell
cd fe
npm ci
copy .env.example .env.local   # API_URL=http://localhost:8000
npm run dev                    # http://localhost:3000
```

- Grafana also uses port 3000 in the Docker Compose stack. If it is running, start the frontend on another port: `npm run dev -- -p 3001`.
- `API_URL` is read by the server at runtime. To use the deployed Cloud Run API, set `API_URL=https://credit-fraud-api-iydxdp5w2a-as.a.run.app` in `.env.local`.
- Checks: `npm run lint`, `npm test` (vitest), `npm run build`.

**Sample data (optional).** The "Load sample legit/fraud" buttons and the "Download sample CSV" link read `fe/public/samples.json` and `fe/public/samples.csv`. They hold raw (unscaled) rows from the test split (`V1`..`V28`, `Amount`; the CSV also has `Class`; the JSON has `legit` and `fraud` arrays). Both files are derived from the raw dataset, so they are git-ignored (`fe/public/samples.*`) and must never be committed. Without them the sample buttons are disabled and the rest of the app works normally.

**Docker Compose.** `docker compose up -d --build api fe` serves the frontend at <http://localhost:3001> (host port 3001 because Grafana owns 3000) with `API_URL=http://api:8000`. If the image is built with `fe/public/samples.*` present, those files are baked into it, so do not push that image to a public registry.

**Privacy.** Prediction history is kept only in the browser (`localStorage`, key `cfd.history.v1`, at most 5000 records). It stores the amount, probability, label and time, never the `V1`..`V28` features, and is never sent anywhere. The "Clear history" button on the dashboard removes it.

## Monitoring

```text
API  --/metrics-->  Prometheus (:9090)  -->  Grafana (:3000)       operational health
API  --PREDICTION_LOG_PATH-->  logs/predictions.jsonl  -->  python -m src.monitor   data drift
```

**Operational metrics.** The API exposes Prometheus metrics at `GET /metrics`: request count and latency (labelled by method, route template and status), predictions per class, the `fraud_probability` histogram, and `fraud_api_model_loaded` / `fraud_api_model_info`. With `docker compose up -d`:

- Prometheus: http://localhost:9090 (target `fraud-api` under Status > Targets)
- Grafana: http://localhost:3000, login `admin` / `admin` (override with `GF_SECURITY_ADMIN_PASSWORD`), dashboard **Fraud Detection > Fraud API Monitoring** (request rate, p95 latency, 4xx/5xx rate, predictions per class, fraud rate, probability distribution, model status).

**Drift report.** When `PREDICTION_LOG_PATH` is set (compose sets it to `/app/logs/predictions.jsonl`, mounted at `./logs`), the API appends one JSON line per scored transaction. `src.monitor` compares the last `current_rows` logged transactions with the raw training features (`train.csv` inverted through `scaler.pkl`) using the per-feature Population Stability Index (PSI). A feature is flagged when PSI >= `psi_threshold` (0.2; below 0.1 is stable), and the dataset is flagged when at least `drift_share` (30%) of the features drift. Significance tests such as KS are intentionally not used: on thousands of rows they flag even tiny, harmless shifts. Thresholds live in the `monitor` section of `params.yaml`. Evidently was evaluated but cannot be imported on Python 3.14 with pandas 3, so PSI is implemented directly with numpy.

```bash
python -m src.monitor   # writes reports/drift/drift.json
```

Exit code: `0` no drift, `1` dataset drift, `2` error (for example a missing or empty log). A scheduled job can therefore run `python -m src.monitor || ./retrain.ps1`-style logic and start retraining only when drift is detected. `logs/` and `reports/drift/` are git-ignored. `src.monitor` needs the `train` extra (`pip install ".[train]"`).

**Cloud Run.** Cloud Run provides built-in request, latency and instance metrics in the GCP console. `/metrics` is also served there, but Cloud Run has no Prometheus server by default and no persistent disk, so leave `PREDICTION_LOG_PATH` unset: the prediction log is disabled.
