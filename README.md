# Mental Health Score Prediction — End-to-End MLOps

## Project Overview

Predict a student **Mental Health Score** from social-media and lifestyle features, then serve that trained model as a containerized REST API.

This repository takes an sklearn model from local training and MLflow tracking through a self-contained Docker image and a live FastAPI service on Render. The goal is to show a production-oriented ML deployment workflow: train once, register a champion artifact, package it, and ship an API that does not depend on a developer laptop.

---

## Live Demo

- [Live API](https://mental-health-mlops-api.onrender.com)
- [Swagger / OpenAPI](https://mental-health-mlops-api.onrender.com/docs)
- [GitHub Repository](https://github.com/kabir993/mental-health-mlops)

The Render free tier may spin the service down after idle time. The first request after a sleep can take about a minute while the instance starts and the model loads.

---

## Architecture

```mermaid
flowchart LR
    A[Sklearn model] --> B[MLflow tracking and registry]
    B --> C[Champion artifact]
    C --> D[Docker image]
    D --> E[FastAPI]
    E --> F[Render]
    F --> G[REST API]
```

**Why the model is inside the image:** a cloud host cannot reach `host.docker.internal` or a laptop MLflow server. The production image therefore copies the already-trained champion MLflow directory into `serving/champion/` and FastAPI loads it from disk.

Local training still uses MLflow (`mlflow.db`, `mlartifacts/`, Model Registry alias `champion`). Serving does not.

---

## Tech Stack

| Area | Technologies in this repository |
| --- | --- |
| Language | Python 3.12 |
| Modeling | scikit-learn 1.6.1 (`RandomForestRegressor` pipeline), pandas, numpy, joblib, skops |
| Experiment tracking | MLflow 3.15.1 (SQLite backend locally, registered model `MentalHealthScoreModel`) |
| API | FastAPI, Pydantic, Uvicorn |
| Data | DVC pointer for the raw CSV (`data/raw/*.dvc`) |
| Packaging | Docker (`python:3.12-slim`) |
| CI | GitHub Actions (`pytest` on push/PR; image publish to GHCR after CI on `master`) |
| Deployment | Render Web Service (Docker) |
| Tests | pytest, httpx / FastAPI `TestClient` |

---

## Repository Structure

```text
mental-health-mlops/
├── app/
│   └── main.py                 # FastAPI app: GET / and POST /predict
├── src/
│   ├── train.py                # Train, log to MLflow, register champion
│   └── predict.py              # Feature prep used by the API
├── serving/
│   └── champion/               # Bundled champion MLflow artifact
│       ├── MLmodel
│       ├── model.skops
│       ├── conda.yaml
│       ├── python_env.yaml
│       ├── requirements.txt
│       └── extra_files/
│           └── top_countries.pkl
├── tests/
│   ├── conftest.py
│   ├── fakes.py
│   ├── test_api.py
│   └── test_predict.py
├── .github/workflows/
│   ├── ci.yml                  # Install deps, run pytest
│   └── docker.yml              # Build/push ghcr.io/kabir993/mental-health-mlops
├── data/raw/
│   └── Student Social Media And Mental Health Impact.csv.dvc
├── Dockerfile
├── requirements.txt
├── start_mlflow_server.ps1     # Local MLflow tracking server (training only)
├── .dockerignore
├── .dvcignore
└── README.md
```

Gitignored local artifacts (not required to run the deployed API): `mlflow.db`, `mlartifacts/`, `mlruns/`, `models/`, notebooks, and the raw CSV (only the DVC pointer is committed).

---

## MLflow Model Management

Training (`src/train.py`) logs a sklearn pipeline to MLflow experiment `mental-health-prediction`, registers it as **`MentalHealthScoreModel`**, and sets the **`champion`** alias on that version.

The fitted object is a preprocessing + `RandomForestRegressor` pipeline. Country grouping uses the top 10 countries from **training data only**; other countries become `"Other"`. That list is stored next to the model as `extra_files/top_countries.pkl`.

The live API does **not** call the Model Registry or a tracking URI. It loads the packaged snapshot:

```text
serving/champion/
```

That directory is a copy of the already-trained champion MLflow artifact (`MLmodel`, `model.skops`, env files, `top_countries.pkl`). The model was **not retrained** for deployment.

Local MLflow (SQLite + `mlartifacts/`) remains the training/registry store on a developer machine. It is not part of the Render runtime.

---

## API Endpoints

### `GET /`

Health check used by Render.

**Response**

```json
{"message": "Mental Health Prediction API is running"}
```

### `POST /predict`

Predict `Mental_Health_Score` for one student record.

**Request body (`StudentInput`)**

| Field | Type | Constraints |
| --- | --- | --- |
| `Age` | integer | Must be a positive integer (`gt=0`) |
| `Gender` | string | Required |
| `Country` | string | Required |
| `Academic_Level` | string | Required |
| `Most_Used_Platform` | string | Required |
| `Purpose_Of_Use` | string | Required |
| `Avg_Daily_Usage_Hours` | number | Hours per day; cannot be negative |
| `Daily_Unlocks` | integer | Cannot be negative |
| `Study_Hours` | number | Cannot be negative |
| `Physical_Activity_Hours` | number | Cannot be negative |
| `Sleep_Hours_Per_Night` | number | Cannot be negative |
| `Stress_Level` | string | One of `Low`, `Medium`, `High`, `Very High` |

Invalid payloads return HTTP **422**.

**Example request**

```json
{
  "Age": 22,
  "Gender": "Female",
  "Country": "India",
  "Academic_Level": "Undergraduate",
  "Most_Used_Platform": "Instagram",
  "Purpose_Of_Use": "Entertainment",
  "Avg_Daily_Usage_Hours": 8.0,
  "Daily_Unlocks": 150,
  "Study_Hours": 2.0,
  "Physical_Activity_Hours": 0.5,
  "Sleep_Hours_Per_Night": 5.0,
  "Stress_Level": "Very High"
}
```

**Example response** (illustrative; the numeric score depends on the input)

```json
{
  "Mental_Health_Score": 4.886
}
```

**curl**

```bash
curl https://mental-health-mlops-api.onrender.com/

curl -X POST https://mental-health-mlops-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d "{\"Age\":22,\"Gender\":\"Female\",\"Country\":\"India\",\"Academic_Level\":\"Undergraduate\",\"Most_Used_Platform\":\"Instagram\",\"Purpose_Of_Use\":\"Entertainment\",\"Avg_Daily_Usage_Hours\":8.0,\"Daily_Unlocks\":150,\"Study_Hours\":2.0,\"Physical_Activity_Hours\":0.5,\"Sleep_Hours_Per_Night\":5.0,\"Stress_Level\":\"Very High\"}"
```

---

## Local Development

The API loads `serving/champion/` from disk. You do **not** need a local MLflow server to run or test the service.

```bash
git clone https://github.com/kabir993/mental-health-mlops.git
cd mental-health-mlops

python -m venv .venv
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Linux / macOS**

```bash
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open the [local API](http://127.0.0.1:8000) and [local Swagger docs](http://127.0.0.1:8000/docs).

Optional override (defaults to `serving/champion`):

```text
MODEL_DIR=/path/to/mlflow/model/dir
```

### Training only (optional)

Retraining is not required to serve the API. If you run `src/train.py` locally:

1. Place the raw CSV at `data/raw/Student Social Media And Mental Health Impact.csv`.
2. Start the tracking server with `start_mlflow_server.ps1` (listens on `http://127.0.0.1:5000`, SQLite `mlflow.db`, artifacts under `mlartifacts/`).
3. Run `python src/train.py`.

Do not point the production API at that server.

---

## Docker

The production image is defined in `Dockerfile`:

1. Base image `python:3.12-slim`
2. Install `requirements.txt`
3. Copy `app/`, `src/`, and `serving/`
4. Set `MODEL_DIR=/code/serving/champion`
5. Run as non-root user `appuser`
6. Health check: HTTP `GET /` (uses `$PORT`, default `8000`)
7. Start Uvicorn on `0.0.0.0:$PORT` (default `8000` if `PORT` is unset)

```bash
docker build -t mental-health-mlops .
docker run --rm -e PORT=8000 -p 8000:8000 mental-health-mlops
```

On push to `master`, after CI succeeds, GitHub Actions also builds and pushes:

`ghcr.io/kabir993/mental-health-mlops:latest`

---

## Deployment on Render

| Setting | Value used for this project |
| --- | --- |
| Service type | Web Service |
| Runtime | Docker |
| Source | [GitHub Repository](https://github.com/kabir993/mental-health-mlops) |
| Dockerfile | `./Dockerfile` |
| Health check path | `/` |
| Port | Render injects `PORT`; the container binds `0.0.0.0:$PORT` |
| Model | Bundled at `/code/serving/champion` |
| `MLFLOW_TRACKING_URI` | **Not set** — not required |

The live service is the [Live API](https://mental-health-mlops-api.onrender.com).

---

## Production Design Decision

**Why bundle the champion model?**

A Render container cannot use the developer’s local MLflow process (`host.docker.internal:5000` or `http://127.0.0.1:5000`). Depending on that path made the first cloud deploy fail with DNS / MLflow connection errors.

The image therefore includes the already-trained champion artifact and FastAPI calls `mlflow.pyfunc.load_model` on that local directory. This is a **deployment** choice. The trained weights and preprocessing were not changed for Render.

---

## Testing

Automated tests live under `tests/` and run in GitHub Actions (`python -m pytest tests -q`).

API tests (`tests/test_api.py`) cover:

- `GET /` returns HTTP 200
- `POST /predict` with a valid body returns HTTP 200 and `Mental_Health_Score`
- Invalid `Age`, negative sleep hours, invalid `Stress_Level`, and missing fields return HTTP 422

Preprocessing tests (`tests/test_predict.py`) cover feature column order, unknown-country grouping to `"Other"`, and clipping of negative physical-activity hours.

CI patches MLflow model loading so pytest does not need a tracking server.

**Manual checks**

- Health: `GET /` on the live URL or local Uvicorn
- Predict: `POST /predict` via curl or [Swagger / OpenAPI](https://mental-health-mlops-api.onrender.com/docs)

---

## Resume / Portfolio Highlights

- Trained a scikit-learn pipeline to predict student Mental Health Score and tracked runs in MLflow (experiment, metrics, registered model, `champion` alias).
- Served predictions through a FastAPI REST API with Pydantic validation.
- Packaged the already-trained champion MLflow artifact (`serving/champion/`) for self-contained inference.
- Containerized the API with Docker, including a non-root user and `PORT`-based bind address.
- Deployed the service to Render with health checks on `GET /`.
- Added pytest coverage for health, prediction, and input validation, run on GitHub Actions.
- Published the Docker image to GitHub Container Registry after successful CI on `master`.

---

## Future Improvements

Not implemented in this repository today:

- Online monitoring of latency, errors, and prediction drift
- Automated champion-challenger validation before promoting a new registry alias
- A hosted MLflow Model Registry (instead of a local SQLite store for training)
- Request authentication and rate limiting on the public API
