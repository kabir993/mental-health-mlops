"""FastAPI app for student Mental Health Score predictions."""

import os
import sys
from pathlib import Path
from typing import Literal

import joblib
import mlflow
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Allow `from src.predict import ...` when running: uvicorn app.main:app
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import TOP_COUNTRIES_PATH, preprocess_input

# Clients talk to the host MLflow server (SQLite stays on the host).
# Docker overrides this with http://host.docker.internal:5000.
_DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", _DEFAULT_TRACKING_URI))

# Serve the model behind the "champion" alias, not a hard-coded version number.
# Changing the alias later (for example, point champion at Version 2) updates what
# the API serves without changing this FastAPI code.
MODEL_URI = "models:/MentalHealthScoreModel@champion"
ml_model = mlflow.pyfunc.load_model(MODEL_URI)


def _load_top_countries():
    """Load country grouping bundled with champion; fall back to local pkl."""
    try:
        model_dir = Path(mlflow.artifacts.download_artifacts(MODEL_URI))
        bundled = model_dir / "extra_files" / "top_countries.pkl"
        if bundled.is_file():
            return joblib.load(bundled)
    except Exception:
        pass
    return joblib.load(TOP_COUNTRIES_PATH)


# Country grouping lives outside the sklearn pipeline, same as src/predict.py.
top_countries = _load_top_countries()

app = FastAPI(
    title="Mental Health Prediction API",
    description="API for predicting student mental health score",
    version="1.0.0",
)


class StudentInput(BaseModel):
    Age: int = Field(gt=0, description="Must be a positive integer")
    Gender: str
    Country: str
    Academic_Level: str
    Most_Used_Platform: str
    Purpose_Of_Use: str
    Avg_Daily_Usage_Hours: float = Field(ge=0, description="Hours per day; cannot be negative")
    Daily_Unlocks: int = Field(ge=0, description="Cannot be negative")
    Study_Hours: float = Field(ge=0, description="Cannot be negative")
    Physical_Activity_Hours: float = Field(ge=0, description="Cannot be negative")
    Sleep_Hours_Per_Night: float = Field(ge=0, description="Cannot be negative")
    Stress_Level: Literal["Low", "Medium", "High", "Very High"]


@app.get("/")
def health_check():
    return {"message": "Mental Health Prediction API is running"}


@app.post("/predict")
def predict_score(student: StudentInput):
    features = preprocess_input(student.model_dump(), top_countries)
    prediction = ml_model.predict(features)
    score = float(prediction[0])
    return {"Mental_Health_Score": score}
