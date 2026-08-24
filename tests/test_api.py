"""Tests for the FastAPI Mental Health Prediction API."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app

client = TestClient(app)

VALID_STUDENT = {
    "Age": 21,
    "Gender": "Male",
    "Country": "India",
    "Academic_Level": "Undergraduate",
    "Most_Used_Platform": "Instagram",
    "Purpose_Of_Use": "Entertainment",
    "Avg_Daily_Usage_Hours": 5.0,
    "Daily_Unlocks": 170,
    "Study_Hours": 3.0,
    "Physical_Activity_Hours": 1.5,
    "Sleep_Hours_Per_Night": 6.5,
    "Stress_Level": "Medium",
}


def test_root_returns_200():
    response = client.get("/")

    assert response.status_code == 200


def test_valid_predict_returns_200():
    response = client.post("/predict", json=VALID_STUDENT)

    assert response.status_code == 200
    assert "Mental_Health_Score" in response.json()


def test_invalid_age_returns_422():
    payload = VALID_STUDENT.copy()
    payload["Age"] = 0

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_negative_sleep_hours_returns_422():
    payload = VALID_STUDENT.copy()
    payload["Sleep_Hours_Per_Night"] = -1

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_stress_level_returns_422():
    payload = VALID_STUDENT.copy()
    payload["Stress_Level"] = "Extreme"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_required_field_returns_422():
    payload = VALID_STUDENT.copy()
    del payload["Gender"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
