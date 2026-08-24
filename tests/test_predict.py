"""Tests for the prediction layer using the saved production model."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_model, predict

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


def test_saved_model_loads_successfully():
    model, top_countries = load_model()

    assert model is not None
    assert top_countries is not None
    assert hasattr(model, "predict")
    assert len(top_countries) > 0


def test_valid_input_returns_numeric_score():
    score = predict(VALID_STUDENT)

    assert isinstance(score, (int, float))
    assert not isinstance(score, bool)


def test_prediction_is_not_none():
    score = predict(VALID_STUDENT)

    assert score is not None
