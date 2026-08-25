"""Tests for the prediction layer using in-test model fixtures."""

import joblib
import numpy as np

from src.predict import FEATURE_COLS, load_model, predict, preprocess_input
from tests.fakes import FAKE_SCORE, FAKE_TOP_COUNTRIES, FakeChampionModel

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


def test_saved_model_loads_successfully(tmp_path):
    model_path = tmp_path / "model.pkl"
    countries_path = tmp_path / "top_countries.pkl"
    joblib.dump(FakeChampionModel(), model_path)
    joblib.dump(FAKE_TOP_COUNTRIES, countries_path)

    model, top_countries = load_model(model_path, countries_path)

    assert model is not None
    assert top_countries is not None
    assert hasattr(model, "predict")
    assert len(top_countries) > 0


def test_valid_input_returns_numeric_score():
    features = preprocess_input(VALID_STUDENT, FAKE_TOP_COUNTRIES)
    unknown_country = preprocess_input(
        {**VALID_STUDENT, "Country": "Narnia"},
        FAKE_TOP_COUNTRIES,
    )
    clipped = preprocess_input(
        {**VALID_STUDENT, "Physical_Activity_Hours": -2.0},
        FAKE_TOP_COUNTRIES,
    )

    assert list(features.columns) == FEATURE_COLS
    assert features["Grouped_country"].iloc[0] == "India"
    assert unknown_country["Grouped_country"].iloc[0] == "Other"
    assert clipped["Physical_Activity_Hours"].iloc[0] == 0.0

    score = predict(
        VALID_STUDENT,
        model=FakeChampionModel(),
        top_countries=FAKE_TOP_COUNTRIES,
    )

    assert isinstance(score, (int, float))
    assert not isinstance(score, bool)
    assert score == FAKE_SCORE
    assert isinstance(features.to_numpy(), np.ndarray)


def test_prediction_is_not_none():
    score = predict(
        VALID_STUDENT,
        model=FakeChampionModel(),
        top_countries=FAKE_TOP_COUNTRIES,
    )

    assert score is not None
