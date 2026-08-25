"""Deterministic stand-ins used by CI-safe tests."""

import numpy as np

FAKE_SCORE = 6.12
FAKE_TOP_COUNTRIES = [
    "India",
    "USA",
    "Canada",
    "UK",
    "Australia",
    "Germany",
    "France",
    "Mexico",
    "Turkey",
    "Brazil",
]


class FakeChampionModel:
    """Deterministic stand-in for the MLflow champion pyfunc model."""

    def predict(self, features):
        return np.full(len(features), FAKE_SCORE, dtype=float)
