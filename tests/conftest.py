"""Shared test fixtures.

MLflow is patched here at import time so tests/test_api.py can import
app.main without contacting a tracking server or the Model Registry.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.fakes import FAKE_TOP_COUNTRIES, FakeChampionModel


def _champion_fixture_dir():
    root = Path(tempfile.mkdtemp(prefix="mh_ci_champion_"))
    extra = root / "extra_files"
    extra.mkdir()
    joblib.dump(FAKE_TOP_COUNTRIES, extra / "top_countries.pkl")
    return str(root)


# Must start before any test module imports app.main.
_mlflow_patches = (
    patch("mlflow.pyfunc.load_model", return_value=FakeChampionModel()),
    patch(
        "mlflow.artifacts.download_artifacts",
        return_value=_champion_fixture_dir(),
    ),
)
for _patch in _mlflow_patches:
    _patch.start()
