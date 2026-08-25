"""Train the Student Mental Health Score model and save it for later inference."""

import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)


# Paths are relative to the project root so the script works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Student Social Media And Mental Health Impact.csv"
)

MODEL_PATH = PROJECT_ROOT / "models" / "Mental_Health_Model.pkl"

TOP_COUNTRIES_PATH = PROJECT_ROOT / "models" / "top_countries.pkl"


# Log through the host MLflow tracking server so artifacts are stored as
# mlflow-artifacts:/ URIs and can be downloaded from Docker over HTTP.
# The server itself still uses the project-root sqlite backend (mlflow.db).
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

TARGET_COL = "Mental_Health_Score"

N_TOP_COUNTRIES = 10
TEST_SIZE = 0.30
RANDOM_STATE = 42

MODEL_NAME = "RandomForestRegressor"
REGISTERED_MODEL_NAME = "MentalHealthScoreModel"

STRESS_ORDER = ["Low", "Medium", "High", "Very High"]


# Same feature groups as the notebook.
SKEWED_COLS = [
    "Study_Hours",
]

OTHER_NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]

ORDINAL_COLS = [
    "Stress_Level",
]

NOMINAL_COLS = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Grouped_country",
]

FEATURE_COLS = (
    SKEWED_COLS
    + OTHER_NUMERIC_COLS
    + ORDINAL_COLS
    + NOMINAL_COLS
)


def load_data(csv_path):
    """Load the raw student mental health CSV."""
    return pd.read_csv(csv_path)


def clean_data(df):
    """Apply the notebook's data-cleaning steps."""
    df = df.drop_duplicates()
    df = df.copy()

    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)

    return df


def get_top_countries(train_df, n_top=N_TOP_COUNTRIES):
    """Fit country grouping using TRAINING data only."""
    return (
        train_df["Country"]
        .value_counts()
        .head(n_top)
        .index
        .tolist()
    )


def add_grouped_country(df, top_countries):
    """Map Country to Grouped_country using a fitted top-country list."""
    df = df.copy()

    df["Grouped_country"] = df["Country"].apply(
        lambda country: (
            country if country in top_countries else "Other"
        )
    )

    return df


def build_preprocessor():
    """Build the same ColumnTransformer used in the notebook."""

    skew_pipeline = Pipeline(
        steps=[
            ("log_transform", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
        ]
    )

    plain_numeric_pipeline = Pipeline(
        steps=[
            ("scale", StandardScaler()),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            (
                "encode",
                OrdinalEncoder(
                    categories=[STRESS_ORDER]
                ),
            ),
        ]
    )

    nominal_pipeline = Pipeline(
        steps=[
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "Skewed_Pipeline",
                skew_pipeline,
                SKEWED_COLS,
            ),
            (
                "Plain_Numeric",
                plain_numeric_pipeline,
                OTHER_NUMERIC_COLS,
            ),
            (
                "Ordinal",
                ordinal_pipeline,
                ORDINAL_COLS,
            ),
            (
                "Normal",
                nominal_pipeline,
                NOMINAL_COLS,
            ),
        ]
    )


def evaluate_model(model, X, y, split_name):
    """Compute R2, MAE, and RMSE for one data split."""

    preds = model.predict(X)

    metrics = {
        "r2": r2_score(y, preds),
        "mae": mean_absolute_error(y, preds),
        "rmse": np.sqrt(mean_squared_error(y, preds)),
    }

    print(f"{split_name} R2:   {metrics['r2']:.6f}")
    print(f"{split_name} MAE:  {metrics['mae']:.6f}")
    print(f"{split_name} RMSE: {metrics['rmse']:.6f}")

    return metrics


def main():

    print(f"Loading data from: {DATA_PATH}")

    df = load_data(DATA_PATH)

    print(f"Raw dataset shape: {df.shape}")

    df = clean_data(df)

    print(f"Cleaned dataset shape: {df.shape}")

    y = df[TARGET_COL]

    X = df.drop(columns=[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    print(
        f"Train shape: {X_train.shape} | "
        f"Test shape: {X_test.shape}"
    )

    # Point MLflow at the project-root SQLite database.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # An experiment is a named collection of related training runs.
    mlflow.set_experiment("mental-health-prediction")

    # A run is one training attempt.
    with mlflow.start_run():

        # Fit country grouping on train only.
        top_countries = get_top_countries(X_train)

        print(
            f"Top countries (from train only): "
            f"{top_countries}"
        )

        X_train = add_grouped_country(
            X_train,
            top_countries,
        )

        X_test = add_grouped_country(
            X_test,
            top_countries,
        )

        X_train = X_train[FEATURE_COLS]
        X_test = X_test[FEATURE_COLS]

        rf_pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(),
                ),
                (
                    "random forest",
                    RandomForestRegressor(
                        random_state=RANDOM_STATE
                    ),
                ),
            ]
        )

        # Train model.
        rf_pipeline.fit(
            X_train,
            y_train,
        )

        print("\n--- Evaluation ---")

        train_metrics = evaluate_model(
            rf_pipeline,
            X_train,
            y_train,
            "Train",
        )

        test_metrics = evaluate_model(
            rf_pipeline,
            X_test,
            y_test,
            "Test",
        )

        # Parameters.
        mlflow.log_param(
            "model_name",
            MODEL_NAME,
        )

        mlflow.log_param(
            "random_state",
            RANDOM_STATE,
        )

        mlflow.log_param(
            "test_size",
            TEST_SIZE,
        )

        mlflow.log_param(
            "n_top_countries",
            N_TOP_COUNTRIES,
        )

        # Metrics.
        mlflow.log_metric(
            "train_r2",
            train_metrics["r2"],
        )

        mlflow.log_metric(
            "train_mae",
            train_metrics["mae"],
        )

        mlflow.log_metric(
            "train_rmse",
            train_metrics["rmse"],
        )

        mlflow.log_metric(
            "test_r2",
            test_metrics["r2"],
        )

        mlflow.log_metric(
            "test_mae",
            test_metrics["mae"],
        )

        mlflow.log_metric(
            "test_rmse",
            test_metrics["rmse"],
        )

        # Local copies used by tests and as a Docker fallback.
        MODEL_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            rf_pipeline,
            MODEL_PATH,
        )

        joblib.dump(
            top_countries,
            TOP_COUNTRIES_PATH,
        )

        # Log fitted sklearn Pipeline to MLflow, with country grouping
        # stored next to the model so the champion alias stays in sync.
        model_info = mlflow.sklearn.log_model(
            rf_pipeline,
            name="model",
            extra_files=[str(TOP_COUNTRIES_PATH)],
            skops_trusted_types=[
                "sklearn.compose._column_transformer._RemainderColsList"
            ],
        )

        # Register the logged model.
        model_version = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=REGISTERED_MODEL_NAME,
        )

        print(
            f"Registered model: "
            f"{model_version.name}, "
            f"version: {model_version.version}"
        )

        # ---------------------------------------------------------
        # MODEL REGISTRY ALIAS
        # ---------------------------------------------------------
        # The latest trained version becomes "champion".
        client = mlflow.MlflowClient()

        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            "champion",
            model_version.version,
        )

        print(
            f"Champion alias -> "
            f"{REGISTERED_MODEL_NAME} "
            f"version {model_version.version}"
        )

        print(
            f"\nSaved model to: {MODEL_PATH}"
        )

        print(
            f"Saved top-country list to: "
            f"{TOP_COUNTRIES_PATH}"
        )


if __name__ == "__main__":
    main()