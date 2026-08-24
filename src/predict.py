"""Load the saved production model and predict one student's Mental_Health_Score."""

from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "Mental_Health_Model.pkl"
TOP_COUNTRIES_PATH = PROJECT_ROOT / "models" / "top_countries.pkl"

# Must match the column order used when the pipeline was trained in src/train.py.
SKEWED_COLS = ["Study_Hours"]
OTHER_NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
ORDINAL_COLS = ["Stress_Level"]
NOMINAL_COLS = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Grouped_country",
]
FEATURE_COLS = SKEWED_COLS + OTHER_NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS


def load_model(model_path=MODEL_PATH, top_countries_path=TOP_COUNTRIES_PATH):
    """Load the fitted sklearn pipeline and the train-only top-country list."""
    model = joblib.load(model_path)
    top_countries = joblib.load(top_countries_path)
    return model, top_countries


def preprocess_input(raw_input, top_countries):
    """Apply the preprocessing that lives outside the saved sklearn pipeline."""
    df = pd.DataFrame([raw_input])

    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)
    df["Grouped_country"] = df["Country"].apply(
        lambda country: country if country in top_countries else "Other"
    )

    return df[FEATURE_COLS]


def predict(raw_input, model=None, top_countries=None):
    """Return the predicted Mental_Health_Score for one raw student record."""
    if model is None or top_countries is None:
        model, top_countries = load_model()

    features = preprocess_input(raw_input, top_countries)
    prediction = model.predict(features)
    return float(prediction[0])


if __name__ == "__main__":
    example_student = {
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

    score = predict(example_student)
    print(f"Predicted Mental_Health_Score: {score:.2f}")
