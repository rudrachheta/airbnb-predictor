"""
Flask web application for the Airbnb Price & High-Occupancy Predictor.
Serves the minimal SaaS web interface and performs real-time predictions
using the trained scikit-learn Random Forest Regressor and Classifier.
"""

import json
import math
import os
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PRICE_MODEL_PATH = os.path.join(MODELS_DIR, "price_model.joblib")
OCCUPANCY_MODEL_PATH = os.path.join(MODELS_DIR, "occupancy_model.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

# Input specification for the exact 8 notebook features
FEATURE_SPECS = [
    {
        "name": "accommodates",
        "label": "Guest Capacity",
        "help": "Maximum guests accommodated (1–16)",
        "type": "int",
        "min": 1,
        "max": 16,
        "step": 1,
        "default": 2,
    },
    {
        "name": "bedrooms",
        "label": "Bedrooms",
        "help": "Number of bedrooms (0 for studio)",
        "type": "int",
        "min": 0,
        "max": 33,
        "step": 1,
        "default": 1,
    },
    {
        "name": "bathrooms_num",
        "label": "Bathrooms",
        "help": "Number of bathrooms (e.g., 1, 1.5, 2)",
        "type": "float",
        "min": 0.0,
        "max": 19.0,
        "step": 0.5,
        "default": 1.0,
    },
    {
        "name": "amenities_count",
        "label": "Amenities Count",
        "help": "Total listing amenities (0–110)",
        "type": "int",
        "min": 0,
        "max": 110,
        "step": 1,
        "default": 28,
    },
    {
        "name": "cal_avg_min_nights",
        "label": "Average Minimum Nights",
        "help": "Minimum stay requirement in nights (1–700)",
        "type": "int",
        "min": 1,
        "max": 700,
        "step": 1,
        "default": 3,
    },
    {
        "name": "review_scores_rating",
        "label": "Review Score Rating",
        "help": "Overall guest rating out of 5.0 (1.0–5.0)",
        "type": "float",
        "min": 1.0,
        "max": 5.0,
        "step": 0.05,
        "default": 4.85,
    },
    {
        "name": "rev_total_count",
        "label": "Total Guest Reviews",
        "help": "Historical cumulative review count (0–1053)",
        "type": "int",
        "min": 0,
        "max": 1053,
        "step": 1,
        "default": 10,
    },
    {
        "name": "cal_occupancy_rate_pct",
        "label": "Expected Annual Occupancy (%)",
        "help": "Used by the price model only (0–100%)",
        "type": "float",
        "min": 0.0,
        "max": 100.0,
        "step": 1.0,
        "default": 75.0,
    },
]
SPEC_BY_NAME = {spec["name"]: spec for spec in FEATURE_SPECS}


def load_artifacts() -> Tuple[Any, Any, Dict[str, Any]]:
    """Load fitted Joblib models and genuine model metadata."""
    for path in (PRICE_MODEL_PATH, OCCUPANCY_MODEL_PATH, METADATA_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required model artifact missing: {path}. "
                "Run 'python train_and_save_models.py' first."
            )

    price_model = joblib.load(PRICE_MODEL_PATH)
    occupancy_model = joblib.load(OCCUPANCY_MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return price_model, occupancy_model, metadata


price_model, occupancy_model, model_metadata = load_artifacts()

app = Flask(__name__)


def validate_payload(payload: Any) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Validate and parse incoming JSON feature values."""
    if not isinstance(payload, dict):
        return {}, {"_form": "Request body must be a JSON object."}

    cleaned: Dict[str, float] = {}
    errors: Dict[str, str] = {}

    for spec in FEATURE_SPECS:
        name = spec["name"]
        raw = payload.get(name)
        if raw is None or str(raw).strip() == "":
            errors[name] = f"{spec['label']} is required."
            continue

        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors[name] = f"{spec['label']} must be a valid number."
            continue

        if not math.isfinite(val):
            errors[name] = f"{spec['label']} must be a finite number."
            continue

        if spec["type"] == "int" and not val.is_integer():
            errors[name] = f"{spec['label']} must be a whole number."
            continue

        if val < spec["min"] or val > spec["max"]:
            errors[name] = (
                f"{spec['label']} must be between {spec['min']} and {spec['max']}."
            )
            continue

        cleaned[name] = int(val) if spec["type"] == "int" else float(val)

    return cleaned, errors


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        feature_specs=FEATURE_SPECS,
        metadata=model_metadata,
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "price_model_loaded": price_model is not None,
            "occupancy_model_loaded": occupancy_model is not None,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    cleaned, errors = validate_payload(payload)
    if errors:
        return jsonify({"error": "Invalid input values.", "field_errors": errors}), 400

    try:
        reg_cols = model_metadata["regression_features"]
        clf_cols = model_metadata["classification_features"]

        reg_df = pd.DataFrame([[cleaned[c] for c in reg_cols]], columns=reg_cols)
        clf_df = pd.DataFrame([[cleaned[c] for c in clf_cols]], columns=clf_cols)

        # Predict log_price and reverse ln(Price + 1) -> Price in EUR
        log_price_pred = float(price_model.predict(reg_df)[0])
        predicted_price_eur = max(0.0, float(np.expm1(log_price_pred)))

        # Predict High Occupancy (>= 70%) and probability
        high_occ_class = int(occupancy_model.predict(clf_df)[0])
        high_occ_proba = float(occupancy_model.predict_proba(clf_df)[0][1])

        return jsonify(
            {
                "predicted_price_eur": round(predicted_price_eur, 2),
                "predicted_log_price": round(log_price_pred, 4),
                "high_occupancy": bool(high_occ_class == 1),
                "high_occupancy_label": (
                    "High Occupancy (≥ 70%)"
                    if high_occ_class == 1
                    else "Standard Occupancy (< 70%)"
                ),
                "high_occupancy_probability_pct": round(high_occ_proba * 100.0, 1),
                "inputs_used": cleaned,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5000))
    app.run(host=host, port=port, debug=False)
