"""
app.py
Module 4 & 5: Prediction Module + Web Interface
Flask application for disease outbreak prediction (web form + REST API).

Run:   python app.py
Env:   FLASK_HOST (default 127.0.0.1), FLASK_PORT (default 5000),
       FLASK_DEBUG (default 0)
"""

import json
import logging
import math
import os

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from scipy.sparse import csr_matrix, hstack
from tensorflow.keras.models import load_model

from utils import FEATURE_RANGES, MODEL_DIR, NUMERIC_COLS, clean_text

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("outbreak-app")

REQUIRED_FILES = [
    "neural_network_model.h5", "random_forest_model.pkl", "decision_tree_model.pkl",
    "scaler.pkl", "tfidf_vectorizer.pkl", "label_encoder.pkl",
]
missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(MODEL_DIR, f))]
if missing:
    raise SystemExit(
        f"Missing model files in ./models: {missing}\n"
        "Run: python scraper.py && python preprocess.py && python train_models.py"
    )

log.info("Loading models...")
nn_model = load_model(os.path.join(MODEL_DIR, "neural_network_model.h5"), compile=False)
rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest_model.pkl"))
dt_model = joblib.load(os.path.join(MODEL_DIR, "decision_tree_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
log.info("Models loaded successfully.")

try:
    with open(os.path.join(MODEL_DIR, "metrics.json")) as fh:
        METRICS = json.load(fh)
except (OSError, ValueError):
    METRICS = {}

MODEL_LABELS = {"nn": "Neural Network", "rf": "Random Forest", "dt": "Decision Tree"}
NUMERIC_DEFAULTS = {"temperature": 25.0, "humidity": 60.0, "rainfall": 50.0, "wind_speed": 10.0}
FORM_DEFAULTS = {"news_text": "", "temperature": 28, "humidity": 70,
                 "rainfall": 120, "wind_speed": 12, "model": "nn"}
MAX_TEXT_LEN = 2000

app = Flask(__name__)


def model_options():
    """Dropdown entries with real test accuracy from metrics.json."""
    options = []
    for value, label in MODEL_LABELS.items():
        acc = METRICS.get(label, {}).get("accuracy")
        options.append({
            "value": value,
            "label": label,
            "accuracy": round(acc * 100, 1) if acc is not None else None,
            "best": METRICS.get("best_model") == label,
        })
    return options


def parse_inputs(data):
    """Validate user input; raises ValueError with a friendly message."""
    news_text = str(data.get("news_text") or "").strip()[:MAX_TEXT_LEN]

    values = {}
    for key in NUMERIC_COLS:
        raw = data.get(key, NUMERIC_DEFAULTS[key])
        if raw is None or raw == "":
            raw = NUMERIC_DEFAULTS[key]
        name = key.replace("_", " ").title()
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number.")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        low, high = FEATURE_RANGES[key]
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}.")
        values[key] = value

    model_choice = str(data.get("model", "nn")).lower()
    if model_choice not in MODEL_LABELS:
        raise ValueError("Unknown model. Use one of: nn, rf, dt.")
    return news_text, values, model_choice


def predict_disease(news_text, values, model_choice="nn"):
    """Return predicted disease, confidence and the top-3 probabilities."""
    tfidf = vectorizer.transform([clean_text(news_text)])
    numeric = np.array([[values[c] for c in NUMERIC_COLS]])
    numeric_sparse = csr_matrix(scaler.transform(numeric))
    X = hstack([tfidf, numeric_sparse]).tocsr()

    if model_choice == "nn":
        probs = nn_model.predict(X.toarray(), verbose=0)[0]
    elif model_choice == "rf":
        probs = rf_model.predict_proba(X)[0]
    else:
        probs = dt_model.predict_proba(X)[0]

    idx = int(np.argmax(probs))
    top3_idx = np.argsort(probs)[-3:][::-1]
    return {
        "disease": str(label_encoder.inverse_transform([idx])[0]),
        "confidence": round(float(probs[idx]) * 100, 2),
        "top3": [{"disease": str(label_encoder.inverse_transform([int(i)])[0]),
                  "probability": round(float(probs[i]) * 100, 2)} for i in top3_idx],
        "model_used": model_choice.upper(),
        "used_news_text": bool(news_text),
    }


def run_prediction(data):
    news_text, values, model_choice = parse_inputs(data)
    return predict_disease(news_text, values, model_choice)


def json_prediction():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Request body must be a JSON object."}), 400
    try:
        return jsonify({"success": True, "result": run_prediction(data)})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        log.exception("Prediction failed")
        return jsonify({"success": False, "error": "Internal server error."}), 500


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", form=FORM_DEFAULTS, model_options=model_options())


@app.route("/predict", methods=["POST"])
def predict():
    if request.is_json:
        return json_prediction()

    data = request.form.to_dict()
    form = {**FORM_DEFAULTS, **data}  # keep what the user typed
    result = error = None
    try:
        result = run_prediction(data)
    except ValueError as exc:
        error = str(exc)
    except Exception:
        log.exception("Prediction failed")
        error = "Something went wrong while predicting. Please try again."
    status = 200 if error is None else 400
    return render_template("index.html", form=form, result=result, error=error,
                           model_options=model_options()), status


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """REST API: POST JSON {news_text, temperature, humidity, rainfall, wind_speed, model}."""
    return json_prediction()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    log.info("Starting Flask server on http://%s:%s", host, port)
    app.run(debug=debug, host=host, port=port)