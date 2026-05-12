import os
import logging
import pandas as pd
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
print("Working directory:", os.getcwd())
print("Files here:", os.listdir("."))
# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ── CORS ───────────────────────────────────────────────────────────────────────
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*")
CORS(app, origins=ALLOWED_ORIGINS)

# ── Model paths ────────────────────────────────────────────────────────────────
MODEL_PATHS = {
    "logistic":      os.getenv("MODEL_LOGISTIC",  "logistic_regression_model.pkl"),
    "decision_tree": os.getenv("MODEL_TREE",       "decision_tree_model.pkl"),
    "random_forest": os.getenv("MODEL_RF",         "random_forest_model.pkl"),
    "svm":           os.getenv("MODEL_SVM",        "svm_model.pkl"),
    "knn":           os.getenv("MODEL_KNN",        "knn_model.pkl"),
    "naive_bayes":   os.getenv("MODEL_NB",         "naive_bayes_model.pkl"),
    "xgboost":       os.getenv("MODEL_XGB",        "XGBoost.pkl"),  # ✅ ضيفي دي
}

# ── Raw fields from the form (13 fields — same as heart.csv) ──────────────────
REQUIRED_FIELDS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

# ── Load models ────────────────────────────────────────────────────────────────
models = {}
for name, path in MODEL_PATHS.items():
    try:
        models[name] = joblib.load(path)
        logger.info(f"✅ Loaded: {name} ({path})")
    except FileNotFoundError:
        logger.error(f"❌ File not found: {path} → '{name}' unavailable.")
    except Exception as e:
        logger.error(f"❌ Failed to load '{name}': {e}")

if not models:
    logger.critical("No models loaded. /predict will return 503.")


def build_feature_row(data: dict) -> pd.DataFrame:
    raw = {f: float(data[f]) for f in REQUIRED_FIELDS}
    return pd.DataFrame([raw])


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not models:
        return jsonify({"error": "No models loaded on the server. Check your .pkl files."}), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    # Validate all required fields exist
    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    # Select model
    model_name = data.get("model_name", "random_forest")
    model = models.get(model_name)
    if model is None:
        return jsonify({
            "error": f"Model '{model_name}' not found.",
            "available_models": list(models.keys())
        }), 400

    # Build the correctly-encoded feature row
    try:
        final_features = build_feature_row(data)
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input value: {e}"}), 400

    # Predict
    try:
        prediction = model.predict(final_features)
        predicted_class = int(prediction[0])

        probabilities = {}
        if hasattr(model, "predict_proba"):
            prob_matrix = model.predict_proba(final_features)[0]
            probabilities = {
                "negative": round(float(prob_matrix[0]) * 100, 2),
                "positive":  round(float(prob_matrix[1]) * 100, 2),
            }
        else:
            probabilities = {"note": f"'{model_name}' does not support probability estimates."}

        return jsonify({
            "model_used":    model_name,
            "prediction":    predicted_class,
            "result_text":   "Positive (Heart Disease Detected)" if predicted_class == 1 else "Negative (Normal)",
            "probabilities": probabilities,
        })

    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, port=5000)