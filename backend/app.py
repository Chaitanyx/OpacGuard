import os
import sys
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import shap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_data import columns as RAW_COLUMNS
from model_artifact import find_pipeline_steps, get_column_transformer, load_model_artifact

app = Flask(__name__)
# Allow requests from React dev server
CORS(app, resources={r"/*": {"origins": "http://localhost:3000"}})

CANONICAL_FEATURES = [column for column in RAW_COLUMNS if column != "Credit_risk"]
LEGACY_REQUIRED_FEATURES = [
    "Status", "Duration", "CreditHistory", "Purpose", "CreditAmount",
    "Savings", "Employment", "InstallmentRate", "PersonalStatusSex",
    "OtherDebtors", "ResidenceDuration", "Property", "Age",
    "OtherInstallmentPlans", "Housing", "ExistingCredits",
    "Job", "LiableDependents", "Telephone", "ForeignWorker"
]
LEGACY_TO_CANONICAL = {
    "Status": "Status_of_existing_checking_account",
    "Duration": "Duration_in_month",
    "CreditHistory": "Credit_history",
    "Purpose": "Purpose",
    "CreditAmount": "Credit_amount",
    "Savings": "Savings_account/bonds",
    "Employment": "Present_employment_since",
    "InstallmentRate": "Installment_rate_in_percentage_of_disposable_income",
    "PersonalStatusSex": "Personal_status_and_sex",
    "OtherDebtors": "Other_debtors/guarantors",
    "ResidenceDuration": "Present_residence_since",
    "Property": "Property",
    "Age": "Age_in_years",
    "OtherInstallmentPlans": "Other_installment_plans",
    "Housing": "Housing",
    "ExistingCredits": "Number_of_existing_credits_at_this_bank",
    "Job": "Job",
    "LiableDependents": "Number_of_people_being_liable_to_provide_maintenance_for",
    "Telephone": "Telephone",
    "ForeignWorker": "Foreign_worker",
}
NUMERIC_FIELDS = {
    "Duration_in_month",
    "Credit_amount",
    "Installment_rate_in_percentage_of_disposable_income",
    "Present_residence_since",
    "Age_in_years",
    "Number_of_existing_credits_at_this_bank",
    "Number_of_people_being_liable_to_provide_maintenance_for",
}

MODEL_PATH = None
MODEL_LOAD_ERROR = None

try:
    model, MODEL_PATH = load_model_artifact()
except Exception as exc:
    model = None
    MODEL_LOAD_ERROR = str(exc)


def require_model():
    if model is None:
        raise RuntimeError(MODEL_LOAD_ERROR or "Model pipeline is unavailable.")
    return model


def _coerce_numeric(field_name, value):
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field '{field_name}' must be numeric.") from exc


def parse_decision_threshold(data):
    if not isinstance(data, dict):
        return 0.5

    raw_threshold = data.get("decision_threshold", 0.5)
    try:
        threshold = float(raw_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Field 'decision_threshold' must be numeric.") from exc

    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("Field 'decision_threshold' must be between 0.0 and 1.0.")

    return threshold


def probability_to_credit_score(prob_bad):
    # Map bad-credit probability to a score-like range (300-850).
    # Higher risk -> lower score.
    score = int(round(850 - (550 * prob_bad)))
    return max(300, min(850, score))


def credit_score_band(score):
    if score >= 740:
        return "Excellent"
    if score >= 670:
        return "Good"
    if score >= 580:
        return "Fair"
    return "Poor"


def normalize_request_payload(data):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")

    if all(feature in data for feature in CANONICAL_FEATURES):
        normalized = {feature: data[feature] for feature in CANONICAL_FEATURES}
    else:
        missing = [feature for feature in LEGACY_REQUIRED_FEATURES if feature not in data]
        if missing:
            raise ValueError(f"Missing fields: {missing}")
        normalized = {
            LEGACY_TO_CANONICAL[legacy_name]: data[legacy_name]
            for legacy_name in LEGACY_REQUIRED_FEATURES
        }

    for field_name in NUMERIC_FIELDS:
        normalized[field_name] = _coerce_numeric(field_name, normalized[field_name])

    return normalized


def get_feature_name_mapping(preprocessor):
    mapping = {}
    column_transformer = get_column_transformer(preprocessor)
    transformers = getattr(column_transformer, "transformers_", getattr(column_transformer, "transformers", []))

    cat_columns = []
    num_columns = []
    for name, _transformer, columns in transformers:
        if name == "cat":
            cat_columns = list(columns)
        elif name == "num":
            num_columns = list(columns)

    categorical_transformer = getattr(column_transformer, "named_transformers_", {}).get("cat")
    onehot = categorical_transformer
    if hasattr(categorical_transformer, "named_steps"):
        onehot = categorical_transformer.named_steps.get("onehot", categorical_transformer)

    categories = getattr(onehot, "categories_", [])
    for column_name, values in zip(cat_columns, categories):
        for value in values:
            transformed_name = f"cat__{column_name}_{value}"
            mapping[transformed_name] = f"{column_name} = {value}"
            mapping[f"preprocessor__{transformed_name}"] = f"{column_name} = {value}"

    for column_name in num_columns:
        transformed_name = f"num__{column_name}"
        mapping[transformed_name] = column_name
        mapping[f"preprocessor__{transformed_name}"] = column_name

    return mapping

@app.route("/", methods=["GET"])
def home():
    if model is None:
        return jsonify({"message": "Credit Risk API is running without a loaded model", "details": MODEL_LOAD_ERROR}), 503
    return jsonify({"message": "✅ Credit Risk API is running", "model_path": MODEL_PATH})

@app.route("/health", methods=["GET"])
def health():
    if model is None:
        return jsonify({"status": "error", "model_loaded": False, "details": MODEL_LOAD_ERROR}), 503
    return jsonify({"status": "ok", "model_loaded": True, "model_path": MODEL_PATH})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        active_model = require_model()
        payload = request.get_json()
        normalized_data = normalize_request_payload(payload)
        decision_threshold = parse_decision_threshold(payload)

        df = pd.DataFrame([normalized_data], columns=CANONICAL_FEATURES)
        model_prediction = int(active_model.predict(df)[0])
        proba = float(active_model.predict_proba(df)[0][1])
        adjusted_prediction = int(proba >= decision_threshold)
        credit_score = probability_to_credit_score(proba)

        return jsonify({
            "prediction": adjusted_prediction,
            "label": "Bad Credit" if adjusted_prediction == 1 else "Good Credit",
            "model_prediction": model_prediction,
            "model_label": "Bad Credit" if model_prediction == 1 else "Good Credit",
            "decision_threshold": round(decision_threshold, 2),
            "risk_probability": round(proba, 2),
            "credit_score": credit_score,
            "credit_score_band": credit_score_band(credit_score),
        })

    except Exception as e:
        return jsonify({
            "error": "Prediction failed",
            "details": str(e),
            "trace": traceback.format_exc()
        }), 500

@app.route("/explain", methods=["POST"])
def explain():
    try:
        active_model = require_model()
        payload = request.get_json()
        normalized_data = normalize_request_payload(payload)
        decision_threshold = parse_decision_threshold(payload)
        preprocessor, classifier, _ = find_pipeline_steps(active_model)
        if preprocessor is None or classifier is None:
            raise RuntimeError("Loaded model pipeline is missing expected preprocessing or classifier steps.")

        df = pd.DataFrame([normalized_data], columns=CANONICAL_FEATURES)

        column_transformer = get_column_transformer(preprocessor)
        preprocessed = preprocessor.transform(df)
        feature_names = list(column_transformer.get_feature_names_out())
        mapping = get_feature_name_mapping(preprocessor)

        explainer = shap.Explainer(classifier)
        shap_values = explainer(preprocessed)

        raw_contributions = dict(
            sorted(
                zip(feature_names, shap_values.values[0]),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:5]
        )

        contributions = {mapping.get(k, k): float(v) for k, v in raw_contributions.items()}

        model_prediction = int(active_model.predict(df)[0])
        proba = float(active_model.predict_proba(df)[0][1])
        adjusted_prediction = int(proba >= decision_threshold)
        credit_score = probability_to_credit_score(proba)

        return jsonify({
            "prediction": adjusted_prediction,
            "label": "Bad Credit" if adjusted_prediction == 1 else "Good Credit",
            "model_prediction": model_prediction,
            "model_label": "Bad Credit" if model_prediction == 1 else "Good Credit",
            "decision_threshold": round(decision_threshold, 2),
            "risk_probability": round(proba, 2),
            "credit_score": credit_score,
            "credit_score_band": credit_score_band(credit_score),
            "top_features": contributions
        })

    except Exception as e:
        return jsonify({
            "error": "Explainability failed",
            "details": str(e),
            "trace": traceback.format_exc()
        }), 500
if __name__ == "__main__":
    app.run(debug=True)