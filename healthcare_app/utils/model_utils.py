# utils/model_utils.py
"""
Model utilities for prediction.
Loads trained model artifacts if available; falls back to a rule-based
risk scorer derived from EDA findings so the predict page always works.
"""

import os
import json
import pickle
from functools import lru_cache
import numpy as np
from pathlib import Path


MODEL_DIR = Path(__file__).parent.parent / "models"
# Fall back to root models directory if not found inside healthcare_app
if not (MODEL_DIR / "lightgbm_model.pkl").exists():
    MODEL_DIR = Path(__file__).parent.parent.parent / "models"


@lru_cache(maxsize=16)
def _load_artifact(filename: str):
    """
    Load a pickle artifact and cache it in memory (Singleton pattern).
    Subsequent calls retrieve the in-memory object in microseconds without disk I/O.
    """
    path = MODEL_DIR / filename
    if path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


@lru_cache(maxsize=1)
def load_model_metadata() -> dict:
    """Load metadata.json if it exists (cached in memory)."""
    path = MODEL_DIR / "metadata.json"
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def clear_model_cache():
    """Clear in-memory cached artifacts and metadata."""
    _load_artifact.cache_clear()
    load_model_metadata.cache_clear()


def predict_readmission(form_data: dict) -> dict:
    """
    Returns a prediction dict:
      {
        'probability': float (0–1),
        'risk_band': str,
        'risk_label': str,
        'risk_color': str,
        'key_drivers': list[str],
        'model_used': str,
      }

    Tries to use the trained LightGBM pipeline first.
    Falls back to an evidence-based rule scorer when the model is absent.
    """
    lgbm = _load_artifact("lightgbm_model.pkl")
    preprocessor = _load_artifact("preprocessor.pkl")

    if lgbm is not None and preprocessor is not None:
        return _predict_with_model(lgbm, preprocessor, form_data, "LightGBM")

    # Fallback: EDA-derived risk score
    return _rule_based_score(form_data)


def _prepare_model_features(form_data: dict) -> dict:
    """
    Map the 15 UI form fields to the 46 features expected by the trained ML preprocessor,
    filling in missing features with reasonable clinical defaults.
    """
    # 1. Map UI field names (with underscores) to model column names
    key_mapping = {
        "time_in_hospital": "timeinhospital",
        "number_inpatient": "numberinpatient",
        "discharge_disposition": "dischargedisposition",
    }

    mapped_data = {}
    for form_key, val in form_data.items():
        model_key = key_mapping.get(form_key, form_key)
        mapped_data[model_key] = val

    # 2. Define the complete list of 46 features in their exact training order
    ordered_features = [
        'race', 'gender', 'timeinhospital', 'payer_code', 'medical_specialty', 
        'num_lab_procedures', 'num_procedures', 'num_medications', 'number_outpatient', 
        'number_emergency', 'numberinpatient', 'diag_1', 'diag_2', 'diag_3', 
        'number_diagnoses', 'max_glu_serum', 'A1Cresult', 'metformin', 'repaglinide', 
        'nateglinide', 'chlorpropamide', 'glimepiride', 'acetohexamide', 'glipizide', 
        'glyburide', 'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 
        'miglitol', 'troglitazone', 'tolazamide', 'examide', 'citoglipton', 'insulin', 
        'glyburide-metformin', 'glipizide-metformin', 'glimepiride-pioglitazone', 
        'metformin-rosiglitazone', 'metformin-pioglitazone', 'change', 'diabetesMed', 
        'age_numeric', 'admission_type', 'dischargedisposition', 'admission_source'
    ]

    # Numeric features set
    numeric_set = {
        "timeinhospital", "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "numberinpatient", "number_diagnoses",
        "age_numeric"
    }

    # Defaults for all 46 features
    defaults = {
        "race": "Unknown",
        "gender": "Female",
        "timeinhospital": 4,
        "payer_code": "Unknown",
        "medical_specialty": "Unknown",
        "num_lab_procedures": 43,
        "num_procedures": 1,
        "num_medications": 15,
        "number_outpatient": 0,
        "number_emergency": 0,
        "numberinpatient": 0,
        "diag_1": "Unknown",
        "diag_2": "Unknown",
        "diag_3": "Unknown",
        "number_diagnoses": 7,
        "max_glu_serum": "Unknown",
        "A1Cresult": "Unknown",
        "metformin": "No",
        "repaglinide": "No",
        "nateglinide": "No",
        "chlorpropamide": "No",
        "glimepiride": "No",
        "acetohexamide": "No",
        "glipizide": "No",
        "glyburide": "No",
        "tolbutamide": "No",
        "pioglitazone": "No",
        "rosiglitazone": "No",
        "acarbose": "No",
        "miglitol": "No",
        "troglitazone": "No",
        "tolazamide": "No",
        "examide": "No",
        "citoglipton": "No",
        "insulin": "No",
        "glyburide-metformin": "No",
        "glipizide-metformin": "No",
        "glimepiride-pioglitazone": "No",
        "metformin-rosiglitazone": "No",
        "metformin-pioglitazone": "No",
        "change": "No",
        "diabetesMed": "No",
        "age_numeric": 65,
        "admission_type": "Emergency",
        "dischargedisposition": "Discharged to home",
        "admission_source": "Unknown",
    }

    final_features = {}
    for col in ordered_features:
        default_val = defaults[col]
        val = mapped_data.get(col, default_val)
        if col in numeric_set:
            try:
                final_features[col] = float(val)
            except (ValueError, TypeError):
                final_features[col] = float(default_val)
        else:
            final_features[col] = str(val) if val is not None else default_val

    return final_features


def _predict_with_model(model, preprocessor, form_data, model_name):
    """Use fitted sklearn pipeline to predict."""
    import pandas as pd

    prepared_data = _prepare_model_features(form_data)
    row = pd.DataFrame([prepared_data])
    try:
        X = preprocessor.transform(row)
        prob = float(model.predict_proba(X)[0, 1])
    except Exception as e:
        print(f"ML Prediction failed: {e}. Falling back to rule-based score.")
        return _rule_based_score(form_data)

    band, label, color = _risk_band(prob)
    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 1),
        "risk_band": band,
        "risk_label": label,
        "risk_color": color,
        "key_drivers": _top_drivers(form_data),
        "model_used": model_name,
    }


def _rule_based_score(form_data: dict) -> dict:
    """
    Evidence-based risk score derived from EDA & hypothesis testing.
    Weights sourced from feature importance and readmission rate differentials.
    """
    score = 0.0

    # Prior utilisation - dominant signal
    inpatient = int(form_data.get("number_inpatient", 0))
    emergency = int(form_data.get("number_emergency", 0))
    score += min(inpatient, 5) * 0.07   # up to +0.35
    score += min(emergency, 5) * 0.04   # up to +0.20

    # Discharge disposition
    discharge = str(form_data.get("discharge_disposition", ""))
    high_risk_discharge = ["rehab", "inpatient", "short term", "snf", "icf"]
    if any(k in discharge.lower() for k in high_risk_discharge):
        score += 0.10
    elif "home health" in discharge.lower():
        score += 0.03

    # Insulin - proxy for disease severity
    insulin = str(form_data.get("insulin", "No"))
    if insulin in ("Steady", "Up", "Down"):
        score += 0.04
    if insulin == "Up":
        score += 0.02

    # Clinical complexity
    meds = int(form_data.get("num_medications", 15))
    diags = int(form_data.get("number_diagnoses", 7))
    los = int(form_data.get("time_in_hospital", 4))
    score += max(0, (meds - 15) / 100)
    score += max(0, (diags - 7) / 50)
    score += max(0, (los - 4) / 50)

    # Medication change
    if str(form_data.get("change", "No")) == "Ch":
        score += 0.02

    # Admission type
    if str(form_data.get("admission_type", "")) == "Emergency":
        score += 0.01

    # Baseline - overall positive class rate
    base = 0.112
    prob = min(base + score, 0.92)

    band, label, color = _risk_band(prob)
    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 1),
        "risk_band": band,
        "risk_label": label,
        "risk_color": color,
        "key_drivers": _top_drivers(form_data),
        "model_used": "Evidence-Based Risk Score (LightGBM artifact not found)",
    }


def _risk_band(prob: float):
    if prob < 0.10:
        return "low", "Low Risk", "#2DC653"
    elif prob < 0.20:
        return "moderate", "Moderate Risk", "#F4A261"
    elif prob < 0.35:
        return "high", "High Risk", "#E76F51"
    else:
        return "very-high", "Very High Risk", "#E84855"


def _top_drivers(form_data: dict) -> list:
    """Return a short list of the most influential input factors."""
    drivers = []
    inpatient = int(form_data.get("number_inpatient", 0))
    emergency = int(form_data.get("number_emergency", 0))
    discharge = str(form_data.get("discharge_disposition", ""))
    insulin = str(form_data.get("insulin", "No"))
    meds = int(form_data.get("num_medications", 15))
    diags = int(form_data.get("number_diagnoses", 7))

    if inpatient >= 2:
        drivers.append(f"Prior inpatient stays: {inpatient} (strongly elevated risk)")
    elif inpatient == 1:
        drivers.append("1 prior inpatient stay (moderate elevation)")

    if emergency >= 2:
        drivers.append(f"Prior ER visits: {emergency} (high utilisation signal)")
    elif emergency == 1:
        drivers.append("1 prior ER visit (moderate signal)")

    high_risk_discharge = ["rehab", "inpatient", "short term", "snf", "icf"]
    if any(k in discharge.lower() for k in high_risk_discharge):
        drivers.append(f"Discharge to '{discharge}' - elevated readmission category")

    if insulin in ("Up", "Down"):
        drivers.append(f"Insulin dose change ({insulin}) - active disease management")

    if meds > 20:
        drivers.append(f"High medication burden ({meds} medications)")

    if diags > 9:
        drivers.append(f"High diagnostic complexity ({diags} diagnoses)")

    if not drivers:
        drivers.append("No strongly elevated individual risk factors detected")

    return drivers