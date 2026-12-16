import json
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "inference_bundle.joblib"
DASHBOARD_PATH = ARTIFACTS_DIR / "dashboard_data.json"

app = FastAPI(
    title="CKD Stacking Ensemble Inference API",
    description="Leakage-safe Chronic Kidney Disease prediction & model benchmark service.",
    version="1.0.0",
)

# Configure CORS (set ALLOWED_ORIGINS on Render to your Vercel URL once deployed)
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load artifacts once at startup
if not BUNDLE_PATH.exists() or not DASHBOARD_PATH.exists():
    raise RuntimeError(
        "Missing model artifacts! Run 'python ml/train_and_export.py' before starting the API."
    )

bundle = joblib.load(BUNDLE_PATH)
with open(DASHBOARD_PATH, "r", encoding="utf-8") as f:
    dashboard_data = json.load(f)


class PatientInput(BaseModel):
    # Numerical clinical attributes (missing fields are imputed via fitted KNNImputer)
    age: Optional[float] = None
    bp: Optional[float] = None
    sg: Optional[float] = None
    al: Optional[float] = None
    su: Optional[float] = None
    bgr: Optional[float] = None
    bu: Optional[float] = None
    sc: Optional[float] = None
    sod: Optional[float] = None
    pot: Optional[float] = None
    hemo: Optional[float] = None
    pcv: Optional[float] = None
    wc: Optional[float] = None
    rc: Optional[float] = None
    # Categorical clinical attributes (missing fields are imputed via fitted Mode SimpleImputer)
    rbc: Optional[str] = None
    pc: Optional[str] = None
    pcc: Optional[str] = None
    ba: Optional[str] = None
    htn: Optional[str] = None
    dm: Optional[str] = None
    cad: Optional[str] = None
    appet: Optional[str] = None
    pe: Optional[str] = None
    ane: Optional[str] = None


@app.api_route("/", methods=["GET", "HEAD"])
def root():
    return {
        "service": "NephroIQ CKD Stacking Ensemble API",
        "status": "online",
        "health": "/api/health",
        "docs": "/docs",
    }

@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "model": "StackingClassifier (RF + XGBoost + RBF-SVM -> LogisticRegression)",
        "selected_features_count": len(bundle["selected_features"]),
    }


@app.get("/api/dashboard")
def get_dashboard():
    return dashboard_data


@app.post("/api/predict")
def predict_ckd(patient: PatientInput):
    try:
        payload = patient.model_dump()
        num_cols = bundle["num_cols"]
        cat_cols = bundle["cat_cols"]

        row = {}
        for col in num_cols:
            val = payload.get(col)
            row[col] = np.nan if val is None else float(val)
        for col in cat_cols:
            val = payload.get(col)
            row[col] = np.nan if (val is None or str(val).strip() == "") else str(val).strip().lower()

        input_df = pd.DataFrame([row], columns=num_cols + cat_cols)

        # Apply fitted leakage-safe preprocessor + exact Boruta/RFECV column mask
        X_preprocessed = bundle["preprocessor"].transform(input_df)
        X_selected = X_preprocessed[:, bundle["combined_mask"]]

        stacking_model = bundle["stacking_model"]
        ckd_prob = float(stacking_model.predict_proba(X_selected)[0, 1])
        pred_class = int(stacking_model.predict(X_selected)[0])

        # Extract individual Level-0 base learner votes for transparency
        base_labels = {
            "rf": "Random Forest (Bagging)",
            "xgb": "XGBoost (Boosting)",
            "svm": "RBF-SVM (Margin)",
        }
        base_votes = []
        for key, label in base_labels.items():
            est = stacking_model.named_estimators_[key]
            p_ckd = float(est.predict_proba(X_selected)[0, 1])
            base_votes.append({
                "id": key,
                "name": label,
                "ckd_probability": round(p_ckd, 4),
                "vote": "CKD Positive" if p_ckd >= 0.5 else "Not CKD",
            })

        if ckd_prob >= 0.70:
            risk_tier = "High Risk"
        elif ckd_prob >= 0.35:
            risk_tier = "Moderate Risk"
        else:
            risk_tier = "Low Risk"

        # Quick clinical flag summary for the demo readout
        clinical_flags = []
        if payload.get("sc") is not None and payload["sc"] > 1.2:
            clinical_flags.append(f"Elevated Serum Creatinine ({payload['sc']} mg/dL > 1.2)")
        if payload.get("hemo") is not None and payload["hemo"] < 12.0:
            clinical_flags.append(f"Low Hemoglobin ({payload['hemo']} g/dL < 12.0)")
        if payload.get("sg") is not None and payload["sg"] <= 1.015:
            clinical_flags.append(f"Low Urine Specific Gravity ({payload['sg']} ≤ 1.015)")
        if payload.get("al") is not None and payload["al"] >= 1:
            clinical_flags.append(f"Albuminuria detected (Albumin = {int(payload['al'])})")
        if payload.get("htn") == "yes":
            clinical_flags.append("Hypertension present")
        if payload.get("dm") == "yes":
            clinical_flags.append("Diabetes Mellitus present")

        return {
            "prediction": pred_class,
            "label": "Chronic Kidney Disease (CKD)" if pred_class == 1 else "No Chronic Kidney Disease (Not CKD)",
            "ckd_probability": round(ckd_prob, 4),
            "not_ckd_probability": round(1.0 - ckd_prob, 4),
            "risk_tier": risk_tier,
            "base_model_votes": base_votes,
            "clinical_flags": clinical_flags or ["No major high-risk biomarker thresholds triggered."],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Inference failed: {str(exc)}")