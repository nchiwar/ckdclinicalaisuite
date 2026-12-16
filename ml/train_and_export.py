import os
import re
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

# Compatibility shim for BorutaPy on NumPy >= 1.24 / 2.x
for _alias, _py_type in [("int", int), ("float", float), ("bool", bool)]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _py_type)

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

from imblearn.over_sampling import KMeansSMOTE, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from boruta import BorutaPy
import shap

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_ARTIFACTS = ROOT_DIR / "backend" / "artifacts"
FRONTEND_DATA = ROOT_DIR / "frontend" / "src" / "data"

FEATURE_DICTIONARY = {
    "age": ("Age (years)", "Patient age in years."),
    "bp": ("Blood Pressure (mm/Hg)", "Diastolic blood pressure; hypertension accelerates kidney nephron damage."),
    "sg": ("Specific Gravity", "Measures kidney ability to concentrate urine. Lower values (<1.015) strongly signal CKD."),
    "al": ("Albumin (0–5)", "Protein leakage in urine (albuminuria); elevated levels indicate glomerular damage."),
    "su": ("Sugar (0–5)", "Urine glucose level associated with diabetic kidney stress."),
    "bgr": ("Blood Glucose Random (mg/dL)", "Random blood sugar; elevated levels point to diabetic nephropathy risk."),
    "bu": ("Blood Urea (mg/dL)", "Nitrogenous waste filtered by kidneys; rises when filtration drops."),
    "sc": ("Serum Creatinine (mg/dL)", "Primary clinical biomarker of kidney filtration. Elevated levels (>1.2) strongly indicate impaired renal function."),
    "sod": ("Sodium (mEq/L)", "Electrolyte regulated by kidneys; abnormal balance occurs in renal decline."),
    "pot": ("Potassium (mEq/L)", "Electrolyte cleared by kidneys; elevated levels occur in reduced kidney function."),
    "hemo": ("Hemoglobin (g/dL)", "Oxygen-carrying blood protein. Diseased kidneys produce less EPO, causing low hemoglobin (anemia)."),
    "pcv": ("Packed Cell Volume (%)", "Red blood cell volume percentage; drops alongside hemoglobin in CKD-related anemia."),
    "wc": ("White Blood Cell Count (cells/cumm)", "Immune cell count; elevated in infection or systemic inflammation."),
    "rc": ("Red Blood Cell Count (millions/cmm)", "Red blood cell density; declines in chronic renal anemia."),
    "rbc": ("Red Blood Cells (Urine)", "Presence of abnormal red blood cells in urine sediment."),
    "pc": ("Pus Cell (Urine)", "Abnormal pus cells indicating urinary tract or kidney inflammation."),
    "pcc": ("Pus Cell Clumps", "Clumped white cells in urine indicating active infection or pyelonephritis."),
    "ba": ("Bacteria (Urine)", "Presence of bacteria in urine analysis."),
    "htn": ("Hypertension", "Chronic high blood pressure—a leading cause and consequence of CKD."),
    "dm": ("Diabetes Mellitus", "Chronic high blood sugar—the #1 global driver of diabetic kidney disease."),
    "cad": ("Coronary Artery Disease", "Cardiovascular comorbidity tightly linked to chronic kidney decline."),
    "appet": ("Appetite", "Poor appetite is a classic uremic symptom of toxin buildup in CKD."),
    "pe": ("Pedal Edema", "Foot/ankle swelling caused by fluid retention when kidneys fail to excrete sodium/water."),
    "ane": ("Anemia", "Clinically diagnosed anemia caused by reduced renal erythropoietin production."),
}

MODEL_DESCRIPTIONS = {
    "rf": {
        "name": "Random Forest",
        "role": "Level-0 Base Learner (Bagging)",
        "what_it_is": "An ensemble of 100 independent decision trees trained on bootstrapped subsets of the patient data.",
        "what_it_does": "Reduces prediction variance by averaging votes across diverse trees, making it resilient to noisy clinical lab measurements and outliers.",
        "strength": "Strong non-linear interaction capture with low risk of overfitting on tabular clinical data.",
    },
    "xgb": {
        "name": "XGBoost",
        "role": "Level-0 Base Learner (Gradient Boosting)",
        "what_it_is": "A regularized gradient-boosted tree model that builds trees sequentially, with each new tree correcting errors made by previous ones.",
        "what_it_does": "Targets bias reduction and learns sharp threshold boundaries across key biomarkers like serum creatinine, hemoglobin, and specific gravity.",
        "strength": "Industry benchmark for structured medical datasets with strong discriminative accuracy.",
    },
    "svm": {
        "name": "RBF-SVM",
        "role": "Level-0 Base Learner (Kernel Margin)",
        "what_it_is": "A Support Vector Machine equipped with a Radial Basis Function (RBF) kernel that maps standardized features into a higher-dimensional space.",
        "what_it_does": "Finds the maximum-margin boundary separating CKD from healthy patients, capturing smooth geometric relationships that tree splits approximate.",
        "strength": "High generalization power on small-to-medium standardized clinical datasets (N=400).",
    },
    "stacking": {
        "name": "Stacking Ensemble",
        "role": "Level-1 Meta-Architecture (RF + XGB + SVM → Logistic Regression)",
        "what_it_is": "A two-tier ensemble combining Random Forest, XGBoost, and RBF-SVM predictions via a Logistic Regression meta-learner trained on out-of-fold probabilities.",
        "what_it_does": "Balances variance reduction (RF), bias reduction (XGBoost), and smooth margin separation (SVM) into a single calibrated clinical probability.",
        "strength": "Eliminates single-model blind spots and outputs well-calibrated risk probabilities ideal for clinical screening.",
    },
}


# ==============================================================================
# 1. DATA LOADING & DETERMINISTIC CLEANING
# ==============================================================================
def load_and_clean_ckd_data():
    ml_dir = Path(__file__).resolve().parent
    candidates = [
        ml_dir / "chronic_kidney_disease.arff",
        ml_dir / "chronic_kidney_disease_full.arff",
        ml_dir / "kidney_disease.csv",
        ROOT_DIR / "chronic_kidney_disease.arff",
        ROOT_DIR / "kidney_disease.csv",
    ]
    filepath = next((p for p in candidates if p.exists()), None)
    if filepath is None:
        raise FileNotFoundError(
            f"Place 'chronic_kidney_disease.arff' or 'kidney_disease.csv' inside {ml_dir}"
        )

    print(f"Loading dataset: {filepath}")
    if filepath.suffix.lower() == ".arff":
        columns, rows, in_data = [], [], False
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("%"):
                    continue
                if not in_data:
                    if line.lower().startswith("@attribute"):
                        m = re.match(r"@attribute\s+['\"]?([^'\"\s]+)['\"]?", line, re.I)
                        if m:
                            columns.append(m.group(1).strip().lower())
                    elif line.lower().startswith("@data"):
                        in_data = True
                else:
                    clean_line = re.sub(r"[\t\r\n]", "", line)
                    vals = [v.strip().strip("'\"") for v in clean_line.split(",")]
                    while len(vals) > len(columns) and vals[-1] == "":
                        vals.pop()
                    if len(vals) > len(columns):
                        vals = [v for v in vals if v != ""]
                    if len(vals) == len(columns):
                        rows.append(vals)
        df = pd.DataFrame(rows, columns=columns)
    else:
        df = pd.read_csv(filepath)

    df.columns = [c.strip().lower() for c in df.columns]
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    df = df.rename(columns={"wbcc": "wc", "rbcc": "rc", "class": "classification"})

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(r"[\t\r\n]", "", regex=True)
            .str.strip()
            .str.strip("'\"")
            .replace({"?": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
        )

    num_cols = [
        c for c in [
            "age", "bp", "sg", "al", "su", "bgr", "bu",
            "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"
        ] if c in df.columns
    ]
    cat_cols = [
        c for c in [
            "rbc", "pc", "pcc", "ba", "htn",
            "dm", "cad", "appet", "pe", "ane"
        ] if c in df.columns
    ]

    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    target_col = "classification" if "classification" in df.columns else df.columns[-1]
    df[target_col] = df[target_col].str.strip().str.lower()
    df = df.dropna(subset=[target_col]).copy()

    y = df[target_col].map({"ckd": 1, "ck": 1, "notckd": 0})
    if y.isna().any():
        raise ValueError(f"Unexpected target labels: {df[target_col].unique()}")

    X = df[num_cols + cat_cols].copy()
    return X, y.astype(int), num_cols, cat_cols


# ==============================================================================
# 2. LEAKAGE-SAFE PIPELINE COMPONENTS
# ==============================================================================
class SafeKMeansSMOTE(KMeansSMOTE):
    def _fit_resample(self, X, y):
        try:
            return super()._fit_resample(X, y)
        except (RuntimeError, ValueError):
            return SMOTE(
                sampling_strategy=self.sampling_strategy,
                k_neighbors=min(self.k_neighbors, 3),
                random_state=self.random_state,
            ).fit_resample(X, y)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        if X_arr.shape[1] <= 1:
            self.support_mask_ = np.ones(X_arr.shape[1], dtype=bool)
            return self
        corr_matrix = np.nan_to_num(np.abs(np.corrcoef(X_arr, rowvar=False)), nan=0.0)
        upper = np.triu(corr_matrix, k=1)
        to_drop = [i for i in range(upper.shape[1]) if np.any(upper[:, i] > self.threshold)]
        self.support_mask_ = np.array([i not in to_drop for i in range(X_arr.shape[1])], dtype=bool)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_mask_]

    def get_support(self):
        return self.support_mask_


class BorutaSelector(BaseEstimator, TransformerMixin):
    def __init__(self, n_estimators: int = 50, max_iter: int = 50, min_features: int = 3, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.min_features = min_features
        self.random_state = random_state

    def fit(self, X, y):
        X_arr, y_arr = np.asarray(X), np.asarray(y)
        rf = RandomForestClassifier(
            n_jobs=1, class_weight="balanced", max_depth=5, random_state=self.random_state
        )
        self.boruta_ = BorutaPy(
            estimator=rf, n_estimators=self.n_estimators, max_iter=self.max_iter,
            random_state=self.random_state, verbose=0
        )
        self.boruta_.fit(X_arr, y_arr)
        mask = self.boruta_.support_.copy()
        if mask.sum() < self.min_features:
            mask = self.boruta_.support_ | self.boruta_.support_weak_
        if mask.sum() < min(self.min_features, X_arr.shape[1]):
            top_idx = np.argsort(self.boruta_.ranking_)[:min(self.min_features, X_arr.shape[1])]
            mask = np.zeros(X_arr.shape[1], dtype=bool)
            mask[top_idx] = True
        self.support_mask_ = mask
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_mask_]

    def get_support(self):
        return self.support_mask_


def make_feature_pipeline(num_cols, cat_cols, random_state=RANDOM_STATE):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", ImbPipeline([
                ("imputer", KNNImputer(n_neighbors=5)),
                ("scaler", StandardScaler()),
            ]), num_cols),
            ("cat", ImbPipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat_cols),
        ],
        verbose_feature_names_out=True,
    )
    smote = SafeKMeansSMOTE(
        sampling_strategy="auto", k_neighbors=3, cluster_balance_threshold=0.01, random_state=random_state
    )
    corr_filter = CorrelationFilter(threshold=0.85)
    boruta = BorutaSelector(n_estimators=50, max_iter=50, min_features=3, random_state=random_state)
    rfecv = RFECV(
        estimator=RandomForestClassifier(n_estimators=50, max_depth=6, random_state=random_state, n_jobs=1),
        step=1,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state),
        scoring="recall",
        min_features_to_select=3,
        n_jobs=1,
    )
    return preprocessor, smote, corr_filter, boruta, rfecv


def make_models(random_state=RANDOM_STATE):
    rf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=1)
    xgb = XGBClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=random_state, n_jobs=1,
    )
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=random_state)
    stacking = StackingClassifier(
        estimators=[("rf", clone(rf)), ("xgb", clone(xgb)), ("svm", clone(svm))],
        final_estimator=LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=random_state),
        cv=5,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )
    return {"rf": rf, "xgb": xgb, "svm": svm, "stacking": stacking}


def format_feature_label(raw_name: str) -> str:
    base = raw_name.split("_")[0]
    if "_" in raw_name:
        val = "_".join(raw_name.split("_")[1:])
        nice_base = FEATURE_DICTIONARY.get(base, (base.upper(), ""))[0]
        return f"{nice_base} = {val}"
    return FEATURE_DICTIONARY.get(raw_name, (raw_name.upper(), ""))[0]


def get_feature_description(raw_name: str) -> str:
    base = raw_name.split("_")[0]
    return FEATURE_DICTIONARY.get(base, (raw_name, "Clinical laboratory attribute."))[1]


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_ckd": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "minority_recall_notckd": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def main():
    t0 = time.time()
    X, y, num_cols, cat_cols = load_and_clean_ckd_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    # ------------------------------------------------------------------
    # STEP A: Strictly Leakage-Safe 10-Fold Stratified CV across all 4 models
    # ------------------------------------------------------------------
    print("Running 10-Fold Stratified Cross-Validation across all 4 models...")
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    cv_store = {m: [] for m in ["rf", "xgb", "svm", "stacking"]}

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va_f, y_va_f = X_train.iloc[val_idx], y_train.iloc[val_idx]

        pre, smote, corr_f, boruta, rfecv = make_feature_pipeline(num_cols, cat_cols, RANDOM_STATE)

        X_tr_p = pre.fit_transform(X_tr_f)
        X_va_p = pre.transform(X_va_f)

        X_tr_res, y_tr_res = smote.fit_resample(X_tr_p, y_tr_f)

        X_tr_c = corr_f.fit_transform(X_tr_res)
        X_va_c = corr_f.transform(X_va_p)

        X_tr_b = boruta.fit_transform(X_tr_c, y_tr_res)
        X_va_b = boruta.transform(X_va_c)

        X_tr_s = rfecv.fit_transform(X_tr_b, y_tr_res)
        X_va_s = rfecv.transform(X_va_b)

        fold_models = make_models(RANDOM_STATE)
        for m_id, clf in fold_models.items():
            clf.fit(X_tr_s, y_tr_res)
            preds = clf.predict(X_va_s)
            probas = clf.predict_proba(X_va_s)[:, 1]
            cv_store[m_id].append(compute_metrics(y_va_f, preds, probas))

        print(f"  Completed CV Fold {fold_idx}/10 (selected {X_tr_s.shape[1]} features)")

    # ------------------------------------------------------------------
    # STEP B: Final Fit on Full 75% Training Set & Evaluation on 25% Holdout
    # ------------------------------------------------------------------
    print("\nFitting final leakage-safe pipeline on full 75% training split...")
    pre, smote, corr_f, boruta, rfecv = make_feature_pipeline(num_cols, cat_cols, RANDOM_STATE)

    X_train_p = pre.fit_transform(X_train)
    X_test_p = pre.transform(X_test)
    raw_ohe_names = np.array([
        n.replace("num__", "").replace("cat__", "")
        for n in pre.get_feature_names_out()
    ])

    X_train_res, y_train_res = smote.fit_resample(X_train_p, y_train)

    X_train_c = corr_f.fit_transform(X_train_res)
    X_test_c = corr_f.transform(X_test_p)

    X_train_b = boruta.fit_transform(X_train_c, y_train_res)
    X_test_b = boruta.transform(X_test_c)

    X_train_s = rfecv.fit_transform(X_train_b, y_train_res)
    X_test_s = rfecv.transform(X_test_b)

    # Collapse 3 selection masks into ONE static boolean mask for lean Render inference
    mask_corr = corr_f.get_support()
    mask_boruta = boruta.get_support()
    mask_rfecv = rfecv.get_support()
    selected_indices = np.arange(len(raw_ohe_names))[mask_corr][mask_boruta][mask_rfecv]
    combined_mask = np.zeros(len(raw_ohe_names), dtype=bool)
    combined_mask[selected_indices] = True
    selected_features = raw_ohe_names[combined_mask].tolist()

    # Sanity check equivalence
    assert np.allclose(X_test_p[:, combined_mask], X_test_s), "Combined mask mismatch!"

    final_models = make_models(RANDOM_STATE)
    fpr_grid = np.linspace(0.0, 1.0, 51)
    roc_chart_data = [{"fpr": round(float(f), 3), "baseline": round(float(f), 3)} for f in fpr_grid]

    model_results = []
    for m_id, clf in final_models.items():
        clf.fit(X_train_s, y_train_res)
        y_pred = clf.predict(X_test_s)
        y_proba = clf.predict_proba(X_test_s)[:, 1]
        holdout_m = compute_metrics(y_test, y_pred, y_proba)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        interp_tpr = np.interp(fpr_grid, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        for idx, val in enumerate(interp_tpr):
            roc_chart_data[idx][m_id] = round(float(val), 4)

        cv_summary = {}
        for metric_key in holdout_m.keys():
            vals = [fold[metric_key] for fold in cv_store[m_id]]
            cv_summary[metric_key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }

        # Composite clinical ranking score (prioritizing CV stability, ROC-AUC, and Sensitivity)
        composite = (
            0.30 * holdout_m["roc_auc"]
            + 0.25 * holdout_m["sensitivity_ckd"]
            + 0.20 * holdout_m["minority_recall_notckd"]
            + 0.25 * cv_summary["f1"]["mean"]
        )

        model_results.append({
            "id": m_id,
            **MODEL_DESCRIPTIONS[m_id],
            "holdout": {k: round(v, 4) for k, v in holdout_m.items()},
            "cv_10fold": cv_summary,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "composite_score": round(float(composite), 4),
        })

    # Determine Best Model (prefer stacking on near-ties <= 0.003 due to superior calibration)
    best_model = max(
        model_results,
        key=lambda m: (m["composite_score"] + (0.003 if m["id"] == "stacking" else 0.0))
    )

    # ------------------------------------------------------------------
    # STEP C: SHAP Global Feature Importance (XGBoost base learner inside Stacking)
    # ------------------------------------------------------------------
    print("Computing SHAP global feature importance...")
    X_test_sel_df = pd.DataFrame(X_test_s, columns=selected_features)
    stacking_clf = final_models["stacking"]
    try:
        explainer = shap.TreeExplainer(stacking_clf.named_estimators_["xgb"])
        shap_vals = explainer.shap_values(X_test_sel_df)
        shap_source = "XGBoost Base Learner (TreeSHAP)"
    except Exception:
        explainer = shap.TreeExplainer(stacking_clf.named_estimators_["rf"])
        raw_shap = explainer.shap_values(X_test_sel_df)
        shap_vals = raw_shap[1] if isinstance(raw_shap, list) else (raw_shap[:, :, 1] if raw_shap.ndim == 3 else raw_shap)
        shap_source = "Random Forest Base Learner (TreeSHAP)"

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_features = []
    for idx, feat in enumerate(selected_features):
        col_vals = X_test_sel_df[feat].values
        sv = shap_vals[:, idx]
        corr = np.corrcoef(col_vals, sv)[0, 1] if np.std(col_vals) > 0 and np.std(sv) > 0 else 0.0
        direction = (
            "Higher values push toward CKD"
            if corr >= 0
            else "Lower values push toward CKD"
        )
        shap_features.append({
            "feature": feat,
            "label": format_feature_label(feat),
            "description": get_feature_description(feat),
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
            "direction": direction,
            "direction_sign": "positive" if corr >= 0 else "negative",
        })
    shap_features.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    # ------------------------------------------------------------------
    # STEP D: Build Realistic Patient Presets for Live Demo Simulator
    # ------------------------------------------------------------------
    X_filled = X.copy()
    for col in num_cols:
        X_filled[col] = X_filled[col].fillna(round(float(X[col].median()), 2))
    for col in cat_cols:
        X_filled[col] = X_filled[col].fillna(str(X[col].mode().iloc[0]))

    test_probas_stack = stacking_clf.predict_proba(X_test_s)[:, 1]
    high_risk_pos = int(np.argmax(test_probas_stack))
    low_risk_pos = int(np.argmin(test_probas_stack))
    borderline_pos = int(np.argmin(np.abs(test_probas_stack - 0.55)))

    def extract_patient_dict(test_row_pos):
        orig_idx = X_test.index[test_row_pos]
        row = X_filled.loc[orig_idx]
        return {
            col: (round(float(row[col]), 3) if col in num_cols else str(row[col]))
            for col in (num_cols + cat_cols)
        }

    presets = {
        "high_risk": {
            "label": "High-Risk CKD Profile",
            "summary": "Elevated serum creatinine, albuminuria, low hemoglobin & hypertension.",
            "values": extract_patient_dict(high_risk_pos),
        },
        "healthy": {
            "label": "Healthy Control Profile",
            "summary": "Normal renal filtration, normal specific gravity, strong hemoglobin.",
            "values": extract_patient_dict(low_risk_pos),
        },
        "borderline": {
            "label": "Borderline Clinical Case",
            "summary": "Mixed markers useful for demonstrating probabilistic uncertainty.",
            "values": extract_patient_dict(borderline_pos),
        },
    }

    # Assemble complete dashboard JSON
    dashboard_payload = {
        "dataset": {
            "name": "UCI Chronic Kidney Disease (CKD)",
            "total_instances": int(len(X)),
            "total_attributes": int(X.shape[1]),
            "numerical_count": len(num_cols),
            "categorical_count": len(cat_cols),
            "missing_cells_imputed": int(X.isna().sum().sum()),
            "ckd_count": int((y == 1).sum()),
            "notckd_count": int((y == 0).sum()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "cv_folds": 10,
        },
        "feature_selection": {
            "funnel": [
                {"stage": "Raw UCI Attributes", "count": int(X.shape[1]), "detail": "14 numerical + 10 categorical clinical attributes"},
                {"stage": "One-Hot Encoded", "count": int(len(raw_ohe_names)), "detail": "After KNN (k=5) + Mode imputation & scaling"},
                {"stage": "Pearson Filter (|r|≤0.85)", "count": int(mask_corr.sum()), "detail": "Removed redundant collinear features"},
                {"stage": "Boruta (All-Relevant)", "count": int(mask_boruta.sum()), "detail": "Retained statistically significant features vs shadow copies"},
                {"stage": "RFECV (Optimal Subset)", "count": int(mask_rfecv.sum()), "detail": "Final minimal subset maximizing clinical recall"},
            ],
            "selected_features": [
                {"id": f, "label": format_feature_label(f), "description": get_feature_description(f)}
                for f in selected_features
            ],
        },
        "best_model_id": best_model["id"],
        "best_model_verdict": {
            "id": best_model["id"],
            "name": best_model["name"],
            "headline": f"{best_model['name']} achieved {best_model['holdout']['accuracy']*100:.1f}% holdout accuracy, {best_model['holdout']['sensitivity_ckd']*100:.1f}% CKD sensitivity, and {best_model['holdout']['roc_auc']:.4f} ROC-AUC.",
            "rationale": (
                "By combining Random Forest (variance reduction), XGBoost (bias reduction), and RBF-SVM (margin separation) "
                "through a Logistic Regression meta-learner, the Stacking Ensemble delivers top-tier clinical sensitivity "
                "alongside calibrated probability estimates across 10-fold cross-validation."
                if best_model["id"] == "stacking"
                else f"{best_model['name']} achieved the highest composite clinical score across 10-fold CV F1, holdout ROC-AUC, and class recall."
            ),
        },
        "models": model_results,
        "roc_curves": roc_chart_data,
        "shap": {
            "explainer_source": shap_source,
            "features": shap_features,
        },
        "presets": presets,
    }

    # Save artifacts to both backend/artifacts and frontend/src/data
    BACKEND_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    FRONTEND_DATA.mkdir(parents=True, exist_ok=True)

    inference_bundle = {
        "preprocessor": pre,
        "combined_mask": combined_mask,
        "stacking_model": stacking_clf,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "selected_features": selected_features,
    }
    joblib.dump(inference_bundle, BACKEND_ARTIFACTS / "inference_bundle.joblib", compress=3)

    with open(BACKEND_ARTIFACTS / "dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2)

    with open(FRONTEND_DATA / "dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2)

    print(f"\nExport complete in {time.time() - t0:.1f}s!")
    print(f"  -> {BACKEND_ARTIFACTS / 'inference_bundle.joblib'}")
    print(f"  -> {BACKEND_ARTIFACTS / 'dashboard_data.json'}")
    print(f"  -> {FRONTEND_DATA / 'dashboard_data.json'}")
    print(f"  Best Model: {best_model['name']} (Holdout AUC: {best_model['holdout']['roc_auc']})")


if __name__ == "__main__":
    main()