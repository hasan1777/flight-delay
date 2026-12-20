"""utils.py - تحميل الموديلات + predict (بيستدعي validate_and_prepare من validation.py).

القاعدة: الموديلات بتتحمّل بـ joblib.load بس، ومفيش أي تدريب جديد في التطبيق (no retraining).
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import CAT_FEATURES, FEATURES, NUM_FEATURES, get_sample, get_split  # noqa: E402
from validation import read_csv_safely, validate_and_prepare  # noqa: E402,F401

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SAMPLE_DIR = ROOT / "data" / "sample_inputs"
REG_MODELS = ["reg_linear", "reg_tree", "reg_adaboost"]
CLF_MODELS = ["clf_logreg", "clf_tree", "clf_adaboost"]
CLUSTER_MODEL = "kmeans"
DEFAULT_THRESHOLD = 0.5


# ------------------------------------------------------------------ الموديلات
@st.cache_resource(show_spinner="Loading model...")
def load_model(name: str):
    path = MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model file 'models/{name}.joblib' was not found.")
    return joblib.load(path)


def safe_model(name: str):
    """نفس load_model بس بيعرض st.error بدل stack trace."""
    try:
        return load_model(name)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load model '{name}': {e} Run the notebook `08_09_Hassan.ipynb` to create placeholder models, "
                 "or copy the real `.joblib` files into `models/`.")
        return None


def is_placeholder() -> bool:
    return (MODELS_DIR / "_placeholder.flag").exists()


def placeholder_banner():
    if is_placeholder():
        st.info("🧪 The models in `models/` are **small placeholder models** (trained on a sample) so the UI can be tested. "
                "Replace them with the real `.joblib` files from members 4/5/6 and delete `models/_placeholder.flag`.")


def read_results(name: str) -> pd.DataFrame | None:
    p = RESULTS_DIR / name
    return pd.read_csv(p) if p.exists() else None


def best_model(kind: str) -> str:
    """أفضل موديل من results/*.csv (RMSE أقل / F1 أعلى)، وإلا أول واحد."""
    names = REG_MODELS if kind == "reg" else CLF_MODELS
    df = read_results("regression_results.csv" if kind == "reg" else "classification_results.csv")
    try:
        if df is not None and len(df):
            col = "RMSE" if kind == "reg" else "F1"
            m = df.sort_values(col, ascending=(kind == "reg")).iloc[0]["model"]
            if m in names:
                return m
    except Exception:  # noqa: BLE001
        pass
    return names[0]


def selected(kind: str) -> str:
    key = f"sel_{kind}"
    if key not in st.session_state:
        st.session_state[key] = best_model(kind)
    return st.session_state[key]


def get_threshold() -> float:
    return float(st.session_state.get("clf_threshold", DEFAULT_THRESHOLD))


# ------------------------------------------------------------------ التوقع
def _proba(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    z = model.decision_function(X)
    return 1 / (1 + np.exp(-z))


def predict_all(df_clean: pd.DataFrame, reg_name: str, clf_name: str, threshold: float = DEFAULT_THRESHOLD):
    """df_clean جاي من validate_and_prepare. بيرجّع DataFrame فيه التوقعات (أو None لو موديل ناقص)."""
    reg, clf, km = safe_model(reg_name), safe_model(clf_name), safe_model(CLUSTER_MODEL)
    if reg is None or clf is None or km is None:
        return None
    X = df_clean[FEATURES]
    proba = _proba(clf, X)
    out = pd.DataFrame({
        "predicted_arr_delay_min": np.round(reg.predict(X), 1),
        "delay_probability": np.round(proba, 4),
        "predicted_class": np.where(proba >= threshold, "Delayed", "On time"),
        "cluster": km.predict(X),
    }, index=df_clean.index)
    return out


def show_messages(warnings: list[str], errors: list[str]) -> bool:
    """بيعرض الرسايل. بيرجّع True لو مفيش errors."""
    for e in errors:
        st.error(e)
    for w in warnings:
        st.warning(w)
    return not errors


def cluster_description(cluster_id: int) -> str:
    prof = read_results("cluster_profiles.csv")
    if prof is not None and "cluster" in prof.columns and "description" in prof.columns:
        row = prof[prof["cluster"] == cluster_id]
        if len(row):
            return str(row.iloc[0]["description"])
    return "No description available (cluster_profiles.csv not found)."


# ------------------------------------------------------------------ داتا مرجعية (من الـ dev فقط - مش من الـ test)
@st.cache_resource(show_spinner="Loading reference data...")
def dev_sample(n: int = 60000) -> pd.DataFrame:
    dev, _ = get_split()
    return get_sample(dev, n)


@st.cache_resource(show_spinner=False)
def reference() -> dict:
    dev, _ = get_split()
    try:
        from nycflights13 import airlines, airports
        carrier_names = dict(zip(airlines["carrier"], airlines["name"]))
        airport_names = dict(zip(airports["faa"], airports["name"]))
    except Exception:  # noqa: BLE001
        carrier_names, airport_names = {}, {}
    route_dist = dev.groupby(["origin", "dest"])["distance"].median().to_dict()
    medians = {c: float(dev[c].median()) for c in NUM_FEATURES if c in dev.columns and dev[c].notna().any()}
    return {
        "carriers": sorted(dev["carrier"].dropna().unique()),
        "origins": sorted(dev["origin"].dropna().unique()),
        "dests": sorted(dev["dest"].dropna().unique()),
        "plane_types": sorted(dev["plane_type"].dropna().unique()),
        "carrier_names": carrier_names,
        "airport_names": airport_names,
        "route_dist": route_dist,
        "medians": medians,
    }
