"""preprocess.py - final preprocessing pipeline (Member 1).

Usage for the other members:

    from common import *
    from preprocess import build_preprocessor
    from sklearn.pipeline import Pipeline

    pre  = build_preprocessor()    # uses the settings chosen in the notebook (models/preprocess_config.json)
    pipe = Pipeline([("pre", pre), ("clf", YourModel())])
    # fitting happens inside the Pipeline / cross-validation on the training fold only -> no data leakage

Notes:
- The pipeline is fitted on the train set (dev) only. Never fit it on test.
- models/preprocessor.joblib is a copy already fitted on the whole dev set (for inference / the app).
  Do NOT use it inside cross-validation on dev; build a fresh build_preprocessor() instead.
- No column from LEAK_COLS can enter the pipeline (there is an assert).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from common import NUM_FEATURES, CAT_FEATURES, LEAK_COLS

# Continuous columns eligible for winsorizing (not month/day/hour/sched_* because those are calendar values, not measurements)
WINSOR_COLS = ["dep_delay", "distance", "temp", "dewp", "humid", "wind_speed", "wind_gust",
               "precip", "pressure", "visib", "plane_age", "seats"]

CONFIG_PATH = Path(__file__).resolve().parent / "models" / "preprocess_config.json"
DEFAULT_CONFIG = {"missing": "median+indicator", "winsorize": False, "scale": True, "encode": "onehot"}
MISSING_OPTIONS = ("none", "median", "median+indicator")


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip to the (lower, upper) percentiles. The bounds are learned in fit(), i.e. on the training data only."""

    def __init__(self, lower=0.01, upper=0.99, idx=None):
        self.lower = lower
        self.upper = upper
        self.idx = idx

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.idx_ = list(range(X.shape[1])) if self.idx is None else list(self.idx)
        if self.idx_:
            self.lo_ = np.nanpercentile(X[:, self.idx_], self.lower * 100, axis=0)
            self.hi_ = np.nanpercentile(X[:, self.idx_], self.upper * 100, axis=0)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        if self.idx_:
            X[:, self.idx_] = np.clip(X[:, self.idx_], self.lo_, self.hi_)
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


class MissingFlagger(BaseEstimator, TransformerMixin):
    """Missing indicator: one 0/1 column for every column that had missing values in the training data (numeric or categorical)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.n_features_in_ = X.shape[1]
        self.pos_ = np.flatnonzero(X.isna().any().to_numpy())
        self.names_ = [f"{c}_missing" for c in X.columns[self.pos_]]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return X.iloc[:, self.pos_].isna().to_numpy().astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names_, dtype=object)


def load_config(path=CONFIG_PATH):
    """Read the settings chosen by the notebook (if the file exists); otherwise return the defaults."""
    cfg = dict(DEFAULT_CONFIG)
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in saved.items() if k in DEFAULT_CONFIG})
    return cfg


def build_preprocessor(missing=None, winsorize=None, scale=None, encode=None,
                       num=NUM_FEATURES, cat=CAT_FEATURES):
    """Return an (unfitted) ColumnTransformer. Any argument left as None is taken from the saved config.

    missing  : "none" (leave NaN to the model - HistGradientBoosting only) | "median" (median/mode) | "median+indicator"
    winsorize: clip WINSOR_COLS at the 1st/99th percentile (bounds learned on the training data only)
    scale    : StandardScaler on numeric columns (for linear / distance-based models)
    encode   : "onehot" (dense output) | "ordinal" (for tree models with categorical_features)
    Output column order: categorical first (exactly len(cat) columns when encode="ordinal"), then numeric, then flags.
    """
    cfg = load_config()
    for k, v in (("missing", missing), ("winsorize", winsorize), ("scale", scale), ("encode", encode)):
        if v is not None:
            cfg[k] = v
    missing, winsorize, scale, encode = cfg["missing"], cfg["winsorize"], cfg["scale"], cfg["encode"]

    assert not set(num) & set(LEAK_COLS) and not set(cat) & set(LEAK_COLS), "LEAK_COLS columns are forbidden as features"
    if missing not in MISSING_OPTIONS:
        raise ValueError(f"missing must be one of {MISSING_OPTIONS}")
    if encode not in ("onehot", "ordinal"):
        raise ValueError("encode must be 'onehot' or 'ordinal'")
    if missing == "none" and (winsorize or scale):
        raise ValueError("missing='none' leaves NaN to the model, so scale/winsorize cannot be used with it (pass scale=False)")

    # ---- numeric ----
    if missing == "none":
        num_pipe = "passthrough"
    else:
        steps = [("imp", SimpleImputer(strategy="median"))]
        if winsorize:
            steps.append(("win", Winsorizer(0.01, 0.99, idx=[i for i, c in enumerate(num) if c in WINSOR_COLS])))
        if scale:
            steps.append(("sc", StandardScaler()))
        num_pipe = Pipeline(steps)

    # ---- categorical ----
    if encode == "onehot":
        enc = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)
    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                             encoded_missing_value=np.nan)
    cat_steps = ([] if missing == "none" else [("imp", SimpleImputer(strategy="most_frequent"))]) + [("enc", enc)]

    transformers = [("cat", Pipeline(cat_steps), list(cat)), ("num", num_pipe, list(num))]
    if missing == "median+indicator":
        transformers.append(("flag", MissingFlagger(), list(num) + list(cat)))
    return ColumnTransformer(transformers, sparse_threshold=0, verbose_feature_names_out=False)
