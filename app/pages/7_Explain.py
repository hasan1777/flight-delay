import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import utils
from utils import CLF_MODELS, FEATURES, REG_MODELS, dev_sample, placeholder_banner, safe_model, selected

st.set_page_config(page_title="Explain", page_icon="🔍", layout="wide")
st.title("🔍 Explain a prediction (SHAP)")
placeholder_banner()

try:
    import shap
except Exception:  # noqa: BLE001
    st.error("The `shap` package is not installed (`pip install shap`).")
    st.stop()

task = st.radio("Task", ["Classification", "Regression"], horizontal=True)
default = selected("clf") if task == "Classification" else selected("reg")
name = st.selectbox("Model", CLF_MODELS if task == "Classification" else REG_MODELS,
                    index=(CLF_MODELS if task == "Classification" else REG_MODELS).index(default))

src = st.radio("Flight", ["Random flight from dev sample", "Last flight from Predict (Manual)"], horizontal=True)
sample = dev_sample(60000)
if src.startswith("Last") and "last_manual_input" in st.session_state:
    row = st.session_state["last_manual_input"].head(1)
else:
    if src.startswith("Last"):
        st.info("No manual prediction yet - showing a random flight.")
    i = st.number_input("Sample index", 0, len(sample) - 1, 0, step=1)
    row = sample.loc[[int(i)], FEATURES]
st.dataframe(row, width="stretch")

model = safe_model(name)
if model is None:
    st.stop()


@st.cache_resource(show_spinner="Building explainer...")
def make_explainer(model_name: str):
    m = safe_model(model_name)
    prep, est = m[:-1], m[-1]
    bg = prep.transform(sample[FEATURES].head(200))
    bg = bg.toarray() if hasattr(bg, "toarray") else np.asarray(bg)
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    try:
        ex = shap.TreeExplainer(est)
        kind = "tree"
    except Exception:  # noqa: BLE001
        if hasattr(est, "coef_"):
            ex, kind = shap.LinearExplainer(est, bg), "linear"
        else:
            f = est.predict_proba if hasattr(est, "predict_proba") else est.predict
            fn = (lambda X: f(X)[:, 1]) if hasattr(est, "predict_proba") else f
            ex, kind = shap.Explainer(fn, bg[:50]), "model-agnostic"
    return prep, ex, names, kind


try:
    prep, ex, names, kind = make_explainer(name)
    X = prep.transform(row[FEATURES])
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    sv = ex(X) if kind == "model-agnostic" else ex.shap_values(X)
    vals = sv.values if hasattr(sv, "values") else sv
    vals = np.asarray(vals[1] if isinstance(vals, list) else vals)
    if vals.ndim == 3:
        vals = vals[..., -1]
    vals = vals[0]
except Exception as e:  # noqa: BLE001
    st.error(f"Could not compute SHAP values for this model ({type(e).__name__}). Try another model.")
    st.stop()

top = pd.DataFrame({"feature": names, "shap": vals}).assign(abs=lambda d: d["shap"].abs()).nlargest(15, "abs")
top["direction"] = np.where(top["shap"] >= 0, "pushes UP", "pushes DOWN")
fig = px.bar(top.sort_values("abs"), x="shap", y="feature", color="direction", orientation="h",
             color_discrete_map={"pushes UP": "#d62728", "pushes DOWN": "#1f77b4"},
             title=f"Top 15 feature contributions ({kind} SHAP) – {name}")
st.plotly_chart(fig, width="stretch")
st.caption("Classification: contributions to the model output (log-odds / probability scale depends on the model). "
           "Regression: contributions in minutes. Red increases the predicted delay, blue decreases it.")
