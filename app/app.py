"""Flight Delay Prediction & Risk Analysis - Streamlit app (الصفحة الرئيسية: Overview)
تشغيل:  streamlit run app/app.py
"""
import streamlit as st

import utils  # noqa: F401  (بيضيف root للـ sys.path)
from utils import FEATURES, placeholder_banner

st.set_page_config(page_title="Flight Delay Prediction", page_icon="✈️", layout="wide")

st.title("✈️ Flight Delay Prediction & Risk Analysis")
st.caption("NYC flights 2013 (JFK · LGA · EWR) — prediction at departure time")
placeholder_banner()

c1, c2, c3 = st.columns(3)
c1.metric("Flights (after removing cancelled)", "327,346")
c2.metric("Delayed (arr_delay ≥ 15 min)", "≈ 24.5%")
c3.metric("Input features", len(FEATURES))

st.header("Idea")
st.markdown(
    """
The app takes **new flight data**, **validates it**, applies the **same saved pipeline** (loaded with `joblib`, **no retraining**),
and returns:

1. **Regression** – expected arrival delay in minutes (`arr_delay`).
2. **Classification** – *Delayed / On time* with the **probability** of delay (`is_delayed = arr_delay ≥ 15`).
3. **Clustering** – the flight's cluster and its description (unsupervised, target not used).
"""
)

st.header("Data")
st.markdown(
    """
`nycflights13` (flights + weather + planes), originally from the US Bureau of Transportation Statistics.
Merged by `common.py`; the same split for everyone (`seed=42`, 80% dev / 20% test). The **test set is never used in this app**.
Prediction time = **departure**, so `dep_delay` is allowed, while arrival-time columns are leakage and forbidden.
"""
)
with st.expander("Features used by the models"):
    st.write(", ".join(FEATURES))
with st.expander("Targets"):
    st.markdown("- Regression: `arr_delay` (minutes)\n- Classification: `is_delayed` = `arr_delay ≥ 15`")

st.header("Pages")
st.markdown(
    """
| Page | What it does |
|---|---|
| Data Exploration | statistics and plots |
| Predict Manual | enter one flight → delay (min), probability, cluster |
| Batch Prediction | upload CSV → validated → predictions → download |
| Model Comparison | choose the model per task + metrics tables/chart |
| Clustering View | cluster profiles, scatter, dendrogram |
| Dynamic Threshold | slider → precision / recall / confusion matrix |
| Explain | SHAP explanation for one flight |
"""
)
