import plotly.express as px
import streamlit as st

import utils
from utils import CLF_MODELS, REG_MODELS, placeholder_banner, read_results, selected

st.set_page_config(page_title="Model Comparison", page_icon="🏆", layout="wide")
st.title("🏆 Model Selection & Comparison")
placeholder_banner()

c1, c2 = st.columns(2)
with c1:
    selected("reg")
    st.selectbox("Regression model (arr_delay, minutes)", REG_MODELS, key="sel_reg")
with c2:
    selected("clf")
    st.selectbox("Classification model (is_delayed)", CLF_MODELS, key="sel_clf")
st.success(f"Selected → regression: **{st.session_state['sel_reg']}** · classification: **{st.session_state['sel_clf']}** "
           "(used in the Predict pages).")

for title, file in [("Regression results", "regression_results.csv"), ("Classification results", "classification_results.csv")]:
    st.subheader(title)
    df = read_results(file)
    if df is None:
        st.warning(f"`results/{file}` not found.")
        continue
    st.dataframe(df, width="stretch")
    metrics = [c for c in df.columns if c != "model" and df[c].dtype.kind in "fi"]
    if metrics:
        m = st.selectbox("Metric to plot", metrics, key=file)
        st.plotly_chart(px.bar(df, x="model", y=m, text_auto=".3f", title=f"{title}: {m}"), width="stretch")
