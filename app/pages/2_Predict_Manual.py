import pandas as pd
import streamlit as st

import utils
from utils import (CLF_MODELS, REG_MODELS, cluster_description, get_threshold, placeholder_banner, predict_all,
                   reference, selected, show_messages, validate_and_prepare)

st.set_page_config(page_title="Predict (Manual)", page_icon="🎯", layout="wide")
st.title("🎯 Predict – one flight")
placeholder_banner()
ref = reference()
OTHER = "➕ Other (type below)…"

reg_name, clf_name, thr = selected("reg"), selected("clf"), get_threshold()
st.caption(f"Models: **{reg_name}** · **{clf_name}** · threshold **{thr:.2f}** (change them in *Model Comparison* / *Dynamic Threshold*)")


def pick(label, options, names, key):
    opts = options + [OTHER]
    v = st.selectbox(label, opts, key=key, format_func=lambda o: o if o == OTHER else f"{o} — {names.get(o, '')}".rstrip(" —"))
    if v == OTHER:
        v = st.text_input(f"{label} (free text)", key=key + "_txt")
    return v


with st.form("flight"):
    a, b, c = st.columns(3)
    with a:
        carrier = pick("Carrier", ref["carriers"], ref["carrier_names"], "carrier")
        month = st.number_input("Month", value=7, step=1)
        sched_dep = st.number_input("Scheduled departure (HHMM)", value=1730, step=5)
    with b:
        origin = pick("Origin", ref["origins"], ref["airport_names"], "origin")
        day = st.number_input("Day", value=15, step=1)
        sched_arr = st.number_input("Scheduled arrival (HHMM)", value=2050, step=5)
    with c:
        dest = pick("Destination", ref["dests"], ref["airport_names"], "dest")
        hour = st.number_input("Hour (scheduled departure hour)", value=17, step=1)
        dep_delay = st.number_input("Departure delay (min)", value=10.0, step=1.0)
    distance = st.number_input("Distance (miles) — default is the typical distance of the chosen route", value=float(
        ref["route_dist"].get((origin, dest), 1000.0)), step=10.0)

    use_weather = st.checkbox("I know the weather (otherwise it is left empty and imputed)", value=False)
    use_plane = st.checkbox("I know the aircraft (otherwise it is left empty and imputed)", value=False)
    with st.expander("Weather & aircraft details"):
        m = ref["medians"]
        w1, w2, w3, w4 = st.columns(4)
        temp = w1.number_input("temp (°F)", value=round(m.get("temp", 55.0), 1))
        dewp = w2.number_input("dewp (°F)", value=round(m.get("dewp", 40.0), 1))
        humid = w3.number_input("humid (%)", value=round(m.get("humid", 60.0), 1))
        wind_speed = w4.number_input("wind_speed (mph)", value=round(m.get("wind_speed", 10.0), 1))
        w5, w6, w7 = st.columns(3)
        wind_gust = w5.number_input("wind_gust (mph)", value=round(m.get("wind_gust", 25.0), 1))
        precip = w6.number_input("precip (in)", value=0.0)
        visib = w7.number_input("visib (miles)", value=round(m.get("visib", 10.0), 1))
        pressure = st.number_input("pressure (mb)", value=round(m.get("pressure", 1017.0), 1))
        p1, p2, p3, p4 = st.columns(4)
        plane_type = p1.selectbox("plane_type", ref["plane_types"])
        seats = p2.number_input("seats", value=int(m.get("seats", 149)), step=1)
        engines = p3.number_input("engines", value=int(m.get("engines", 2)), step=1)
        plane_age = p4.number_input("plane_age (years)", value=float(round(m.get("plane_age", 12.0))))
    go = st.form_submit_button("Predict", type="primary")

if go:
    row = dict(carrier=carrier, origin=origin, dest=dest, month=month, day=day, sched_dep_time=sched_dep,
               sched_arr_time=sched_arr, hour=hour, dep_delay=dep_delay, distance=distance)
    if use_weather:
        row.update(temp=temp, dewp=dewp, humid=humid, wind_speed=wind_speed, wind_gust=wind_gust, precip=precip,
                   visib=visib, pressure=pressure)
    if use_plane:
        row.update(plane_type=plane_type, seats=seats, engines=engines, plane_age=plane_age)
    df_clean, warns, errs = validate_and_prepare(pd.DataFrame([row]), row_offset=1)
    st.session_state["last_manual_input"] = df_clean
    if show_messages(warns, errs):
        res = predict_all(df_clean, reg_name, clf_name, thr)
        if res is not None:
            r = res.iloc[0]
            k1, k2, k3 = st.columns(3)
            k1.metric("Expected arrival delay", f"{r['predicted_arr_delay_min']:.0f} min")
            k2.metric("Classification", r["predicted_class"], delta=f"P(delay) = {r['delay_probability']:.1%}",
                      delta_color="inverse" if r["predicted_class"] == "Delayed" else "normal")
            k3.metric("Cluster", int(r["cluster"]))
            st.progress(float(r["delay_probability"]), text=f"Probability of delay ≥ 15 min: {r['delay_probability']:.1%}")
            st.info(f"**Cluster {int(r['cluster'])}:** {cluster_description(int(r['cluster']))}")
            with st.expander("Validated input sent to the pipeline"):
                st.dataframe(df_clean, width="stretch")
