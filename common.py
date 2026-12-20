"""common.py - الكل يستخدم الملف ده بالظبط (نفس الداتا ونفس التقسيم). متعدلوش فيه من غير ما تقولوا للكل.
Install: pip install nycflights13 pandas numpy scikit-learn joblib plotly streamlit shap
"""
import numpy as np, pandas as pd
from nycflights13 import flights, weather, planes, airlines
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
THRESHOLD_MIN = 15  # delayed = arr_delay >= 15

# أعمدة ممنوعة تدخل كـ features (leakage - بتتعرف بعد الوصول)
LEAK_COLS = ["arr_time", "air_time", "arr_delay", "is_delayed", "time_hour", "tailnum", "year"]

NUM_FEATURES = ["month", "day", "sched_dep_time", "dep_delay", "sched_arr_time", "distance", "hour",
                "temp", "dewp", "humid", "wind_speed", "wind_gust", "precip", "pressure", "visib",
                "plane_age", "seats", "engines"]
CAT_FEATURES = ["carrier", "origin", "dest", "plane_type"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def load_merged():
    """flights + weather (origin, time_hour) + planes (tailnum) = داتا فيها Missing حقيقي."""
    f = flights.copy()
    w = weather[["origin", "time_hour", "temp", "dewp", "humid", "wind_speed", "wind_gust",
                 "precip", "pressure", "visib"]].drop_duplicates(["origin", "time_hour"])
    p = planes[["tailnum", "year", "type", "seats", "engines"]].rename(
        columns={"year": "plane_year", "type": "plane_type"})
    df = f.merge(w, on=["origin", "time_hour"], how="left").merge(p, on="tailnum", how="left")
    df["plane_age"] = 2013 - df["plane_year"]
    return df.drop(columns=["plane_year"])


def load_supervised():
    """بنشيل الرحلات الملغية (arr_delay فاضية) لأنها مالهاش target."""
    df = load_merged().dropna(subset=["arr_delay"]).reset_index(drop=True)
    df["is_delayed"] = (df["arr_delay"] >= THRESHOLD_MIN).astype(int)
    return df


def get_split():
    """نفس التقسيم للكل: 80% dev / 20% test (الـ test ممنوع تلمسه غير في التقييم النهائي)."""
    df = load_supervised()
    dev, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["is_delayed"])
    return dev.reset_index(drop=True), test.reset_index(drop=True)


def get_sample(df, n=60000):
    return df.sample(n=min(n, len(df)), random_state=SEED).reset_index(drop=True)


def make_preprocessor(num=NUM_FEATURES, cat=CAT_FEATURES, scale=True):
    """Preprocessor مبدئي (العضو 1 هيحسّنه). بيتعمله fit على الـ train بس جوه Pipeline."""
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50))]), cat),
    ])


# ---------- Clustering (العضو 6 و 7 يستخدموا نفس الـ features ونفس الـ sample) ----------
# ممنوع التارجت (arr_delay / is_delayed) هنا. التأخير بيتحلل بعد ما نسمّي الـ clusters فقط.
CLUSTER_NUM = ["distance", "sched_dep_time", "month", "dep_delay", "temp", "wind_speed", "visib",
               "plane_age", "seats"]
CLUSTER_CAT = ["carrier", "origin"]


def get_cluster_sample(n=30000):
    """نفس الـ sample من الـ dev لكل clustering (K-Means و Hierarchical)."""
    dev, _ = get_split()
    return dev.sample(n=min(n, len(dev)), random_state=SEED).reset_index(drop=True)


def make_cluster_preprocessor():
    """StandardScaler إجباري للـ clustering (بيعتمد على المسافات)."""
    return make_preprocessor(num=CLUSTER_NUM, cat=CLUSTER_CAT, scale=True)
