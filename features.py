"""features.py - Feature Engineering (العضو 3)

كل الـ features هنا بتتحسب من معلومات معروفة وقت الإقلاع (مفيش أي عمود من LEAK_COLS).

الاستخدام:
    from common import *
    from features import add_features, NEW_NUM, NEW_CAT, ALL_NUM, ALL_CAT
    dev, test = get_split()
    dev_fe = add_features(dev)
"""
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------- القوائم
NEW_NUM = ["dep_hour", "day_of_week", "is_weekend", "is_holiday_season",
           "sched_duration", "bad_weather", "speed_proxy"]
NEW_CAT = ["part_of_day", "route"]
NEW_FEATURES = NEW_NUM + NEW_CAT

# الأعمدة الممنوعة (نسخة من common.py للتأكد بس)
_LEAK = {"arr_time", "air_time", "arr_delay", "is_delayed", "time_hour", "tailnum", "year"}
_BASE_NEEDED = ["month", "day", "sched_dep_time", "sched_arr_time", "distance",
                "origin", "dest", "visib", "precip", "wind_speed"]


def _hhmm_to_min(s):
    """517 -> 317 دقيقة (5*60+17). نفس الدالة للإقلاع والوصول."""
    s = s.astype(float)
    return (s // 100) * 60 + (s % 100)


def _part_of_day(hour):
    """فجر / صباح / ظهر / مساء / ليل."""
    bins = [-1, 3, 6, 11, 16, 20, 24]
    labels = ["night", "dawn", "morning", "noon", "evening", "night2"]
    out = pd.cut(hour, bins=bins, labels=labels).astype(object)
    return out.replace({"night2": "night"})  # 21-23 و 0-3 = ليل


def add_features(df):
    """بترجع نسخة من df فيها الأعمدة الجديدة. مش بتعدل الأصل ومش بتستخدم LEAK_COLS."""
    missing = [c for c in _BASE_NEEDED if c not in df.columns]
    if missing:
        raise ValueError(f"أعمدة ناقصة: {missing} (استخدم الداتا من common.py)")

    out = df.copy()

    # --- الوقت
    sched_dep_min = _hhmm_to_min(out["sched_dep_time"])
    sched_arr_min = _hhmm_to_min(out["sched_arr_time"])
    out["dep_hour"] = (out["sched_dep_time"] // 100).clip(0, 23).astype(int)

    # اليوم في الأسبوع (الداتا كلها سنة 2013، فمش محتاجين عمود year)
    date = pd.to_datetime(dict(year=2013, month=out["month"], day=out["day"]))
    out["day_of_week"] = date.dt.dayofweek            # 0=الاثنين ... 6=الأحد
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["part_of_day"] = _part_of_day(out["dep_hour"])
    out["is_holiday_season"] = out["month"].isin([11, 12, 1, 7, 8]).astype(int)

    # --- المسار
    out["route"] = out["origin"].astype(str) + "_" + out["dest"].astype(str)

    # --- المدة المجدولة (بالدقايق) مع تعديل منتصف الليل
    dur = sched_arr_min - sched_dep_min
    out["sched_duration"] = np.where(dur < 0, dur + 1440, dur)

    # --- الطقس السيئ (NaN في الطقس = مش سيئ، الـ imputer هيتعامل مع الباقي)
    out["bad_weather"] = ((out["visib"] < 3) | (out["precip"] > 0) |
                          (out["wind_speed"] > 20)).astype(int)

    # --- سرعة تقريبية (ميل/دقيقة)
    out["speed_proxy"] = out["distance"] / out["sched_duration"].replace(0, np.nan)

    assert not (set(NEW_FEATURES) & _LEAK), "feature جديدة بتتعارض مع LEAK_COLS"
    return out


# ---------------------------------------------------------------- Encoders (fit على train بس)
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """بيستبدل كل قيمة بنسبة ظهورها في الـ train. القيم الجديدة = 0.
    استخدمه جوه Pipeline/ColumnTransformer عشان الـ fit يبقى على train fold بس."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in X.columns}
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        return np.column_stack([X[c].map(self.maps_[c]).fillna(0).astype(float)
                                for c in self.columns_])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.columns_])


class SmoothedTargetEncoder(BaseEstimator, TransformerMixin):
    """Target encoding بحذر: متوسط التارجت لكل قيمة مع smoothing ناحية المتوسط العام.
    لازم y في fit. استخدمه جوه Pipeline (الـ CV بيعمل fit على train fold بس)."""

    def __init__(self, smoothing=20):
        self.smoothing = smoothing

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = pd.Series(np.asarray(y), index=X.index)
        self.columns_ = list(X.columns)
        self.prior_ = float(y.mean())
        self.maps_ = {}
        for c in self.columns_:
            g = y.groupby(X[c]).agg(["mean", "count"])
            w = g["count"] / (g["count"] + self.smoothing)
            self.maps_[c] = (w * g["mean"] + (1 - w) * self.prior_).to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        return np.column_stack([X[c].map(self.maps_[c]).fillna(self.prior_).astype(float)
                                for c in self.columns_])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_te" for c in self.columns_])


# ---------------------------------------------------------------- تسليم القائمة النهائية
def save_final_features(num, cat, path="final_features.json", extra=None):
    """بتحفظ القائمة النهائية للأعضاء 4 و5 و6."""
    payload = {"num_features": list(num), "cat_features": list(cat), "all": list(num) + list(cat)}
    if extra:
        payload.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload
