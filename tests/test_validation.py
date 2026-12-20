"""pytest tests/ -q   (من فولدر المشروع)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import CAT_FEATURES, FEATURES, NUM_FEATURES  # noqa: E402
from validation import read_csv_safely, validate_and_prepare  # noqa: E402

KNOWN = {"carrier": {"AA", "UA", "DL"}, "origin": {"JFK", "LGA", "EWR"}, "dest": {"LAX", "ORD", "MIA"},
         "plane_type": {"Fixed wing multi engine"}}


def good(n=3):
    return pd.DataFrame({
        "carrier": ["AA", "UA", "DL"][:n], "origin": ["JFK", "LGA", "EWR"][:n], "dest": ["LAX", "ORD", "MIA"][:n],
        "plane_type": ["Fixed wing multi engine"] * n, "month": [1, 6, 12][:n], "day": [1, 15, 31][:n],
        "sched_dep_time": [515, 1730, 2359][:n], "dep_delay": [2.0, -3.0, 40.0][:n], "sched_arr_time": [830, 2050, 700][:n],
        "distance": [2475, 733, 1089][:n], "hour": [5, 17, 23][:n], "temp": [40.0, 70.0, 30.0][:n],
        "dewp": [30.0, 60.0, 20.0][:n], "humid": [60.0, 70.0, 50.0][:n], "wind_speed": [5.0, 8.0, 10.0][:n],
        "wind_gust": [10.0, 12.0, 20.0][:n], "precip": [0.0] * n, "pressure": [1015.0, 1010.0, 1020.0][:n],
        "visib": [10.0] * n, "plane_age": [10.0, 5.0, 20.0][:n], "seats": [150, 180, 200][:n], "engines": [2] * n})[FEATURES]


def run(df, **kw):
    return validate_and_prepare(df, known_categories=KNOWN, **kw)


def test_valid_has_no_messages():
    d, w, e = run(good())
    assert w == [] and e == []
    assert list(d.columns) == FEATURES


def test_missing_column_added_with_warning():
    d, w, e = run(good().drop(columns=["wind_gust"]))
    assert e == [] and "wind_gust" in d.columns and d["wind_gust"].isna().all()
    assert any("Missing columns" in x for x in w)


def test_shuffled_columns_reordered():
    g = good()
    d, w, e = run(g[list(reversed(g.columns))])
    assert e == [] and list(d.columns) == FEATURES


def test_missing_values_message():
    g = good()
    g.loc[0, "temp"] = np.nan
    g.loc[1, "carrier"] = None
    _, w, e = run(g)
    assert e == [] and any("missing values will be imputed" in x for x in w)


def test_unknown_category_warning_only():
    g = good()
    g.loc[0, "carrier"] = "ZZ"
    _, w, e = run(g)
    assert e == [] and any("unseen category" in x and "ZZ" in x for x in w)


@pytest.mark.parametrize("col,val", [("distance", -100), ("hour", 24), ("month", 13), ("month", 0), ("humid", 150),
                                      ("sched_dep_time", 1275)])
def test_invalid_values_are_errors(col, val):
    g = good()
    g[col] = g[col].astype(float)
    g.loc[1, col] = val
    _, _, e = run(g)
    assert any(f"'{col}'" in x and "row" in x for x in e)


def test_text_in_numeric_column():
    g = good().astype(object)
    g.loc[2, "distance"] = "far"
    _, _, e = run(g)
    assert any("'distance'" in x and "non-numeric" in x for x in e)


def test_extreme_is_warning():
    g = good()
    g.loc[0, "dep_delay"] = 1301
    _, w, e = run(g)
    assert e == [] and any("dep_delay" in x and "extreme" in x for x in w)


def test_leak_columns_ignored():
    g = good()
    g["arr_delay"] = [5, 6, 7]
    d, w, e = run(g)
    assert "arr_delay" not in d.columns and any("leakage" in x for x in w)


def test_empty_and_garbage_inputs_never_raise():
    for bad in [None, pd.DataFrame(), pd.DataFrame({"a": []}), pd.DataFrame({"foo": [1, 2]}), 5, "text"]:
        d, w, e = run(bad)
        assert e, f"expected an error for {bad!r}"


def test_row_numbers_follow_csv_lines():
    g = good()
    g.loc[2, "distance"] = -1
    _, _, e = run(g)               # index 2 -> CSV line 4 (header = line 1)
    assert "4" in e[0]


def test_csv_empty_binary_encoding(tmp_path):
    p = tmp_path / "e.csv"; p.write_bytes(b"")
    assert read_csv_safely(p)[1]
    p.write_bytes(b"PK\x03\x04binary")
    assert "CSV" in read_csv_safely(p)[1][0]
    p.write_bytes("carrier,origin\nشركة,JFK\n".encode("cp1256"))
    assert "encoding" in read_csv_safely(p)[1][0]
    p.write_text("a,b\n1,2,3,4\n5\n\"unclosed", encoding="utf-8")
    df, errs = read_csv_safely(p)
    assert df is not None or errs


def test_no_traceback_in_messages():
    _, w, e = run(pd.DataFrame({"foo": [1]}))
    assert not any("Traceback" in x for x in w + e)
