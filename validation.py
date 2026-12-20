"""validation.py - حارس الجودة (العضو 9).

أي داتا (فورم يدوي أو CSV) لازم تعدّي هنا قبل ما توصل للموديل.

    df_clean, warnings, errors = validate_and_prepare(df)

- errors   : مشاكل لازم تمنع التوقع (قيم غلط / ملف فاضي ...). التطبيق بيعرضها بـ st.error.
- warnings : مشاكل ممكن نكمل معاها (عمود ناقص، Missing، فئة جديدة، قيم متطرفة). بتتعرض بـ st.warning.
- الدالة **مبترميش Exception أبدًا**: أي خطأ غير متوقع بيتحوّل لرسالة مفهومة (مفيش stack trace للمستخدم).

وفيه كمان `read_csv_safely(source)` لقراءة الـ CSV (ملف فاضي / مش CSV / encoding غلط).
Usage من الـ terminal:  python validation.py data/sample_inputs/invalid.csv
"""
from __future__ import annotations

import functools
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import CAT_FEATURES, FEATURES, LEAK_COLS, NUM_FEATURES

# ----------------------------------------------------------------------------------------------
# القواعد
# ----------------------------------------------------------------------------------------------
# (min, max, min_inclusive)  None = من غير حد.  خارج الحدود دي = error.
HARD_RANGES = {
    "month": (1, 12, True),
    "day": (1, 31, True),
    "hour": (0, 23, True),
    "sched_dep_time": (0, 2359, True),
    "sched_arr_time": (0, 2359, True),
    "distance": (0, None, False),        # لازم > 0
    "humid": (0, 100, True),
    "precip": (0, None, True),
    "visib": (0, None, True),
    "wind_speed": (0, None, True),
    "wind_gust": (0, None, True),
    "plane_age": (0, None, True),
    "seats": (0, None, False),           # لازم > 0
    "engines": (0, None, False),         # لازم > 0
}
INTEGER_COLS = ["month", "day", "hour"]
HHMM_COLS = ["sched_dep_time", "sched_arr_time"]

# (min, max) خارجهم = warning فقط (قيمة ممكنة لكن مشكوك فيها).
SOFT_RANGES = {
    "dep_delay": (-120, 1000),
    "distance": (None, 5500),
    "temp": (-40, 120),          # فهرنهايت (زي الداتا الأصلية)
    "dewp": (-60, 100),
    "wind_speed": (None, 100),
    "wind_gust": (None, 120),
    "pressure": (900, 1100),
    "plane_age": (None, 60),
    "seats": (None, 600),
    "engines": (None, 4),
}
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?"}
MAX_UPLOAD_MB = 50


# ----------------------------------------------------------------------------------------------
# مساعدات
# ----------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def default_known_categories() -> dict:
    """الفئات اللي الموديل شافها (من الداتا نفسها). بتتحسب مرة واحدة."""
    from common import load_supervised

    df = load_supervised()
    return {c: set(df[c].dropna().astype(str).unique()) for c in CAT_FEATURES}


def _fmt_rows(rows, limit=5) -> str:
    rows = [int(r) for r in rows]
    s = ", ".join(map(str, rows[:limit]))
    return s + (f" ... (+{len(rows) - limit} more)" if len(rows) > limit else "")


def _fmt_vals(vals, limit=3) -> str:
    vals = list(vals)
    s = ", ".join(repr(v) for v in vals[:limit])
    return s + (" ..." if len(vals) > limit else "")


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64" if c in NUM_FEATURES else "object") for c in FEATURES})


def _clean_col_name(c) -> str:
    return str(c).replace("\ufeff", "").strip().lower().replace(" ", "_")


# ----------------------------------------------------------------------------------------------
# قراءة الـ CSV بأمان
# ----------------------------------------------------------------------------------------------
def read_csv_safely(source, max_mb: int = MAX_UPLOAD_MB):
    """بترجّع (df, errors). source = مسار | bytes | file-like (زي st.file_uploader)."""
    try:
        if isinstance(source, (str, Path)):
            p = Path(source)
            if not p.exists():
                return None, [f"File not found: {p.name}"]
            raw = p.read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            raw = bytes(source)
        elif hasattr(source, "getvalue"):
            raw = source.getvalue()
        elif hasattr(source, "read"):
            raw = source.read()
        else:
            return None, ["Unsupported input: please upload a CSV file."]
        if isinstance(raw, str):
            raw = raw.encode("utf-8")

        if len(raw) == 0 or not raw.strip():
            return None, ["The file is empty. Upload a CSV with a header row and at least one flight."]
        if len(raw) > max_mb * 1024 * 1024:
            return None, [f"The file is larger than {max_mb} MB. Please upload a smaller file."]
        head = raw[:8192]
        if raw[:4] in (b"PK\x03\x04", b"%PDF", b"\x89PNG", b"\xd0\xcf\x11\xe0") or raw[:3] == b"\xff\xd8\xff" or b"\x00" in head:
            return None, ["This does not look like a CSV text file (it looks like Excel/PDF/image/binary). "
                          "Export it as CSV (UTF-8) and upload again."]
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return None, ["The file encoding is not UTF-8, so it cannot be read safely. "
                          "Re-save it as 'CSV UTF-8' and upload again."]

        first_line = text.splitlines()[0] if text.splitlines() else ""
        sep = ";" if (";" in first_line and "," not in first_line) else ("\t" if ("\t" in first_line and "," not in first_line) else ",")
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep)
        except pd.errors.EmptyDataError:
            return None, ["The file has no data. Upload a CSV with a header row and at least one flight."]
        except (pd.errors.ParserError, ValueError):
            return None, ["The file is not a valid CSV (rows have inconsistent columns). Check separators and quotes."]
        return df, []
    except Exception as e:  # آخر حماية: مفيش stack trace للمستخدم
        return None, [f"Could not read the file ({type(e).__name__}). Please check that it is a valid CSV."]


# ----------------------------------------------------------------------------------------------
# الدالة الرئيسية
# ----------------------------------------------------------------------------------------------
def validate_and_prepare(df, known_categories: dict | None = None, row_offset: int = 2):
    """بتفحص وتجهّز الداتا للـ pipeline.

    row_offset: رقم السطر في الرسائل = index + row_offset (2 = لأن السطر 1 هو الـ header في ملف الـ CSV).
    Returns: (df_clean[FEATURES], warnings: list[str], errors: list[str])
    """
    warnings: list[str] = []
    errors: list[str] = []
    try:
        return _validate(df, known_categories, row_offset, warnings, errors)
    except Exception as e:  # noqa: BLE001
        errors.append(f"Unexpected problem while checking the data ({type(e).__name__}). "
                      "Please check the file format and try again.")
        return _empty_frame(), warnings, errors


def _validate(df, known_categories, row_offset, warnings, errors):
    # ---- 0) نوع المدخل + ملف فاضي ----
    if df is None:
        return _empty_frame(), warnings, ["No data was provided."]
    if not isinstance(df, pd.DataFrame):
        try:
            df = pd.DataFrame(df)
        except Exception:  # noqa: BLE001
            return _empty_frame(), warnings, ["The input could not be converted to a table."]
    if df.shape[1] == 0 or df.shape[0] == 0:
        return _empty_frame(), warnings, ["The input has no rows. Provide at least one flight."]

    df = df.copy().reset_index(drop=True)

    # ---- 1) أسماء الأعمدة ----
    df.columns = [_clean_col_name(c) for c in df.columns]
    if df.columns.duplicated().any():
        dups = sorted(set(df.columns[df.columns.duplicated()]))
        warnings.append(f"Duplicate column names {dups}: only the first of each was used.")
        df = df.loc[:, ~df.columns.duplicated()]

    present = [c for c in FEATURES if c in df.columns]
    if not present:
        return _empty_frame(), warnings, [
            "None of the expected columns were found, so this does not look like a flights file. "
            f"Expected columns: {', '.join(FEATURES)}."]

    # ---- 2) أعمدة زيادة / ممنوعة (leakage) / ناقصة ----
    leak = [c for c in df.columns if c in LEAK_COLS]
    if leak:
        warnings.append(f"Columns {leak} are only known AFTER arrival (leakage) and were ignored.")
    extra = [c for c in df.columns if c not in FEATURES and c not in LEAK_COLS]
    if extra:
        warnings.append(f"Unknown columns {extra} were ignored.")
    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        warnings.append(f"Missing columns {missing_cols} were added as empty and will be imputed by the model pipeline.")

    # ---- 3) ترتيب الأعمدة ----
    if present != [c for c in df.columns if c in FEATURES]:
        warnings.append("Columns were in a different order and have been re-ordered.")
    df = df.reindex(columns=FEATURES)

    # ---- 4) الأعمدة الرقمية ----
    for c in NUM_FEATURES:
        if c in missing_cols:
            df[c] = np.nan
            continue
        s = df[c]
        if s.dtype == object or str(s.dtype).startswith("str"):
            s = s.astype("object").map(lambda v: np.nan if (isinstance(v, str) and v.strip().lower() in MISSING_TOKENS)
                                       else (v.strip() if isinstance(v, str) else v))
        num = pd.to_numeric(s, errors="coerce")
        bad = s.notna() & num.isna()
        if bad.any():
            errors.append(f"Column '{c}': non-numeric value {_fmt_vals(s[bad].astype(str).unique())} "
                          f"at row(s) {_fmt_rows(df.index[bad] + row_offset)}. It must be a number.")
        inf = np.isinf(num.astype(float))
        if inf.any():
            errors.append(f"Column '{c}': infinite value at row(s) {_fmt_rows(df.index[inf] + row_offset)}.")
            num = num.mask(inf)
        df[c] = num.astype("float64")

    # القيم المرفوضة (error)
    for c, (lo, hi, lo_incl) in HARD_RANGES.items():
        v = df[c]
        bad = pd.Series(False, index=df.index)
        rule = []
        if lo is not None:
            bad |= (v < lo) if lo_incl else (v <= lo)
            rule.append(f"{'>=' if lo_incl else '>'} {lo}")
        if hi is not None:
            bad |= v > hi
            rule.append(f"<= {hi}")
        if bad.any():
            ex = [f"{x:g}" for x in v[bad].unique()[:3]]
            errors.append(f"Column '{c}': {int(bad.sum())} invalid value(s) (e.g. {', '.join(ex)}) at row(s) "
                          f"{_fmt_rows(df.index[bad] + row_offset)}. Must be {' and '.join(rule)}.")
    for c in INTEGER_COLS:
        v = df[c]
        bad = v.notna() & (v != v.round())
        if bad.any():
            errors.append(f"Column '{c}': must be a whole number, got {_fmt_vals(v[bad].unique())} "
                          f"at row(s) {_fmt_rows(df.index[bad] + row_offset)}.")
    for c in HHMM_COLS:
        v = df[c]
        bad = v.notna() & (v >= 0) & (v <= 2359) & ((v % 100) >= 60)
        if bad.any():
            errors.append(f"Column '{c}': minutes must be < 60 in HHMM format (e.g. 1530), got {_fmt_vals(v[bad].unique())} "
                          f"at row(s) {_fmt_rows(df.index[bad] + row_offset)}.")

    # القيم المتطرفة (warning)
    for c, (lo, hi) in SOFT_RANGES.items():
        v = df[c]
        out = pd.Series(False, index=df.index)
        if lo is not None:
            out |= v < lo
        if hi is not None:
            out |= v > hi
        # ما نكررش لو القيمة اترفضت كـ error
        if c in HARD_RANGES:
            hlo, hhi, hincl = HARD_RANGES[c]
            hard = pd.Series(False, index=df.index)
            if hlo is not None:
                hard |= (v < hlo) if hincl else (v <= hlo)
            if hhi is not None:
                hard |= v > hhi
            out &= ~hard
        if out.any():
            warnings.append(f"Column '{c}': {int(out.sum())} extreme value(s) (e.g. {', '.join(f'{x:g}' for x in v[out].unique()[:3])}) "
                            f"at row(s) {_fmt_rows(df.index[out] + row_offset)}. Predictions may be unreliable.")

    # ---- 5) الأعمدة الفئوية ----
    known = known_categories if known_categories is not None else default_known_categories()
    for c in CAT_FEATURES:
        if c in missing_cols:
            df[c] = np.nan
            df[c] = df[c].astype("object")
            continue
        s = df[c].astype("object").map(lambda v: np.nan if (v is None or (isinstance(v, float) and np.isnan(v))
                                                            or (isinstance(v, str) and v.strip().lower() in MISSING_TOKENS))
                                       else str(v).strip())
        if c in ("carrier", "origin", "dest"):
            s = s.map(lambda v: v.upper() if isinstance(v, str) else v)
        elif c in known:
            canon = {k.casefold(): k for k in known[c]}
            s = s.map(lambda v: canon.get(v.casefold(), v) if isinstance(v, str) else v)
        df[c] = s.astype("object")
        if c in known:
            unseen = df[c].notna() & ~df[c].isin(known[c])
            if unseen.any():
                warnings.append(f"Column '{c}': unseen category {_fmt_vals(df[c][unseen].unique())} in {int(unseen.sum())} row(s) "
                                f"({_fmt_rows(df.index[unseen] + row_offset)}). The encoder will ignore it; the prediction is still "
                                "produced but is less reliable.")

    same = df["origin"].notna() & (df["origin"] == df["dest"])
    if same.any():
        warnings.append(f"origin equals dest at row(s) {_fmt_rows(df.index[same] + row_offset)} - please double check.")

    # ---- 6) Missing ----
    miss = df[FEATURES].isna().sum()
    miss = miss[miss > 0]
    if len(miss):
        top = ", ".join(f"{k} ({v})" for k, v in miss.sort_values(ascending=False).head(5).items())
        warnings.append(f"{int(miss.sum())} missing values will be imputed by the pipeline. Most affected: {top}.")
    if df["dep_delay"].isna().any() and "dep_delay" not in missing_cols:
        warnings.append("dep_delay is the strongest predictor; rows without it get a less reliable prediction.")

    df_clean = df[FEATURES].copy()
    for c in CAT_FEATURES:
        df_clean[c] = df_clean[c].astype("object")
    return df_clean, warnings, errors


# ----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python validation.py <file.csv>")
        sys.exit(1)
    raw, errs = read_csv_safely(sys.argv[1])
    ws: list[str] = []
    if raw is not None:
        _, ws, e2 = validate_and_prepare(raw)
        errs += e2
    for w in ws:
        print("WARNING:", w)
    for e in errs:
        print("ERROR:  ", e)
    print("RESULT:", "REJECTED" if errs else "OK")
