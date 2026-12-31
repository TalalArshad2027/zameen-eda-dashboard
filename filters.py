"""
filters.py — Data loading, cleaning, feature engineering, and linked filtering
for the Data Visualization Dashboard Project (Zameen.com Property Data).

Built defensively so another CSV with extra columns can be dropped into data/
without rewriting the dashboard logic.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Project paths (resolved relative to this file so running from any folder works)
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Default dataset name; falls back to the first CSV found in data/ if absent
PREFERRED_DATASET = "Property.csv"

# Cleaning / outlier thresholds matching analysis.ipynb
MIN_SALE_PRICE = 100_000
MIN_RENT_PRICE = 1_000
MAX_REASONABLE_ROOMS = 20
HIGH_AREA_OUTLIER_MARLA = 500.0
TINY_AREA_OUTLIER_MARLA = 0.5
HIGH_RENT_OUTLIER_PKR = 1_000_000


def find_dataset_path(data_dir: Path = DATA_DIR, preferred: str = PREFERRED_DATASET) -> Path:
    """Locate the dataset CSV inside data/ without hardcoding a machine-specific path."""
    preferred_path = data_dir / preferred
    if preferred_path.is_file():
        return preferred_path

    csv_files = sorted(data_dir.glob("*.csv"))
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError(
        f"No CSV dataset found in '{data_dir}'. Place '{preferred}' (or another .csv) inside data/."
    )


def detect_delimiter(path: Path) -> str:
    """Detect CSV delimiter (';', ',', '\\t', '|') so fast C-engine read_csv works on any drop-in dataset."""
    candidates = [";", ",", "\t", "|"]
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            sample = f.read(8192)
    except OSError:
        return ","

    first_line = next((ln for ln in sample.splitlines() if ln.strip()), "")
    if first_line:
        counts = {sep: first_line.count(sep) for sep in candidates}
        best_sep = max(counts, key=counts.get)
        if counts[best_sep] > 0:
            return best_sep

    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(candidates)).delimiter
    except csv.Error:
        return ","


def _strip_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim leading/trailing whitespace from text columns without turning NaNs into 'nan'."""
    out = df.copy()
    text_cols = out.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        mask = out[col].notna()
        out.loc[mask, col] = out.loc[mask, col].astype(str).str.strip()
    return out


def parse_area_to_marla(series: pd.Series) -> pd.Series:
    """Convert 'X Marla' / 'Y Kanal' strings (including commas) into Marla (1 Kanal = 20 Marla)."""
    extracted = series.astype(str).str.lower().str.extract(
        r"^\s*([\d,]+(?:\.\d+)?)\s*(marla|kanal)\s*$",
        expand=True,
    )
    numeric_val = pd.to_numeric(extracted[0].str.replace(",", "", regex=False), errors="coerce")
    multiplier = extracted[1].map({"marla": 1.0, "kanal": 20.0})
    return numeric_val * multiplier


def detect_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Detect key semantic columns dynamically so the app adapts gracefully
    if a different dataset or extra columns are dropped into data/.
    """
    cols = set(df.columns)

    # Date column
    date_col: Optional[str] = "date_added" if "date_added" in cols else None
    if date_col is None:
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                date_col = col
                break

    # Primary category (dropdown)
    if "purpose" in cols:
        category_col: Optional[str] = "purpose"
    else:
        cat_candidates = [
            c for c in df.select_dtypes(include=["object", "string", "category"]).columns
            if 2 <= df[c].nunique(dropna=True) <= 20
        ]
        category_col = cat_candidates[0] if cat_candidates else None

    # Primary multi-select column
    if "city" in cols:
        multiselect_col: Optional[str] = "city"
    else:
        ms_candidates = [
            c for c in df.select_dtypes(include=["object", "string", "category"]).columns
            if c != category_col and 2 <= df[c].nunique(dropna=True) <= 50
        ]
        multiselect_col = ms_candidates[0] if ms_candidates else None

    # Optional secondary multi-select (property_type)
    secondary_multiselect_col: Optional[str] = (
        "property_type" if "property_type" in cols and "property_type" != multiselect_col else None
    )

    # Primary numerical column (slider)
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    exclude_ids = {"property_id", "location_id"}
    meaningful_num_cols = [c for c in num_cols if c not in exclude_ids]
    numeric_col: Optional[str] = (
        "price" if "price" in meaningful_num_cols
        else (meaningful_num_cols[0] if meaningful_num_cols else None)
    )

    # Searchable text columns (automatically includes extra text columns)
    preferred_search = [
        c for c in ["location", "agency", "agent", "property_type", "city", "province_name"]
        if c in cols
    ]
    extra_text = [
        c for c in df.select_dtypes(include=["object", "string", "category"]).columns
        if c not in preferred_search and c not in {"page_url", "area", "year_month"}
    ]
    search_cols = preferred_search + extra_text

    return {
        "date_col": date_col,
        "category_col": category_col,
        "multiselect_col": multiselect_col,
        "secondary_multiselect_col": secondary_multiselect_col,
        "numeric_col": numeric_col,
        "numeric_cols": meaningful_num_cols,
        "search_cols": search_cols,
        "all_columns": list(df.columns),
    }


def load_and_clean_data(csv_path: Optional[Path | str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load CSV data, clean & engineer features, and return (cleaned_df, cleaning_log_df).

    Outlier rows (>500 Marla, <0.5 Marla, very high Rent prices) are kept with
    boolean flags rather than silently deleted, so users can inspect or exclude them.
    """
    path = Path(csv_path) if csv_path is not None else find_dataset_path()
    sep = detect_delimiter(path)
    try:
        raw_df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        raw_df = pd.read_csv(path, sep=sep, encoding="latin-1", low_memory=False)

    df = _strip_text_columns(raw_df)

    log_rows: List[Dict[str, Any]] = [
        {"Step": "Raw rows loaded", "Affected": len(raw_df), "Rows After": len(df), "Note": f"{path.name} (sep='{sep}')"}
    ]

    # 1. Impute missing agency/agent labels if present (logged explicitly as pre-dedup)
    for col in ("agency", "agent"):
        if col in df.columns:
            missing_count = int(df[col].isna().sum())
            if missing_count > 0:
                df[col] = df[col].fillna("Unknown")
            log_rows.append(
                {
                    "Step": f"Missing '{col}' filled with 'Unknown'",
                    "Affected": missing_count,
                    "Rows After": len(df),
                    "Note": "Pre-deduplication count",
                }
            )

    # 2. Drop logical duplicates (ignore ID and URL columns if present)
    id_cols = {"property_id", "page_url"}
    dedup_subset = [c for c in df.columns if c not in id_cols]
    before_dedup = len(df)
    if dedup_subset:
        df = df.drop_duplicates(subset=dedup_subset, keep="first").reset_index(drop=True)
    else:
        df = df.drop_duplicates().reset_index(drop=True)
    log_rows.append(
        {
            "Step": "Logical duplicates dropped",
            "Affected": before_dedup - len(df),
            "Rows After": len(df),
            "Note": "Subset excludes property_id/page_url",
        }
    )

    # 3. Parse date column ('date_added' if present; otherwise first column containing 'date')
    date_candidates = ["date_added"] if "date_added" in df.columns else [c for c in df.columns if "date" in c.lower()]
    for dcol in date_candidates[:1]:
        parsed = pd.to_datetime(df[dcol], errors="coerce")
        if parsed.notna().sum() > 0:
            invalid_dates = int(parsed.isna().sum())
            df[dcol] = parsed
            df["year_month"] = df[dcol].dt.to_period("M").astype(str)
            df["year"] = df[dcol].dt.year
            df["month"] = df[dcol].dt.month
            log_rows.append(
                {
                    "Step": f"Parsed '{dcol}' to datetime",
                    "Affected": invalid_dates,
                    "Rows After": len(df),
                    "Note": "Affected = unparseable NaT count",
                }
            )

    # 4. Parse area string into numeric Marla (if 'area' exists and matches Marla/Kanal)
    has_area_marla = False
    if "area" in df.columns:
        area_marla = parse_area_to_marla(df["area"])
        if area_marla.notna().sum() > 0:
            df["area_marla"] = area_marla
            has_area_marla = True
            log_rows.append(
                {
                    "Step": "Parsed 'area' to 'area_marla'",
                    "Affected": int(df["area_marla"].isna().sum()),
                    "Rows After": len(df),
                    "Note": "1 Kanal = 20 Marla; Affected = NaN count",
                }
            )

    # 5. Ensure key numeric columns are numeric
    for ncol in ("price", "baths", "bedrooms", "latitude", "longitude"):
        if ncol in df.columns:
            df[ncol] = pd.to_numeric(df[ncol], errors="coerce")

    # 6. Drop zero / negative price or area rows
    before_zero = len(df)
    valid_mask = pd.Series(True, index=df.index)
    if "price" in df.columns:
        valid_mask &= df["price"].notna() & (df["price"] > 0)
    if has_area_marla:
        valid_mask &= df["area_marla"].notna() & (df["area_marla"] > 0)
    df = df.loc[valid_mask].reset_index(drop=True)
    log_rows.append(
        {
            "Step": "Dropped zero/negative price or area",
            "Affected": before_zero - len(df),
            "Rows After": len(df),
            "Note": "Ensures valid unit pricing",
        }
    )

    # 7. Drop placeholder prices ('For Sale' < 100k, 'For Rent' < 1k)
    if "purpose" in df.columns and "price" in df.columns:
        sale_placeholder = (df["purpose"] == "For Sale") & (df["price"] < MIN_SALE_PRICE)
        rent_placeholder = (df["purpose"] == "For Rent") & (df["price"] < MIN_RENT_PRICE)
        n_sale_ph = int(sale_placeholder.sum())
        n_rent_ph = int(rent_placeholder.sum())
        df = df.loc[~(sale_placeholder | rent_placeholder)].reset_index(drop=True)
        log_rows.append(
            {
                "Step": f"Dropped placeholder Sale prices (<{MIN_SALE_PRICE:,})",
                "Affected": n_sale_ph,
                "Rows After": len(df),
                "Note": "Likely entry placeholders",
            }
        )
        log_rows.append(
            {
                "Step": f"Dropped placeholder Rent prices (<{MIN_RENT_PRICE:,})",
                "Affected": n_rent_ph,
                "Rows After": len(df),
                "Note": "Likely entry placeholders",
            }
        )

    # 8. Clean room counts: explicitly log BOTH 0 values and >20 typos converted to NaN
    for col in ("bedrooms", "baths"):
        if col in df.columns:
            zeros = int((df[col] == 0).sum())
            typos = int((df[col] > MAX_REASONABLE_ROOMS).sum())
            clean_col = f"{col}_clean"
            df[clean_col] = df[col].where((df[col] > 0) & (df[col] <= MAX_REASONABLE_ROOMS), np.nan)
            log_rows.append(
                {
                    "Step": f"'{clean_col}': zeros converted to NaN",
                    "Affected": zeros,
                    "Rows After": len(df),
                    "Note": "Not recorded / plots / missing room entry",
                }
            )
            log_rows.append(
                {
                    "Step": f"'{clean_col}': values >{MAX_REASONABLE_ROOMS} converted to NaN",
                    "Affected": typos,
                    "Rows After": len(df),
                    "Note": "Likely data-entry typos",
                }
            )

    # 9. Feature engineering: price_per_marla & outlier flags (flagged, not dropped)
    if "price" in df.columns and has_area_marla:
        df["price_per_marla"] = df["price"] / df["area_marla"]
        high_area = df["area_marla"] > HIGH_AREA_OUTLIER_MARLA
        tiny_area = df["area_marla"] < TINY_AREA_OUTLIER_MARLA
        df["area_outlier_flag"] = high_area | tiny_area
        log_rows.append(
            {
                "Step": f"Flagged extreme areas (>{HIGH_AREA_OUTLIER_MARLA:g} or <{TINY_AREA_OUTLIER_MARLA:g} Marla)",
                "Affected": int(df["area_outlier_flag"].sum()),
                "Rows After": len(df),
                "Note": f">{HIGH_AREA_OUTLIER_MARLA:g}: {int(high_area.sum())}, <{TINY_AREA_OUTLIER_MARLA:g}: {int(tiny_area.sum())} (kept with flag)",
            }
        )
    else:
        df["area_outlier_flag"] = False

    if "purpose" in df.columns and "price" in df.columns:
        df["rent_price_outlier_flag"] = (df["purpose"] == "For Rent") & (df["price"] > HIGH_RENT_OUTLIER_PKR)
        log_rows.append(
            {
                "Step": f"Flagged extreme Rent prices (>{HIGH_RENT_OUTLIER_PKR:,} PKR)",
                "Affected": int(df["rent_price_outlier_flag"].sum()),
                "Rows After": len(df),
                "Note": "Possible miscategorized Sale listings (kept with flag)",
            }
        )
    else:
        df["rent_price_outlier_flag"] = False

    df["any_outlier_flag"] = df["area_outlier_flag"] | df["rent_price_outlier_flag"]

    return df, pd.DataFrame(log_rows)


def get_filter_bounds(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compute default bounds and dropdown/multi-select options for all dashboard filters."""
    schema = schema or detect_schema(df)

    date_col = schema["date_col"]
    if date_col and date_col in df.columns and df[date_col].notna().any():
        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date()
    else:
        min_date, max_date = None, None

    cat_col = schema["category_col"]
    if cat_col and cat_col in df.columns:
        categories = ["All"] + sorted(df[cat_col].dropna().astype(str).unique().tolist())
    else:
        categories = ["All"]

    num_col = schema["numeric_col"]
    if num_col and num_col in df.columns and df[num_col].notna().any():
        num_min = float(np.floor(df[num_col].min()))
        num_max = float(np.ceil(df[num_col].max()))
    else:
        num_min, num_max = 0.0, 0.0

    ms_col = schema["multiselect_col"]
    ms_options = sorted(df[ms_col].dropna().astype(str).unique().tolist()) if ms_col and ms_col in df.columns else []

    sec_ms_col = schema["secondary_multiselect_col"]
    sec_ms_options = (
        sorted(df[sec_ms_col].dropna().astype(str).unique().tolist())
        if sec_ms_col and sec_ms_col in df.columns
        else []
    )

    return {
        "date_range": (min_date, max_date),
        "category_options": categories,
        "numeric_col": num_col,
        "numeric_bounds": (num_min, num_max),
        "multiselect_options": ms_options,
        "secondary_multiselect_options": sec_ms_options,
    }


def get_default_filters(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return default filter state used on initial load and when Reset Filters is clicked."""
    bounds = get_filter_bounds(df, schema)
    return {
        "date_range": bounds["date_range"],         # 1. Date / Time Range
        "category": "All",                          # 2. Category Dropdown
        "numeric_range": bounds["numeric_bounds"],  # 3. Numerical Range Slider
        "numeric_col": bounds["numeric_col"],
        "selected_multi": [],                       # 4. Multi-Select (empty = All)
        "selected_secondary": [],                   #    Optional 2nd Multi-Select
        "search_text": "",                          # 5. Search / Text Filter
        "exclude_outliers": False,                  #    Optional outlier-exclusion toggle
    }


def apply_filters(
    df: pd.DataFrame,
    filter_state: Dict[str, Any],
    schema: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Apply all dashboard filters together and return ONE filtered DataFrame
    so every KPI card and chart updates simultaneously.
    """
    schema = schema or detect_schema(df)
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    # 1. Date / Time Range (resolution-agnostic upper bound includes the full end day)
    date_col = schema["date_col"]
    date_range = filter_state.get("date_range")
    if date_col and date_col in df.columns and date_range and len(date_range) == 2:
        start_d, end_d = date_range
        if start_d is not None and end_d is not None:
            start_ts = pd.Timestamp(start_d)
            end_exclusive = pd.Timestamp(end_d) + pd.Timedelta(days=1)
            mask &= df[date_col].notna() & (df[date_col] >= start_ts) & (df[date_col] < end_exclusive)

    # 2. Category Dropdown ('All' keeps everything)
    cat_col = schema["category_col"]
    category = filter_state.get("category", "All")
    if cat_col and cat_col in df.columns and category not in (None, "", "All"):
        mask &= df[cat_col].astype(str) == str(category)

    # 3. Numerical Range Slider
    num_col = filter_state.get("numeric_col") or schema["numeric_col"]
    num_range = filter_state.get("numeric_range")
    if num_col and num_col in df.columns and isinstance(num_range, (tuple, list)) and len(num_range) == 2:
        low_v, high_v = float(num_range[0]), float(num_range[1])
        mask &= df[num_col].notna() & (df[num_col] >= low_v) & (df[num_col] <= high_v)

    # 4. Multi-Select (primary: city; empty = All)
    ms_col = schema["multiselect_col"]
    selected_multi = filter_state.get("selected_multi") or []
    if ms_col and ms_col in df.columns and len(selected_multi) > 0:
        mask &= df[ms_col].astype(str).isin([str(v) for v in selected_multi])

    # Optional secondary multi-select (property_type)
    sec_ms_col = schema["secondary_multiselect_col"]
    selected_sec = filter_state.get("selected_secondary") or []
    if sec_ms_col and sec_ms_col in df.columns and len(selected_sec) > 0:
        mask &= df[sec_ms_col].astype(str).isin([str(v) for v in selected_sec])

    # 5. Search / Text Filter (case-insensitive multi-word match across text columns)
    search_text = str(filter_state.get("search_text") or "").strip()
    search_cols = [c for c in schema["search_cols"] if c in df.columns]
    if search_text and search_cols:
        terms = [t for t in search_text.lower().split() if t]
        for term in terms:
            term_match = pd.Series(False, index=df.index)
            for col in search_cols:
                term_match |= df[col].astype(str).str.lower().str.contains(term, regex=False, na=False)
            mask &= term_match

    if filter_state.get('exclude_outliers') and 'any_outlier_flag' in df.columns:
        mask &= ~df['any_outlier_flag'].fillna(False).astype(bool)

    return df.loc[mask].copy()


def reset_filter_state_in_session(session_state: Any, default_widget_values: Dict[str, Any]) -> None:
    for key, val in default_widget_values.items():
        if key.startswith('f_num_range_') and key not in session_state:
            continue
        session_state[key] = val.copy() if isinstance(val, (list, dict, set)) else val


def _safe_float(val: Any) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    fval = float(val)
    return fval if np.isfinite(fval) else None


def compute_kpis(df: pd.DataFrame, numeric_col: str = 'price') -> Dict[str, Any]:
    kpis: Dict[str, Any] = {'total_records': int(len(df)), 'avg_price': None, 'median_price': None, 'min_price': None, 'max_price': None, 'top_city': 'N/A', 'top_city_count': 0, 'avg_area_marla': None, 'median_ppm': None}
    if df.empty:
        return kpis
    if numeric_col in df.columns:
        s = pd.to_numeric(df[numeric_col], errors='coerce').dropna()
        if not s.empty:
            kpis.update(avg_price=_safe_float(s.mean()), median_price=_safe_float(s.median()), min_price=_safe_float(s.min()), max_price=_safe_float(s.max()))
    city_col = next((c for c in ('city', 'location') if c in df.columns), None)
    if city_col:
        cc = df[city_col].dropna().astype(str).str.strip()
        cc = cc[cc.ne('')]
        if not cc.empty:
            vc = cc.value_counts()
            kpis.update(top_city=str(vc.index[0]), top_city_count=int(vc.iloc[0]))
    area_col = next((c for c in ('area_marla', 'area_in_marla', 'Area_in_Marla') if c in df.columns), None)
    if area_col:
        a = pd.to_numeric(df[area_col], errors='coerce').dropna()
        if not a.empty:
            kpis['avg_area_marla'] = _safe_float(a.mean())
    if 'price_per_marla' in df.columns:
        ppm = pd.to_numeric(df['price_per_marla'], errors='coerce').dropna()
        if not ppm.empty:
            kpis['median_ppm'] = _safe_float(ppm.median())
    return kpis
