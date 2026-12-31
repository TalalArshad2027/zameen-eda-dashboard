"""
app.py — Interactive Streamlit Dashboard for the
Exploratory Data Analysis / Data Visualization Dashboard Project.

Run from inside dashboard_project/:
    streamlit run app.py
"""

from __future__ import annotations

import inspect
from typing import Any, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import charts
import filters

# ---------------------------------------------------------------------------
# Page setup (MUST be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Pakistan Property Market Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Unified CSS matching charts.py palette (Navy #1B3A4B, Teal #0B7A75, Amber #D97706)
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(120deg, #1B3A4B 0%, #0B7A75 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.1rem;
    }
    .hero-box h1 {
        color: #FFFFFF;
        font-size: 1.75rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-box p {
        color: #E2E8F0;
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.45;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0B7A75;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        height: 100%;
    }
    .kpi-card.accent { border-top-color: #D97706; }
    .kpi-card.primary { border-top-color: #1B3A4B; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #1B3A4B;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .section-header {
        border-left: 4px solid #0B7A75;
        padding-left: 0.65rem;
        margin: 1.4rem 0 0.6rem 0;
    }
    .section-header h3 {
        margin: 0;
        color: #1B3A4B;
        font-size: 1.18rem;
        font-weight: 700;
    }
    .section-header p {
        margin: 0.1rem 0 0 0;
        color: #64748B;
        font-size: 0.86rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Version-safe Streamlit display helpers (avoids deprecation warnings)
# ---------------------------------------------------------------------------
def _stretch_kw(func: Any) -> dict:
    """Use width='stretch' on newer Streamlit or use_container_width=True on older builds."""
    params = inspect.signature(func).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def render_chart(fig: plt.Figure) -> None:
    """Display a Matplotlib figure responsively and close it immediately to free memory."""
    try:
        st.pyplot(fig, **_stretch_kw(st.pyplot))
    finally:
        plt.close(fig)


def format_metric(val: Optional[float], col_name: str = "price") -> str:
    """Format KPI values cleanly (adds PKR prefix for currency columns)."""
    if val is None or not np.isfinite(val):
        return "N/A"
    is_money = any(tok in col_name.lower() for tok in ("price", "cost", "revenue", "sales", "salary", "profit"))
    prefix = "PKR " if is_money else ""
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 1e9:
        return f"{sign}{prefix}{abs_v / 1e9:.2f}B"
    if abs_v >= 1e6:
        return f"{sign}{prefix}{abs_v / 1e6:.2f}M"
    if abs_v >= 1e3:
        return f"{sign}{prefix}{abs_v / 1e3:.1f}K"
    if abs_v >= 100:
        return f"{sign}{prefix}{abs_v:,.0f}"
    return f"{sign}{prefix}{abs_v:,.2f}".rstrip("0").rstrip(".")


def build_slider_stops(low: float, high: float) -> Optional[List[float]]:
    """Build log-friendly stops when a numeric column spans orders of magnitude (e.g., Rent vs Sale prices)."""
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return [float(low)]
    if low > 0 and high / low >= 50:
        candidates = [
            0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 200, 500,
            1_000, 2_500, 5_000, 10_000, 15_000, 20_000, 25_000, 35_000, 50_000,
            75_000, 100_000, 150_000, 200_000, 300_000, 500_000, 750_000,
            1_000_000, 1_500_000, 2_000_000, 3_000_000, 5_000_000, 7_500_000,
            10_000_000, 12_500_000, 15_000_000, 20_000_000, 25_000_000,
            30_000_000, 40_000_000, 50_000_000, 75_000_000, 100_000_000,
            150_000_000, 200_000_000, 300_000_000, 500_000_000, 1_000_000_000,
            1_500_000_000, 2_000_000_000,
        ]
        mid = [float(x) for x in candidates if low < x < high]
        return sorted({float(low), *mid, float(high)})
    return None


def kpi_card_html(label: str, value: str, sub: str = "", variant: str = "") -> str:
    cls = f"kpi-card {variant}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="section-header"><h3>{title}</h3><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached data loading (runs cleaning pipeline once per session)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning dataset...")
def load_cached_data():
    df_clean, log_df = filters.load_and_clean_data()
    schema_info = filters.detect_schema(df_clean)
    return df_clean, log_df, schema_info


df, cleaning_log, schema = load_cached_data()
bounds = filters.get_filter_bounds(df, schema)
default_filters = filters.get_default_filters(df, schema)

# ---------------------------------------------------------------------------
# Sidebar — ALL 6 linked filters + Reset button
# ---------------------------------------------------------------------------
st.sidebar.markdown("## Interactive Filters")
st.sidebar.caption("Every filter below updates all KPI cards and all 11 charts simultaneously.")

reset_payload = {
    "f_date_range": bounds["date_range"],
    "f_category": "All",
    "f_num_col": bounds["numeric_col"],
    "f_multi": [],
    "f_secondary": [],
    "f_search": "",
    "f_exclude_outliers": False,
}
numeric_col_options = schema["numeric_cols"] or ([bounds["numeric_col"]] if bounds["numeric_col"] else [])
for ncol in numeric_col_options:
    series = pd.to_numeric(df[ncol], errors="coerce").dropna()
    if not series.empty:
        lo, hi = float(np.floor(series.min())), float(np.ceil(series.max()))
        stops = build_slider_stops(lo, hi)
        reset_payload[f"f_num_range_{ncol}"] = (stops[0], stops[-1]) if stops else (lo, hi)

# Filter 6: Reset / Clear Filters button
st.sidebar.button(
    "Reset / Clear All Filters",
    on_click=filters.reset_filter_state_in_session,
    args=(st.session_state, reset_payload),
    **_stretch_kw(st.sidebar.button),
)
st.sidebar.markdown("---")

for key, val in reset_payload.items():
    if not key.startswith('f_num_range_') and key not in st.session_state:
        st.session_state[key] = val

# Filter 1: Date / Time Range
date_col = schema["date_col"]
selected_date_range = bounds["date_range"]
if date_col and bounds["date_range"][0] is not None:
    min_d, max_d = bounds["date_range"]
    picked_dates = st.sidebar.date_input(
        f"1. Date Range ({charts._human_label(date_col)})",
        min_value=min_d,
        max_value=max_d,
        key="f_date_range",
    )
    if isinstance(picked_dates, (tuple, list)) and len(picked_dates) == 2:
        selected_date_range = (picked_dates[0], picked_dates[1])
    elif isinstance(picked_dates, (tuple, list)) and len(picked_dates) == 1:
        selected_date_range = (picked_dates[0], max_d)
        st.sidebar.caption("Select an end date to complete the range.")
    else:
        selected_date_range = (min_d, max_d)

# Filter 2: Category Dropdown
cat_col = schema["category_col"]
selected_category = "All"
if cat_col:
    selected_category = st.sidebar.selectbox(
        f"2. Category ({charts._human_label(cat_col)})",
        options=bounds["category_options"],
        key="f_category",
    )

# Filter 3: Numerical Range Slider
selected_num_col = bounds["numeric_col"]
selected_num_range = bounds["numeric_bounds"]
if numeric_col_options:
    selected_num_col = st.sidebar.selectbox(
        "3. Numeric Filter Column",
        options=numeric_col_options,
        format_func=charts._human_label,
        key="f_num_col",
    )
    col_series = pd.to_numeric(df[selected_num_col], errors="coerce").dropna()
    if not col_series.empty:
        lo_val = float(np.floor(col_series.min()))
        hi_val = float(np.ceil(col_series.max()))
        stops = build_slider_stops(lo_val, hi_val)
        slider_key = f"f_num_range_{selected_num_col}"
        if hi_val <= lo_val:
            selected_num_range = (lo_val, hi_val)
            st.sidebar.caption(f"Constant value: {format_metric(lo_val, selected_num_col)}")
        elif stops is not None:
            selected_num_range = st.sidebar.select_slider(
                f"Range ({charts._human_label(selected_num_col)})",
                options=stops,
                value=(stops[0], stops[-1]),
                format_func=lambda x: format_metric(float(x), selected_num_col),
                key=slider_key,
            )
        else:
            step_val = 1.0 if (hi_val - lo_val) >= 5 else 0.1
            selected_num_range = st.sidebar.slider(
                f"Range ({charts._human_label(selected_num_col)})",
                min_value=lo_val,
                max_value=hi_val,
                value=(lo_val, hi_val),
                step=step_val,
                key=slider_key,
            )

# Filter 4: Multi-Select Filter (primary: city + optional property_type)
ms_col = schema["multiselect_col"]
selected_multi = []
if ms_col and bounds["multiselect_options"]:
    selected_multi = st.sidebar.multiselect(
        f"4. Multi-Select ({charts._human_label(ms_col)})",
        options=bounds["multiselect_options"],
        placeholder=f"All {charts._human_label(ms_col).lower()} values",
        key="f_multi",
    )

sec_ms_col = schema["secondary_multiselect_col"]
selected_secondary = []
if sec_ms_col and bounds["secondary_multiselect_options"]:
    selected_secondary = st.sidebar.multiselect(
        f"Property Type ({charts._human_label(sec_ms_col)})",
        options=bounds["secondary_multiselect_options"],
        placeholder="All property types",
        key="f_secondary",
    )

# Filter 5: Search / Text Filter
search_text = st.sidebar.text_input(
    "5. Keyword Search",
    placeholder="e.g., DHA Phase 6, Bahria, Unknown",
    help="Case-insensitive multi-word search across location, agency, agent, city, and any extra text columns.",
    key="f_search",
)

# Optional data-quality toggle for flagged outliers
has_outlier_flags = "any_outlier_flag" in df.columns and bool(df["any_outlier_flag"].any())
exclude_outliers = False
if has_outlier_flags:
    n_flagged = int(df["any_outlier_flag"].sum())
    exclude_outliers = st.sidebar.checkbox(
        f"Exclude flagged outliers ({n_flagged:,} rows)",
        help="Optionally hides >500 Marla, <0.5 Marla, and >1M PKR Rent entries.",
        key="f_exclude_outliers",
    )

# Apply ALL filters simultaneously into ONE filtered DataFrame
active_filter_state = {
    "date_range": selected_date_range,
    "category": selected_category,
    "numeric_col": selected_num_col,
    "numeric_range": selected_num_range,
    "selected_multi": selected_multi,
    "selected_secondary": selected_secondary,
    "search_text": search_text,
    "exclude_outliers": exclude_outliers,
}
filtered_df = filters.apply_filters(df, active_filter_state, schema)
kpi_metric_col = "price" if "price" in filtered_df.columns else (selected_num_col or "price")
kpis = filters.compute_kpis(filtered_df, numeric_col=kpi_metric_col)

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>Pakistan Real Estate Market — Interactive EDA Dashboard</h1>
        <p>
            Explore cleaned Zameen.com property listings across major cities, property types,
            prices, plot sizes, and listing trends. Use the sidebar filters to slice all KPI cards
            and visualizations simultaneously.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

share_pct = (100.0 * len(filtered_df) / len(df)) if len(df) > 0 else 0.0
st.caption(
    f"Showing **{len(filtered_df):,}** of **{len(df):,}** cleaned listings (**{share_pct:.1f}%**) "
    f"| Columns loaded: **{len(df.columns)}**"
)

if filtered_df.empty:
    st.warning("No listings match the current filter combination. Click **Reset / Clear All Filters** in the sidebar to restore the full dataset.")

# ---------------------------------------------------------------------------
# KPI Cards (Total Records, Averages, Notable Highs & Lows)
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    k1.markdown(kpi_card_html("Total Records", f"{kpis['total_records']:,}", f"{share_pct:.1f}% of cleaned data", "primary"), unsafe_allow_html=True)
with k2:
    k2.markdown(kpi_card_html(f"Average {charts._human_label(kpi_metric_col)}", format_metric(kpis["avg_price"], kpi_metric_col), "Arithmetic mean"), unsafe_allow_html=True)
with k3:
    k3.markdown(kpi_card_html(f"Median {charts._human_label(kpi_metric_col)}", format_metric(kpis["median_price"], kpi_metric_col), "Typical midpoint listing"), unsafe_allow_html=True)
with k4:
    k4.markdown(kpi_card_html("Notable Low (Min)", format_metric(kpis["min_price"], kpi_metric_col), "Lowest matching record", "accent"), unsafe_allow_html=True)
with k5:
    k5.markdown(kpi_card_html("Notable High (Max)", format_metric(kpis["max_price"], kpi_metric_col), "Highest matching record", "accent"), unsafe_allow_html=True)

s1, s2, s3 = st.columns(3)
with s1:
    st.caption(f"**Top Location / City:** {kpis['top_city']} ({kpis['top_city_count']:,} listings)")
with s2:
    area_txt = f"{kpis['avg_area_marla']:.1f} Marla" if kpis["avg_area_marla"] is not None else "N/A"
    st.caption(f"**Average Plot Area:** {area_txt}")
with s3:
    ppm_txt = format_metric(kpis["median_ppm"], "price_per_marla") if kpis["median_ppm"] is not None else "N/A"
    st.caption(f"**Median Price / Marla:** {ppm_txt}")

# ---------------------------------------------------------------------------
# Grouped Visualization Sections (All 10 required charts + Bonus Bubble Chart)
# ---------------------------------------------------------------------------
section_header(
    "Market Composition & Listing Volume",
    "Proportional share (Pie Chart) and category frequency (Count Plot) across the active filter selection.",
)
c1, c2 = st.columns(2)
with c1:
    render_chart(charts.plot_pie_chart(filtered_df, schema))
with c2:
    render_chart(charts.plot_count_plot(filtered_df, schema))

section_header(
    "Listing Trends Over Time",
    "Monthly listing activity (Line Chart) and cumulative growth (Area Chart). Edge drops reflect partial boundary months.",
)
c3, c4 = st.columns(2)
with c3:
    render_chart(charts.plot_line_chart(filtered_df, schema))
with c4:
    render_chart(charts.plot_area_chart(filtered_df, schema))

section_header(
    "Price Distributions & City Comparisons",
    "Numeric distribution with median marker (Histogram) and top-category median comparison (Bar Chart).",
)
c5, c6 = st.columns(2)
with c5:
    render_chart(charts.plot_histogram(filtered_df, schema, numeric_col=selected_num_col))
with c6:
    render_chart(charts.plot_bar_chart(filtered_df, schema))

section_header(
    "Spread, Probability Density & Outliers",
    "Spread and outliers by category (Box Plot) alongside probability density shapes (Violin Plot).",
)
c7, c8 = st.columns(2)
with c7:
    render_chart(charts.plot_box_plot(filtered_df, schema))
with c8:
    render_chart(charts.plot_violin_plot(filtered_df, schema))

section_header(
    "Feature Relationships & Correlation Matrix",
    "Two-variable relationship (Scatter Plot) and Pearson correlation heatmap across numerical columns.",
)
c9, c10 = st.columns(2)
with c9:
    render_chart(charts.plot_scatter_plot(filtered_df, schema))
with c10:
    render_chart(charts.plot_heatmap(filtered_df, schema))

section_header(
    "Bonus Insight — Market Positioning",
    "Bubble Chart comparing median plot area against median price per Marla; bubble size represents listing volume.",
)
render_chart(charts.plot_bubble_chart(filtered_df, schema))

# ---------------------------------------------------------------------------
# Audit Log & On-Demand CSV Export Expanders
# ---------------------------------------------------------------------------
st.markdown("---")
with st.expander("View Data Cleaning Audit Log", expanded=False):
    st.dataframe(cleaning_log, **_stretch_kw(st.dataframe))

with st.expander("Preview & Download Filtered Data (first 200 rows)", expanded=False):
    display_cols = [c for c in filtered_df.columns if c not in {"page_url"}]
    st.dataframe(filtered_df[display_cols].head(200), **_stretch_kw(st.dataframe))
    if not filtered_df.empty and st.checkbox("Prepare filtered CSV for download", value=False):
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered CSV",
            data=csv_bytes,
            file_name="filtered_property_data.csv",
            mime="text/csv",
        )

st.caption(
    "Data Source: Zameen.com Property Data (Pakistan) via Kaggle — CC0: Public Domain | "
    "Built with Python, Pandas, NumPy, Matplotlib, Seaborn & Streamlit."
)