"""
charts.py — Matplotlib & Seaborn visualization functions for the
Data Visualization Dashboard Project (Zameen.com Property Data).

Includes all 10 required chart types plus 1 bonus Bubble Chart:
 1. Pie Chart          (Proportional distribution)
 2. Histogram          (Frequency distribution)
 3. Line Chart         (Monthly trend over time)
 4. Bar Chart          (Median price comparison across categories)
 5. Scatter Plot       (Area vs Price relationship)
 6. Box Plot           (Spread, median, and outliers)
 7. Heatmap            (Correlation matrix of numeric features)
 8. Area Chart         (Cumulative listings over time)
 9. Count Plot         (Frequency of categorical values)
10. Violin Plot        (Distribution and probability density)
11. Bubble Chart       (Bonus: Median Area vs Price/Marla, size = listings)

Every chart handles empty/small DataFrames cleanly and adapts automatically
if a different CSV with extra columns is dropped into data/.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# Check Seaborn version so hue/legend kwargs work cleanly on both 0.12 and 0.13+
_SNS_PARTS = sns.__version__.split(".")[:2]
_SNS_IS_013_PLUS = (
    (int(_SNS_PARTS[0]), int(_SNS_PARTS[1])) >= (0, 13)
    if len(_SNS_PARTS) == 2 and all(p.isdigit() for p in _SNS_PARTS)
    else True
)

# Consistent, colorblind-friendly theme across every chart
PRIMARY = "#1B3A4B"     # Deep Navy
SECONDARY = "#0B7A75"   # Teal
ACCENT = "#D97706"      # Amber
BLUE_MID = "#3B82A6"    # Slate Blue
TEAL_SOFT = "#4EA8A0"   # Soft Teal
SLATE = "#64748B"       # Neutral Slate
TEXT_DARK = "#1E293B"
GRID_COLOR = "#E2E8F0"
BG_PANEL = "#FFFFFF"
BG_AXES = "#F8FAFC"

PALETTE: List[str] = [
    PRIMARY,
    SECONDARY,
    ACCENT,
    BLUE_MID,
    "#0F766E",
    "#B45309",
    TEAL_SOFT,
    SLATE,
    "#2563EB",
    "#475569",
]


def apply_global_theme() -> None:
    """Apply consistent Matplotlib/Seaborn styling once."""
    sns.set_theme(style="whitegrid", font_scale=0.95)
    matplotlib.rcParams.update(
        {
            "figure.facecolor": BG_PANEL,
            "axes.facecolor": BG_AXES,
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": TEXT_DARK,
            "axes.titlecolor": PRIMARY,
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "legend.frameon": True,
            "legend.facecolor": BG_PANEL,
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 8.8,
        }
    )


apply_global_theme()


def format_compact(val: float, _pos: Any = None) -> str:
    """Format large numeric values compactly (e.g., 1.5M, 250K, 1.2B)."""
    if val is None or not np.isfinite(val):
        return ""
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 1e9:
        return f"{sign}{abs_v / 1e9:.1f}B".replace(".0B", "B")
    if abs_v >= 1e6:
        return f"{sign}{abs_v / 1e6:.1f}M".replace(".0M", "M")
    if abs_v >= 1e3:
        return f"{sign}{abs_v / 1e3:.0f}K"
    if abs_v >= 10:
        return f"{sign}{abs_v:.0f}"
    return f"{sign}{abs_v:.1f}".replace(".0", "")


def _human_label(col: str) -> str:
    """Convert snake_case column names to clean Title Case labels."""
    special = {
        "price": "Price (PKR)",
        "price_per_marla": "Price per Marla (PKR)",
        "area_marla": "Area (Marla)",
        "bedrooms_clean": "Bedrooms",
        "baths_clean": "Bathrooms",
        "property_type": "Property Type",
        "province_name": "Province",
        "date_added": "Date Added",
        "year_month": "Month",
    }
    return special.get(col, col.replace("_", " ").title())


def _empty_figure(
    title: str,
    message: str = "No records match the current filters.",
    figsize: Tuple[float, float] = (6.6, 4.2),
) -> plt.Figure:
    """Return a clean placeholder figure when filtered data is empty or lacks columns."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor(BG_AXES)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10.5, color=SLATE, transform=ax.transAxes)
    ax.set_title(title, pad=12, color=PRIMARY, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
    fig.tight_layout()
    return fig


def _resolve_col(df: pd.DataFrame, preferred: List[str], fallback: Optional[str] = None) -> Optional[str]:
    """Return the first existing column from preferred, else fallback if present."""
    for c in preferred:
        if c and c in df.columns:
            return c
    if fallback and fallback in df.columns:
        return fallback
    return None


def _get_cat_cols(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.select_dtypes(include=["object", "string", "category"]).columns
        if c not in {"page_url", "area", "year_month", "location"}
    ]


def _get_num_cols(df: pd.DataFrame) -> List[str]:
    exclude = {"property_id", "location_id", "year", "month"}
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]


def _partial_month_note(dates: pd.Series) -> str:
    """Detect partial first/last calendar months so edge drops are never misread as crashes."""
    valid = dates.dropna()
    if valid.empty:
        return ""
    min_d, max_d = valid.min(), valid.max()
    notes: List[str] = []
    if min_d.day > 1:
        notes.append(f"{min_d.strftime('%b %Y')} starts {min_d.strftime('%b %d')}")
    if max_d.day < max_d.days_in_month:
        notes.append(f"{max_d.strftime('%b %Y')} ends {max_d.strftime('%b %d')}")
    if notes:
        return "Note: partial boundary month(s) — " + "; ".join(notes) + "."
    return ""


def _sample_for_plot(df: pd.DataFrame, max_rows: int = 6000, seed: int = 42) -> Tuple[pd.DataFrame, bool]:
    """Deterministically sample very large DataFrames for readable scatter plots."""
    if len(df) > max_rows:
        return df.sample(n=max_rows, random_state=seed), True
    return df, False


# ---------------------------------------------------------------------------
# 1. PIE CHART — Proportional distribution of a category (donut styling)
# ---------------------------------------------------------------------------
def plot_pie_chart(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    col = _resolve_col(df, ["purpose", (schema or {}).get("category_col") or ""])
    if col is None:
        cats = _get_cat_cols(df)
        col = cats[0] if cats else None
    title = f"1. Market Share by {_human_label(col)}" if col else "1. Proportional Distribution"

    if df.empty or col is None or df[col].dropna().empty:
        return _empty_figure(title)

    counts = df[col].dropna().astype(str).value_counts()
    if len(counts) > 6:
        top = counts.iloc[:5]
        counts = pd.concat([top, pd.Series({"Other": counts.iloc[5:].sum()})])

    colors = PALETTE[: len(counts)]
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    wedges, _texts, autotexts = ax.pie(
        counts.values,
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "",
        startangle=140,
        colors=colors,
        pctdistance=0.72,
        wedgeprops={"edgecolor": "white", "linewidth": 1.6},
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontweight("bold")
        t.set_fontsize(9.2)

    centre_circle = plt.Circle((0, 0), 0.45, fc=BG_PANEL, edgecolor="white", linewidth=1.2)
    ax.add_artist(centre_circle)
    ax.text(0, 0.04, f"{len(df):,}", ha="center", va="center", fontsize=11.5, fontweight="bold", color=PRIMARY)
    ax.text(0, -0.14, "Listings", ha="center", va="center", fontsize=8.3, color=SLATE)

    legend_labels = [f"{k} ({v:,})" for k, v in counts.items()]
    ax.legend(wedges, legend_labels, title=_human_label(col), loc="center left", bbox_to_anchor=(0.95, 0.5))
    ax.set_title(title, pad=12)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. HISTOGRAM — Frequency distribution of a numerical column
# ---------------------------------------------------------------------------
def plot_histogram(
    df: pd.DataFrame,
    schema: Optional[Dict[str, Any]] = None,
    numeric_col: Optional[str] = None,
) -> plt.Figure:
    col = (
        numeric_col
        if (numeric_col and numeric_col in df.columns)
        else _resolve_col(df, ["price", (schema or {}).get("numeric_col") or ""])
    )
    if col is None:
        nums = _get_num_cols(df)
        col = nums[0] if nums else None
    title = f"2. Distribution of {_human_label(col)}" if col else "2. Frequency Distribution"

    if df.empty or col is None:
        return _empty_figure(title)

    vals = pd.to_numeric(df[col], errors="coerce").dropna()
    if vals.empty:
        return _empty_figure(title)

    use_log = bool((vals > 0).all() and vals.max() / max(vals.min(), 1e-9) >= 50)
    show_kde = bool(vals.nunique() >= 3 and len(vals) >= 5)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))

    if use_log:
        log_vals = np.log10(vals)
        sns.histplot(
            x=log_vals,
            bins=min(32, max(8, vals.nunique())),
            kde=show_kde,
            color=SECONDARY,
            edgecolor="white",
            linewidth=0.5,
            alpha=0.82,
            ax=ax,
        )
        med_val = float(vals.median())
        ax.axvline(np.log10(med_val), color=ACCENT, linestyle="--", linewidth=2.0, label=f"Median: {format_compact(med_val)}")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _p: format_compact(10 ** x)))
        ax.set_xlabel(f"{_human_label(col)} (Log Scale)")
        title_suffix = " (Log Scale)"
    else:
        sns.histplot(
            x=vals,
            bins=min(30, max(5, vals.nunique())),
            kde=show_kde,
            color=SECONDARY,
            edgecolor="white",
            linewidth=0.5,
            alpha=0.82,
            ax=ax,
        )
        med_val = float(vals.median())
        ax.axvline(med_val, color=ACCENT, linestyle="--", linewidth=2.0, label=f"Median: {format_compact(med_val)}")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
        ax.set_xlabel(_human_label(col))
        title_suffix = ""

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    ax.set_ylabel("Number of Listings")
    ax.set_title(title + title_suffix, pad=12)
    ax.legend(loc="upper right")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. LINE CHART — Trend over time
# ---------------------------------------------------------------------------
def plot_line_chart(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    date_col = _resolve_col(df, ["date_added", (schema or {}).get("date_col") or ""])
    title = "3. Monthly Listing Volume Over Time"

    if df.empty or date_col is None:
        return _empty_figure(title, "No date column available for time-series trend.")

    dates = pd.to_datetime(df[date_col], errors="coerce")
    valid = df.loc[dates.notna()].copy()
    if valid.empty:
        return _empty_figure(title)

    valid["_dt"] = dates.loc[dates.notna()]
    valid["_month"] = valid["_dt"].dt.to_period("M").dt.to_timestamp()
    cat_col = _resolve_col(df, ["purpose", (schema or {}).get("category_col") or ""])

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    total_monthly = valid.groupby("_month").size().sort_index()
    ax.plot(
        total_monthly.index,
        total_monthly.values,
        marker="o",
        linewidth=2.4,
        markersize=5.5,
        color=PRIMARY,
        label="Total Listings",
    )

    if cat_col and 2 <= valid[cat_col].nunique(dropna=True) <= 4:
        top_cats = valid[cat_col].dropna().astype(str).value_counts().index.tolist()
        for idx, cat_val in enumerate(top_cats):
            sub = valid.loc[valid[cat_col].astype(str) == cat_val].groupby("_month").size().sort_index()
            ax.plot(
                sub.index,
                sub.values,
                marker="o",
                linewidth=1.7,
                markersize=4,
                linestyle="--",
                color=PALETTE[(idx + 1) % len(PALETTE)],
                label=cat_val,
            )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=10))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Listings")
    ax.set_title(title, pad=12)
    ax.legend(loc="best")
    sns.despine(ax=ax)

    note = _partial_month_note(valid["_dt"])
    if note:
        fig.text(0.5, 0.01, note, ha="center", fontsize=8.0, color=SLATE, style="italic")
        fig.tight_layout(rect=(0, 0.045, 1, 1))
    else:
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. BAR CHART — Comparison of values across categories
# ---------------------------------------------------------------------------
def plot_bar_chart(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    cat_col = _resolve_col(df, ["city", (schema or {}).get("multiselect_col") or ""])
    if cat_col is None:
        cats = _get_cat_cols(df)
        cat_col = cats[0] if cats else None
    num_col = _resolve_col(df, ["price", (schema or {}).get("numeric_col") or ""])
    if num_col is None:
        nums = _get_num_cols(df)
        num_col = nums[0] if nums else None

    title = (
        f"4. Median {_human_label(num_col)} by {_human_label(cat_col)}"
        if (cat_col and num_col)
        else "4. Value Comparison Across Categories"
    )

    if df.empty or cat_col is None or num_col is None:
        return _empty_figure(title)

    sub = df[[cat_col, num_col]].dropna().copy()
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return _empty_figure(title)

    grouped = (
        sub.groupby(sub[cat_col].astype(str), observed=False)[num_col]
        .agg(["median", "count"])
        .sort_values("median", ascending=False)
        .head(10)
    )
    grouped = grouped.iloc[::-1]

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    bar_colors = [SECONDARY if i < len(grouped) - 1 else PRIMARY for i in range(len(grouped))]
    bars = ax.barh(grouped.index, grouped["median"], color=bar_colors, edgecolor="white", linewidth=0.6)

    max_val = float(grouped["median"].max()) if grouped["median"].max() > 0 else 1.0
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        w = bar.get_width()
        ax.text(
            w + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{format_compact(w)} (n={int(row['count']):,})",
            va="center",
            ha="left",
            fontsize=8.2,
            color=TEXT_DARK,
        )

    ax.set_xlim(0, max_val * 1.32)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    ax.set_xlabel(f"Median {_human_label(num_col)}")
    ax.set_ylabel(_human_label(cat_col))
    ax.set_title(title, pad=12)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. SCATTER PLOT — Relationship between two numerical variables
# ---------------------------------------------------------------------------
def plot_scatter_plot(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    x_col = _resolve_col(df, ["area_marla"])
    y_col = _resolve_col(df, ["price", (schema or {}).get("numeric_col") or ""])
    if x_col is None or y_col is None or x_col == y_col:
        nums = _get_num_cols(df)
        if len(nums) >= 2:
            x_col = x_col or nums[0]
            y_col = y_col if (y_col and y_col != x_col) else next(c for c in nums if c != x_col)

    title = (
        f"5. {_human_label(x_col)} vs. {_human_label(y_col)}"
        if (x_col and y_col)
        else "5. Relationship Between Two Numerical Variables"
    )

    if df.empty or x_col is None or y_col is None:
        return _empty_figure(title, "Need at least two numerical columns for a scatter plot.")

    hue_col = _resolve_col(df, ["purpose", (schema or {}).get("category_col") or ""])
    cols_needed = [x_col, y_col] + ([hue_col] if hue_col else [])
    sub = df[cols_needed].copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna(subset=[x_col, y_col])
    if sub.empty:
        return _empty_figure(title)

    plot_df, was_sampled = _sample_for_plot(sub, max_rows=6000)

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    if hue_col and 2 <= plot_df[hue_col].nunique(dropna=True) <= 6:
        n_hue = int(plot_df[hue_col].nunique(dropna=True))
        sns.scatterplot(
            data=plot_df,
            x=x_col,
            y=y_col,
            hue=hue_col,
            palette=PALETTE[:n_hue],
            alpha=0.45,
            s=28,
            edgecolor="none",
            ax=ax,
        )
        ax.legend(title=_human_label(hue_col), loc="upper left")
    else:
        sns.scatterplot(
            data=plot_df,
            x=x_col,
            y=y_col,
            color=BLUE_MID,
            alpha=0.48,
            s=28,
            edgecolor="none",
            ax=ax,
        )

    use_x_log = bool((plot_df[x_col] > 0).all() and plot_df[x_col].max() / max(plot_df[x_col].min(), 1e-9) >= 50)
    use_y_log = bool((plot_df[y_col] > 0).all() and plot_df[y_col].max() / max(plot_df[y_col].min(), 1e-9) >= 50)
    if use_x_log:
        ax.set_xscale("log")
    if use_y_log:
        ax.set_yscale("log")

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    ax.set_xlabel(_human_label(x_col) + (" (Log Scale)" if use_x_log else ""))
    ax.set_ylabel(_human_label(y_col) + (" (Log Scale)" if use_y_log else ""))
    ax.set_title(title, pad=12)
    sns.despine(ax=ax)

    if was_sampled:
        fig.text(
            0.5, 0.01,
            f"Showing a random sample of {len(plot_df):,} of {len(sub):,} listings for clarity.",
            ha="center", fontsize=8.0, color=SLATE, style="italic",
        )
        fig.tight_layout(rect=(0, 0.045, 1, 1))
    else:
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. BOX PLOT — Spread, median, and outliers
# ---------------------------------------------------------------------------
def plot_box_plot(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    cat_col = _resolve_col(
        df,
        ["property_type", (schema or {}).get("secondary_multiselect_col") or "", (schema or {}).get("multiselect_col") or ""],
    )
    if cat_col is None:
        cats = _get_cat_cols(df)
        cat_col = cats[0] if cats else None
    num_col = _resolve_col(df, ["price", (schema or {}).get("numeric_col") or ""])
    if num_col is None:
        nums = _get_num_cols(df)
        num_col = nums[0] if nums else None

    title = (
        f"6. {_human_label(num_col)} Spread & Outliers by {_human_label(cat_col)}"
        if (cat_col and num_col)
        else "6. Spread, Median, and Outliers"
    )

    if df.empty or cat_col is None or num_col is None:
        return _empty_figure(title)

    sub = df[[cat_col, num_col]].dropna().copy()
    sub[cat_col] = sub[cat_col].astype(str)
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return _empty_figure(title)

    top_cats = sub[cat_col].value_counts().head(7).index.tolist()
    sub = sub.loc[sub[cat_col].isin(top_cats)].copy()
    order = sub.groupby(cat_col, observed=False)[num_col].median().sort_values(ascending=False).index.tolist()

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    kw: Dict[str, Any] = {
        "data": sub,
        "x": cat_col,
        "y": num_col,
        "order": order,
        "palette": PALETTE[: len(order)],
        "showfliers": True,
        "flierprops": {"marker": ".", "markersize": 2.8, "alpha": 0.25, "markerfacecolor": SLATE, "markeredgecolor": "none"},
        "linewidth": 1.1,
        "ax": ax,
    }
    if _SNS_IS_013_PLUS:
        kw["hue"] = cat_col
        kw["hue_order"] = order
        kw["legend"] = False
    sns.boxplot(**kw)

    use_log = bool((sub[num_col] > 0).all() and sub[num_col].max() / max(sub[num_col].min(), 1e-9) >= 50)
    if use_log:
        ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    ax.set_xlabel(_human_label(cat_col))
    ax.set_ylabel(_human_label(num_col) + (" (Log Scale)" if use_log else ""))
    ax.set_title(title, pad=12)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. HEATMAP — Correlation matrix of numerical features
# ---------------------------------------------------------------------------
def plot_heatmap(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    title = "7. Feature Correlation Matrix"
    preferred = ["price", "area_marla", "price_per_marla", "bedrooms_clean", "baths_clean", "latitude", "longitude"]
    selected = [c for c in preferred if c in df.columns]
    if len(selected) < 2:
        selected = _get_num_cols(df)[:8]

    if df.empty or len(selected) < 2:
        return _empty_figure(title, "Need at least two numerical columns for a correlation heatmap.")

    num_df = df[selected].apply(pd.to_numeric, errors="coerce")
    valid_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=True) > 1]
    if len(valid_cols) < 2:
        return _empty_figure(title, "Filtered subset lacks variance across two or more numeric features.")

    corr = num_df[valid_cols].corr()
    labels = [_human_label(c) for c in valid_cols]
    corr.index = labels
    corr.columns = labels

    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        annot_kws={"size": 8.8},
        ax=ax,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.set_title(title, pad=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. AREA CHART — Cumulative trend over time
# ---------------------------------------------------------------------------
def plot_area_chart(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    date_col = _resolve_col(df, ["date_added", (schema or {}).get("date_col") or ""])
    title = "8. Cumulative Listings Growth Over Time"

    if df.empty or date_col is None:
        return _empty_figure(title, "No date column available for cumulative area chart.")

    dates = pd.to_datetime(df[date_col], errors="coerce")
    valid = df.loc[dates.notna()].copy()
    if valid.empty:
        return _empty_figure(title)

    valid["_dt"] = dates.loc[dates.notna()]
    valid["_month"] = valid["_dt"].dt.to_period("M").dt.to_timestamp()
    cat_col = _resolve_col(df, ["purpose", (schema or {}).get("category_col") or ""])

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    if cat_col and 2 <= valid[cat_col].nunique(dropna=True) <= 4:
        pivot = (
            valid.groupby(["_month", valid[cat_col].astype(str)], observed=False)
            .size()
            .unstack(fill_value=0)
            .sort_index()
            .cumsum()
        )
        col_order = pivot.iloc[-1].sort_values(ascending=False).index.tolist()
        pivot = pivot[col_order]
        ax.stackplot(
            pivot.index,
            [pivot[c].values for c in pivot.columns],
            labels=pivot.columns,
            colors=PALETTE[: len(pivot.columns)],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.8,
        )
        ax.legend(title=_human_label(cat_col), loc="upper left")
    else:
        cumulative = valid.groupby("_month").size().sort_index().cumsum()
        ax.fill_between(cumulative.index, cumulative.values, color=SECONDARY, alpha=0.35)
        ax.plot(cumulative.index, cumulative.values, color=PRIMARY, linewidth=2.3, label="Cumulative Listings")
        ax.legend(loc="upper left")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=10))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    ax.set_xlabel("Month")
    ax.set_ylabel("Cumulative Number of Listings")
    ax.set_title(title, pad=12)
    sns.despine(ax=ax)

    note = _partial_month_note(valid["_dt"])
    if note:
        fig.text(0.5, 0.01, note, ha="center", fontsize=8.0, color=SLATE, style="italic")
        fig.tight_layout(rect=(0, 0.045, 1, 1))
    else:
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 9. COUNT PLOT — Frequency of categorical values
# ---------------------------------------------------------------------------
def plot_count_plot(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    cat_col = _resolve_col(
        df,
        ["property_type", (schema or {}).get("secondary_multiselect_col") or "", (schema or {}).get("multiselect_col") or ""],
    )
    if cat_col is None:
        cats = _get_cat_cols(df)
        cat_col = cats[0] if cats else None

    title = f"9. Listing Count by {_human_label(cat_col)}" if cat_col else "9. Frequency of Categorical Values"
    if df.empty or cat_col is None or df[cat_col].dropna().empty:
        return _empty_figure(title)

    sub = df.dropna(subset=[cat_col]).copy()
    sub[cat_col] = sub[cat_col].astype(str)
    order = sub[cat_col].value_counts().head(10).index.tolist()
    sub = sub.loc[sub[cat_col].isin(order)]

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    kw: Dict[str, Any] = {
        "data": sub,
        "y": cat_col,
        "order": order,
        "palette": PALETTE[: len(order)],
        "edgecolor": "white",
        "linewidth": 0.6,
        "ax": ax,
    }
    if _SNS_IS_013_PLUS:
        kw["hue"] = cat_col
        kw["hue_order"] = order
        kw["legend"] = False
    sns.countplot(**kw)

    counts = sub[cat_col].value_counts()
    max_c = float(counts.max()) if not counts.empty else 1.0
    for patch, label in zip(ax.patches, order):
        c_val = int(counts.get(label, 0))
        pct = 100.0 * c_val / len(df)
        ax.text(
            patch.get_width() + max_c * 0.015,
            patch.get_y() + patch.get_height() / 2,
            f"{c_val:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.3,
            color=TEXT_DARK,
        )

    ax.set_xlim(0, max_c * 1.32)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    ax.set_xlabel("Number of Listings")
    ax.set_ylabel(_human_label(cat_col))
    ax.set_title(title, pad=12)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 10. VIOLIN PLOT — Distribution and probability density
# ---------------------------------------------------------------------------
def plot_violin_plot(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    cat_col = _resolve_col(df, ["city", (schema or {}).get("multiselect_col") or ""])
    if cat_col is None:
        cats = _get_cat_cols(df)
        cat_col = cats[0] if cats else None
    num_col = _resolve_col(df, ["price_per_marla", "price", (schema or {}).get("numeric_col") or ""])
    if num_col is None:
        nums = _get_num_cols(df)
        num_col = nums[0] if nums else None

    title = (
        f"10. {_human_label(num_col)} Density by {_human_label(cat_col)}"
        if (cat_col and num_col)
        else "10. Distribution & Probability Density"
    )

    if df.empty or cat_col is None or num_col is None:
        return _empty_figure(title)

    sub = df[[cat_col, num_col]].dropna().copy()
    sub[cat_col] = sub[cat_col].astype(str)
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return _empty_figure(title)

    top_cats = sub[cat_col].value_counts().head(6).index.tolist()
    sub = sub.loc[sub[cat_col].isin(top_cats)].copy()
    valid_cats = [c for c in top_cats if (sub[cat_col] == c).sum() >= 2]
    if not valid_cats:
        return _empty_figure(title, "Not enough records per category (need ≥2) to plot density violins.")
    sub = sub.loc[sub[cat_col].isin(valid_cats)].copy()

    use_log = bool((sub[num_col] > 0).all() and sub[num_col].max() / max(sub[num_col].min(), 1e-9) >= 50)
    if use_log:
        sub["_plot_val"] = np.log10(sub[num_col])
        y_col = "_plot_val"
    else:
        y_col = num_col

    order = sub.groupby(cat_col, observed=False)[y_col].median().sort_values(ascending=False).index.tolist()

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    kw: Dict[str, Any] = {
        "data": sub,
        "x": cat_col,
        "y": y_col,
        "order": order,
        "palette": PALETTE[: len(order)],
        "inner": "quartile",
        "cut": 0,
        "linewidth": 1.0,
        "ax": ax,
    }
    if _SNS_IS_013_PLUS:
        kw["hue"] = cat_col
        kw["hue_order"] = order
        kw["legend"] = False
    sns.violinplot(**kw)

    if use_log:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _p: format_compact(10 ** y)))
    else:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_compact))

    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.set_xlabel(_human_label(cat_col))
    ax.set_ylabel(_human_label(num_col) + (" (Log Scale)" if use_log else ""))
    ax.set_title(title, pad=12)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 11. BONUS: BUBBLE CHART — Median Area vs Median Price/Marla (size = count)
# ---------------------------------------------------------------------------
def plot_bubble_chart(df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None) -> plt.Figure:
    cat_col = _resolve_col(df, ["city", (schema or {}).get("multiselect_col") or ""])
    x_col = _resolve_col(df, ["area_marla"])
    y_col = _resolve_col(df, ["price_per_marla", "price", (schema or {}).get("numeric_col") or ""])

    if x_col is None or y_col is None or x_col == y_col:
        nums = _get_num_cols(df)
        if len(nums) >= 2:
            x_col = x_col or nums[0]
            y_col = y_col if (y_col and y_col != x_col) else next(c for c in nums if c != x_col)

    title = (
        f"Bonus: {_human_label(cat_col)} Market Positioning (Bubble Size = Listings)"
        if cat_col
        else "Bonus: Bubble Chart"
    )
    if df.empty or cat_col is None or x_col is None or y_col is None:
        return _empty_figure(title, "Not enough columns to build the bubble chart.")

    sub = df[[cat_col, x_col, y_col]].dropna().copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return _empty_figure(title)

    agg = (
        sub.groupby(sub[cat_col].astype(str), observed=False)
        .agg(x_med=(x_col, "median"), y_med=(y_col, "median"), listings=(x_col, "count"))
        .sort_values("listings", ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    max_listings = max(float(agg["listings"].max()), 1.0)
    sizes = 200 + (agg["listings"] / max_listings) * 1800

    ax.scatter(
        agg["x_med"],
        agg["y_med"],
        s=sizes,
        c=PALETTE[: len(agg)],
        alpha=0.78,
        edgecolors="white",
        linewidths=1.8,
    )

    x_span = max(float(agg["x_med"].max() - agg["x_med"].min()), max(abs(float(agg["x_med"].max())) * 0.2, 1.0))
    y_span = max(float(agg["y_med"].max() - agg["y_med"].min()), max(abs(float(agg["y_med"].max())) * 0.2, 1.0))
    for idx, (label, row) in enumerate(agg.iterrows()):
        y_offset = y_span * (0.045 if idx % 2 == 0 else -0.055)
        ax.annotate(
            f"{label}\n({int(row['listings']):,})",
            xy=(row["x_med"], row["y_med"]),
            xytext=(row["x_med"], row["y_med"] + y_offset),
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=TEXT_DARK,
        )

    ax.set_xlim(agg["x_med"].min() - x_span * 0.22, agg["x_med"].max() + x_span * 0.22)
    ax.set_ylim(agg["y_med"].min() - y_span * 0.22, agg["y_med"].max() + y_span * 0.22)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_compact))
    ax.set_xlabel(f"Median {_human_label(x_col)}")
    ax.set_ylabel(f"Median {_human_label(y_col)}")
    ax.set_title(title, pad=12)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig