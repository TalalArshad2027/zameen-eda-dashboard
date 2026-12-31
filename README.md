# Pakistan Real Estate Market — Interactive EDA Dashboard

An interactive Exploratory Data Analysis (EDA) dashboard built with **Python, Pandas, NumPy, Matplotlib, Seaborn, and Streamlit** to analyze Zameen.com property listings across Pakistan.

## Course & Submission Details
- **Course:** Exploratory Data Analysis
- **Instructor:** Ali Hassan Sherazi
- **Submission Mode:** Portal Submission

## Dataset Information
- **File:** `data/Property.csv` (original filename preserved)
- **Source:** https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan
- **License:** **CC0: Public Domain** (free to use, modify, and distribute)
- **Raw Size:** 191,393 rows × 17 columns (`;` delimited, 52.89 MB)
- **Cleaned Size:** 174,572 rows × 27 columns (including engineered features and quality flags)
- **Date Range:** `2018-08-05` to `2019-08-06`

## Key Features
- **All 10 Required Chart Types + 1 Bonus Visualization** (all built with Matplotlib & Seaborn in a unified Navy/Teal/Amber theme):
  1. **Pie Chart** — Market share by purpose (For Sale vs. For Rent)
  2. **Histogram** — Price / numeric distribution with median marker (log-scaled when skewed)
  3. **Line Chart** — Monthly listing volume trend over time
  4. **Bar Chart** — Median price comparison across top cities
  5. **Scatter Plot** — Area (Marla) vs. Price relationship
  6. **Box Plot** — Spread, median, and outliers by property type
  7. **Heatmap** — Pearson correlation matrix of numerical features
  8. **Area Chart** — Cumulative listings growth over time
  9. **Count Plot** — Listing frequency by property type
  10. **Violin Plot** — Price per Marla density distribution by city
  11. **Bonus Bubble Chart** — City market positioning (median area vs. median price/Marla; bubble size = listing count)
- **6 Linked Interactive Sidebar Filters:** Date Range, Category Dropdown (`purpose`), 2-Thumb Numerical Range Slider, Multi-Select (`city` & `property_type`), Keyword Search, and a **Reset / Clear All Filters** button.
- **Dynamic KPI Cards:** Total matching records, arithmetic mean, median, min, max, top city, average plot area, and median price per Marla.
- **Data Quality Audit Log & Export:** Expandable cleaning audit table and on-demand CSV export of filtered rows.

## Data Cleaning Summary (`notebooks/analysis.ipynb` & `filters.py`)
1. **Delimiter auto-detection** (`;` / `,` / `\t` / `|`) with UTF-8 / Latin-1 fallback.
2. **Missing values:** Filled 47,379 missing `agency` and 47,380 missing `agent` values with `'Unknown'` (pre-deduplication).
3. **Duplicates:** Dropped 16,724 logical duplicate rows (excluding `property_id` and `page_url`).
4. **Feature engineering:** Parsed `date_added` into datetime (`year_month`, `year`, `month`), converted `area` strings to numeric `area_marla` (`1 Kanal = 20 Marla`), and calculated `price_per_marla`.
5. **Invalid / placeholder prices removed:** Dropped 19 zero/negative price or area rows, 75 Sale listings below PKR 100,000, and 3 Rent listings below PKR 1,000.
6. **Room count cleaning:** Converted `0` and `>20` typos in `bedrooms` and `baths` to `NaN` in `bedrooms_clean` and `baths_clean`.
7. **Outlier flagging (kept for transparency):** Flagged 153 extreme areas (`>500` or `<0.5` Marla) and 264 extreme Rent prices (`>1,000,000` PKR). Users can toggle these off via the sidebar checkbox.

## Key Insights
- **Right-skewed market:** Mean listing price (**PKR 17.00M**) is more than double the median (**PKR 7.50M**), pulled upward by luxury listings up to **PKR 2.00B** (with rentals and entry-level records starting at **PKR 1.0K**).
- **Top market by volume:** **Lahore** leads the dataset with **54,847 listings**, with an overall dataset average plot area of **15.2 Marla** and a median price per Marla of **PKR 1.49M**.
- **Boundary-month caution:** The first (`Aug 2018`) and last (`Aug 2019`) calendar months are partial months, which explains apparent edge drops in the monthly trend line.

## Project Structure
```text
dashboard_project/
├── data/
│   └── Property.csv          # Original downloaded dataset (CC0: Public Domain)
├── notebooks/
│   └── analysis.ipynb        # Exploratory Data Analysis & cleaning notebook
├── app.py                    # Main Streamlit dashboard application
├── charts.py                 # Matplotlib & Seaborn visualization functions
├── filters.py                # Data loading, cleaning, feature engineering & filters
├── requirements.txt          # Required Python packages
└── README.md                 # Project documentation
```

## How to Run Locally
1. **Open a terminal inside `dashboard_project/`** and create/activate a virtual environment:
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```
3. **Launch the dashboard:**
   ```cmd
   streamlit run app.py
   ```
4. *(Optional)* Open `notebooks/analysis.ipynb` with `jupyter notebook` to review the full step-by-step EDA.