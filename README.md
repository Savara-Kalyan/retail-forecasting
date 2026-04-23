# Product Sales Forecasting

Retail sales forecasting for 365 stores across 4 regions. Predicts daily store-level sales using store attributes, promotional flags, and historical sales patterns.

---

## Project Structure

```
sales-forecasting/
├── data/
│   ├── TRAIN.csv          # Training data (Jan 2018 – May 2019, 188,340 rows)
│   └── TEST_FINAL.csv     # Test data (Jun–Jul 2019, 22,265 rows)
│
├── notebooks/
│   ├── exploratory_analysis.ipynb   # EDA, hypothesis testing, feature engineering
│   └── model_training.ipynb         # ML models, MLflow tracking, Optuna tuning
│
├── api/
│   ├── schemas.py         # Pydantic request/response models
│   └── predictor.py       # Model loader and feature builder
│
├── src/
│   ├── preprocessing.py   # Data cleaning and feature engineering
│   ├── eda.py             # EDA plots and hypothesis tests
│   └── modeling.py        # Model training and evaluation
│
├── static/                # CSS and JS for the dashboard
├── templates/             # Jinja2 HTML template
├── models/                # Saved model artefacts (generated after training)
├── visualizations/        # EDA and model plots (generated after training)
│
├── main.py                # FastAPI application
├── run_api.py             # Server entry point
├── train.py               # CLI training script
└── requirements.txt
```

---

## Dataset

| Column | Description |
|---|---|
| `Store_id` | Store identifier (365 unique stores) |
| `Store_Type` | Store format: S1, S2, S3, S4 |
| `Location_Type` | Store location: L1–L5 |
| `Region_Code` | Geographic region: R1–R4 |
| `Date` | Record date |
| `Holiday` | 1 if public holiday, else 0 |
| `Discount` | Yes / No |
| `#Order` | Number of orders (train only) |
| `Sales` | Daily sales amount (target) |

**Target stats (train):** mean = 42,784 · median = 39,678 · std = 18,457 · range = 0 – 247,215

---

## Setup

```bash
pip install -r requirements.txt
```

---

## EDA & Hypothesis Testing

Open and run:
```
notebooks/exploratory_analysis.ipynb
```

Analysis follows the BAGO-TB framework (Brainstorming → Analysis → Graphical → Transformations → Outliers → Business insights).

### Key Findings

| Driver | Measured Effect |
|---|---|
| Discount | **+32.1%** mean sales lift vs no-discount days (p ≈ 0) |
| Holiday | **−19.2%** mean sales vs regular days — stores operate reduced hours (p ≈ 0) |
| Weekend | **+17.5%** over weekday average across all store types |
| Best store type | **S4** — mean daily sales 59,946 vs S2 low of 27,531 |
| Best location | **L2** — mean daily sales 59,231 vs L5 low of 25,188 |
| Best region | **R1** — mean daily sales 46,765 |
| Orders ↔ Sales | Pearson r = **0.9416**, Spearman r = **0.9377** (both p ≈ 0) |

### Hypothesis Tests

| # | Test | Method | Result |
|---|---|---|---|
| H1 | Discount raises sales | Welch t-test + Mann-Whitney U | **REJECT H0** — t=145.9, p≈0 (non-parametric confirmed) |
| H2 | Holiday affects sales | Welch t-test + Mann-Whitney U | **REJECT H0** — t=−66.2, p≈0 (sales lower on holidays) |
| H3 | Sales differ by store type | One-way ANOVA + Tukey HSD | **REJECT H0** — F=35,124, p≈0; all pairs significantly different |
| H4 | Regional sales variability | Kruskal-Wallis | **REJECT H0** — H=3,968, p≈0 |
| H5 | Orders predict sales | Pearson + Spearman correlation | Confirmed — r=0.9416 / 0.9377 |
| H6 | Location type affects sales | One-way ANOVA + Tukey HSD | **REJECT H0** — all L-pairs significantly different |
| H7 | Store type ⊥ region distribution | Chi-square | **NOT independent** — formats unevenly distributed across regions |

Levene's test confirmed unequal group variances → Welch t-test was the correct choice over Student's t-test.
All K-S normality tests flagged non-normal distributions → Mann-Whitney U cross-validates parametric results.

### Visual Analysis

- Univariate: histogram, KDE, Q-Q plot for Sales and Orders
- Time series: daily / weekly / monthly aggregated sales (Jan 2018 – May 2019)
- Seasonality: average sales by month, day of week, quarter
- Month × Day-of-Week heatmap — pinpoints peak day-month combinations
- Violin plots for store_type, location_type, region_code
- Interaction plots: discount lift by store type; holiday effect by region
- ACF / PACF (60 lags) + ADF stationarity test
- Bivariate scatter (orders vs sales, coloured by discount and store type)
- Pairplot of numeric features
- Correlation heatmap

### Feature Relationship Analysis

- **Cramér's V heatmap** — categorical association between store_type, location_type, region_code
- **VIF** — multicollinearity analysis across 18 engineered numeric features
- **Partial correlations** — net effect of each driver on sales controlling for month, day of week, and weekend flag

### Feature Engineering

21 features engineered from raw data:

| Type | Features |
|---|---|
| Time | year, month, day, day_of_week, week_of_year, quarter |
| Binary | is_weekend, is_month_start, is_month_end, is_peak_month |
| Categorical | season (Winter/Spring/Summer/Fall) |
| Interaction | holiday × discount |
| Lag | sales_lag_7, sales_lag_14, sales_lag_30 |
| Rolling | sales_roll_mean_7, sales_roll_mean_30, sales_roll_std_7, sales_roll_std_30 |
| Store-level | store_avg_sales, store_std_sales |

Outlier treatment: 99th-percentile Winsorization (cap = sales at p99). 1.29% of rows flagged via z-score method, 3.10% via IQR.

### SMART Recommendations

| Finding | Recommendation |
|---|---|
| Discounts → +32% sales | Launch weekday discount campaigns (Mon–Thu) in underperforming stores; target +15% weekday revenue lift within Q3 |
| Holidays → −19% sales | Reduce inventory replenishment by 20% ahead of public holidays; redirect logistics savings to pre-holiday promotions |
| Weekends → +17.5% | Increase floor staff by 20% on Friday evenings and Saturdays; target +5% revenue-per-transaction by Q2 |
| S4 + L2 highest performing | Prioritize new openings in S4 format at L2 locations; 3 per region in FY2025 evaluated at 12-month ROI |
| R1 leads all regions | Allocate 30% higher digital marketing spend to R1; track monthly vs prior 6-month baseline |
| Right-skewed sales distribution | Apply 99th-percentile Winsorization during training; flag capped records in monthly data quality audit |
| 7-day and 30-day rolling means strongest predictors | Use as primary model inputs; retrain monthly to reflect recent demand shifts |

---

## ML Modeling

Open and run:
```
notebooks/model_training.ipynb
```

**Data split (chronological):** 141,912 train / 35,478 validation (80/20, no shuffling)
**Features used:** 27

### Model Results (Validation Set)

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Linear Regression | 6,842 | 9,806 | 21.12% | 0.7529 |
| Ridge Regression (α=50) | 6,841 | 9,806 | 21.12% | 0.7529 |
| Random Forest (Optuna, 25 trials) | 5,107 | 7,536 | 13.39% | 0.8541 |
| XGBoost (Optuna, 30 trials) | 4,740 | 7,035 | 12.24% | 0.8728 |
| LightGBM (Optuna, 30 trials) | 4,765 | 7,041 | 12.38% | 0.8726 |
| **Voting Ensemble (RF + XGB + LGB)** | **4,736** | **7,012** | **12.31%** | **0.8737** |

**Best model: Voting Ensemble** — RMSE 7,012 · MAE 4,736 · MAPE 12.31% · R² 0.8737

Improvement over linear baseline: **−28.5% RMSE**, **+12.1% R²**

### Best Hyperparameters (Optuna TPE Sampler)

**Random Forest**
```
n_estimators=400, max_depth=17, min_samples_leaf=2, max_features=0.933
```

**XGBoost**
```
n_estimators=500, learning_rate=0.0463, max_depth=9,
subsample=0.940, colsample_bytree=0.724,
reg_alpha=1.160, reg_lambda=0.064, min_child_weight=4
```

**LightGBM**
```
n_estimators=600, learning_rate=0.0669, max_depth=12, num_leaves=117,
subsample=0.824, colsample_bytree=0.881,
reg_alpha=0.001, reg_lambda=0.196, min_child_samples=32
```

### Time-Series Cross Validation (5-Fold, Voting Ensemble)

| Fold | Train rows | Val rows | RMSE | MAE | R² |
|---|---|---|---|---|---|
| 1 | 29,565 | 29,565 | 7,071 | 5,001 | 0.8314 |
| 2 | 59,130 | 29,565 | 9,426 | 6,088 | 0.8215 |
| 3 | 88,695 | 29,565 | 6,534 | 4,464 | 0.8423 |
| 4 | 118,260 | 29,565 | 6,647 | 4,480 | 0.8473 |
| 5 | 147,825 | 29,565 | 6,881 | 4,666 | 0.8796 |
| **Mean** | | | **7,312 ± 1,200** | **4,940 ± 677** | **0.8444 ± 0.022** |

### Test Set Predictions

| Stat | Value |
|---|---|
| Rows | 22,265 |
| Min predicted sales | 12,859 |
| Max predicted sales | 178,941 |
| Mean predicted sales | 48,195 |

Submission saved to `models/submission.csv`.

### MLflow Tracking

All 6 runs are logged to `mlruns/`. To view:
```bash
mlflow ui --backend-store-uri file:mlruns
# open http://127.0.0.1:5000
```

MLflow records: parameters, MAE, RMSE, MAPE, R², and model artefacts for every run.

---

## Deployment (FastAPI)

**Start the server:**
```bash
python run_api.py
```

Or directly with uvicorn:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**URLs:**

| URL | Description |
|---|---|
| `http://localhost:8000` | Dashboard UI |
| `http://localhost:8000/docs` | Swagger / interactive API docs |
| `http://localhost:8000/redoc` | ReDoc documentation |
| `http://localhost:8000/health` | Health check |
| `http://localhost:8000/model/info` | Model metadata |

**Endpoints:**

```
POST /predict        — single store-date prediction
POST /predict/batch  — batch predictions (up to 500 records)
GET  /health         — model status
GET  /model/info     — feature list and model type
```

**Single prediction example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "store_id": 1,
    "store_type": "S1",
    "location_type": "L3",
    "region_code": "R1",
    "date": "2019-06-15",
    "holiday": 0,
    "discount": 1,
    "recent_sales": 45000
  }'
```

**Python:**
```python
import requests

r = requests.post("http://localhost:8000/predict", json={
    "store_id": 1,
    "store_type": "S1",
    "location_type": "L3",
    "region_code": "R1",
    "date": "2019-06-15",
    "holiday": 0,
    "discount": 1,
    "recent_sales": 45000
})
print(r.json())
```

---

## Alternative: CLI Training

Instead of the notebooks, you can run the full pipeline from the terminal:
```bash
python train.py
```

This runs EDA, trains all models, and generates `models/submission.csv`.
