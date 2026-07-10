# Freight Price Prediction & Delivery Performance Analytics

End-to-end data analytics project built for a Turkish road-freight matching platform:
predicting shipment prices from route, cargo, and macroeconomic features, and
scoring delivery performance across thousands of shipments.

This repository is a **portfolio recreation** of a real freelance/contract data
analytics engagement. See [Data & privacy note](#data--privacy-note) below for
exactly what is real and what is synthetic.

## Business problem

The client operates a digital marketplace that matches shippers with carriers
(trucks, vans) across Turkey. Two recurring business questions drove this project:

1. **Pricing:** given a route, cargo weight, vehicle type, commodity type, and
   the current macroeconomic environment (inflation, FX, fuel-linked costs),
   what is a fair market price for a shipment? Manual pricing was inconsistent
   and slow to react to inflation.
2. **Operations:** which customers and routes have reliable, on-time delivery,
   and which ones systematically run late? This feeds account management and
   capacity planning.

## Data & privacy note

The original project was built on ~15 months of **real production order data**
(company legal names, exact routes, tonnage, pricing, delivery timestamps) —
that data is commercially confidential and is **not included in this repository**.

What you'll find here instead:

| Data | Status |
|---|---|
| `data/sample/synthetic_freight_orders.csv` | **Synthetic.** Generated to match the real dataset's schema and statistical patterns (city pairs, vehicle/commodity mix, price-distance-weight relationships, delay distribution, ~150 synthetic customer IDs). No real orders, customers, or prices. |
| `data/sample/tufe_monthly.csv` | **Real, public.** Turkish CPI (TÜFE), monthly year-on-year and month-on-month inflation, sourced from TÜİK/TCMB. |
| `data/sample/gsyh_yearly.csv` | **Real, public.** Turkish annual GDP, TÜİK. |
| Interactive route maps, trained model binaries (`.pkl`) | **Excluded.** These ranged from 250 MB to ~1 GB per file in the original project folder — impractical for a git repo and not needed to demonstrate the methodology. |

Any performance numbers below that reference the "original project" are real,
reported results from the production model. Numbers produced by running the
notebooks in this repo are computed on the synthetic sample data and will not
match exactly — the point of the repo is to show a faithful, runnable
implementation of the same methodology, not to republish client data.

## Methodology

**1. Feature engineering** (`notebooks/01_data_preparation_and_feature_engineering.ipynb`)
- Haversine great-circle distance from lat/long, cross-checked against
  platform-reported distance to catch bad GPS data
- Derived metrics: price per km, price per kg
- Seasonal encoding (Kış / İlkbahar / Yaz / Sonbahar)
- Merge with monthly CPI to separate inflation-driven price movement from
  operational drivers (distance, weight, vehicle type)
- Outlier handling for implausible weights (e.g. >35t on a single truck) and
  zero/near-zero distances

**2. Price prediction modeling** (`notebooks/02_price_prediction_modeling.ipynb`)
- Baseline: Linear Regression
- Random Forest with `GridSearchCV` hyperparameter search
- Gradient boosting (XGBoost in the original project; this repo also runs with
  `sklearn.GradientBoostingRegressor` so it works without an XGBoost install)
- Route-level error analysis: MAE broken down by route to identify which
  segments (typically long-haul, low-frequency routes) drive most of the error
- In the original project, this route-level error analysis motivated a
  **clustering step** (`MiniBatchKMeans` on distance/weight/route-frequency)
  feeding a cluster-aware hybrid model, which materially reduced error on the
  hardest segment without hurting the rest of the portfolio

**3. Delivery performance analytics** (`notebooks/03_delivery_performance_and_customer_analysis.ipynb`)
- Delivery status classification (Early / On-time / Late) from planned vs.
  actual delivery timestamps
- Delay patterns by destination city and day of week
- Customer-level performance scoring: `on-time orders / total orders × 100`,
  filtered to customers with a minimum order count so the ranking isn't noise

## Results

**Original project (real production data, ~15 months of orders):**
- Cluster-aware hybrid Random Forest: **R² ≈ 0.96, MAE ≈ 755 TRY, RMSE ≈ 1,791 TRY** on held-out test data
- The hardest cluster (long-haul, high-variance routes) still reached R² ≈ 0.88, roughly 3–4x the error of the easy segments — a clear signal for where manual pricing review still adds value

**This repo (synthetic sample data, for reproducibility):**

| Model | R² | MAE (TRY) | RMSE (TRY) |
|---|---|---|---|
| Linear Regression | 0.42 | 10,552 | 14,720 |
| Random Forest (GridSearchCV) | 0.70 | 6,014 | 10,573 |
| Gradient Boosting | 0.78 | 5,120 | 9,150 |

(Lower R² than the real-data result is expected — the synthetic price model
injects deliberate noise so the demo doesn't look artificially perfect.)

![Model comparison](visuals/model_comparison_r2.png)
![Actual vs predicted](visuals/actual_vs_predicted_rf.png)
![Delivery status distribution](visuals/delivery_status_distribution.png)
![Top 20 customer performance (synthetic IDs)](visuals/top20_customer_performance.png)

## Repository structure

```
.
├── data/sample/                 synthetic order data + real public macro data
├── notebooks/
│   ├── 01_data_preparation_and_feature_engineering.ipynb
│   ├── 02_price_prediction_modeling.ipynb
│   └── 03_delivery_performance_and_customer_analysis.ipynb
├── src/features.py              reusable feature-engineering functions
├── visuals/                     exported chart images used in this README
├── requirements.txt
└── LICENSE
```

## How to run

```bash
git clone https://github.com/CanYalcn/kirkayak-logistics-price-forecasting.git
cd kirkayak-logistics-price-forecasting
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/01_data_preparation_and_feature_engineering.ipynb
```

Run the three notebooks in order — each one writes an intermediate file that
the next notebook reads.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib / seaborn ·
Jupyter · TCMB EVDS API (FX rates) · TÜİK (CPI/GDP)

## Next steps (not yet implemented here)

- Time-series forecasting of weekly/monthly order volume (Prophet or ARIMA)
- Interactive route and delivery-density maps (Folium) — omitted here purely
  for file size, not because they didn't work
- A lightweight pricing API wrapping the trained model for real-time quotes

## Author

**Can Yalçın** — transitioning into data analytics from a background in sales
analysis, operations, and business development.
[GitHub](https://github.com/CanYalcn) · canylcn93@gmail.com
