# Nepal Tourism Demand Forecasting

## Interactive portfolio website

This project includes a multi-page Streamlit portfolio: **Overview**, **Explore data**, **Forecast**, and **Methodology**. Start it locally with:

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Publish a shareable website

The repository can be deployed on [Streamlit Community Cloud](https://share.streamlit.io/). Push this project to a GitHub repository, sign in to Streamlit Community Cloud with GitHub, select the repository and `app.py`, then choose **Deploy**. Streamlit will provide a public `*.streamlit.app` URL to share. Keep the project files and the `data` folder in the repository so the app can load its data. The included dataset is demonstration data, not official Nepal tourism statistics.

A clean, beginner-friendly data science project that studies monthly tourist arrivals in Nepal and forecasts the next 12 months.

> **Data note:** The included dataset is realistic **demonstration data**, not an official government release. Replace `data/raw/nepal_tourism_monthly.csv` with official Nepal Tourism Board or Department of Immigration data for academic submission, keeping the same columns.

## Project objectives

- clean and validate monthly tourism data;
- explore trends, seasonality, source markets, and travel purpose;
- compare a seasonal-naive baseline with a machine-learning model;
- evaluate forecasts using MAE, RMSE, and MAPE;
- create a 12-month demand forecast and interactive dashboard.

## Folder structure

```text
nepal-tourism-demand-forecasting/
├── app.py
├── requirements.txt
├── data/
│   ├── raw/nepal_tourism_monthly.csv
│   └── processed/                 # generated output
├── models/                        # generated trained model
├── reports/figures/               # generated charts
├── scripts/
│   ├── generate_sample_data.py
│   ├── run_analysis.py
│   └── train_forecast.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_processing.py
│   ├── features.py
│   ├── forecasting.py
│   └── visualization.py
└── tests/test_pipeline.py
```

## Installation and use

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_analysis.py
python scripts/train_forecast.py
streamlit run app.py
```

macOS/Linux activation:

```bash
source .venv/bin/activate
```

## Dataset columns

| Column | Meaning |
|---|---|
| `date` | First day of each month |
| `total_arrivals` | Total international tourist arrivals |
| `india`, `china`, `usa`, `uk`, `other` | Arrivals by source market |
| `holiday`, `trekking`, `business`, `other_purpose` | Arrivals by purpose |
| `avg_stay_days` | Estimated average stay |
| `tourism_receipts_usd_m` | Estimated tourism receipts, USD millions |

Source-market totals and purpose totals each add up to `total_arrivals`.

## Method

The last 12 months are held out as test data. Two models are compared:

1. **Seasonal naive:** predicts the same month as the previous year.
2. **Random forest:** uses calendar, lag, and rolling-average features.

The comparison shows whether the machine-learning model actually improves on the simple baseline. The dashboard's future series is produced by Random Forest, while both test scores remain visible for honest interpretation. This is a reproducible educational workflow, not an official prediction.
# nepal-tourism-demand-forecasting
# nepal-tourism-demand-forecasting
# nepal-tourism-demand-forecasting
