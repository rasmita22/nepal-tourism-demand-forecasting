# Detailed Code Explanation

## 1. Why the project is separated into files

One very large Python file is difficult to read, test, and correct. This project separates responsibilities: configuration stores paths, data processing cleans inputs, features prepare model variables, forecasting trains and evaluates models, visualization draws charts, scripts run complete tasks, and `app.py` shows results.

## 2. `src/config.py`

`Path(__file__).resolve().parents[1]` finds the project folder no matter where the project is installed. Every other path is built from that folder. We write paths once here to avoid repeating strings and accidentally saving outputs in the wrong place. `TEST_MONTHS = 12` means the most recent year is reserved for honest evaluation. `RANDOM_STATE = 42` makes the model reproducible.

## 3. `src/data_processing.py`

`REQUIRED_COLUMNS` lists fields the analysis needs. `load_and_clean_data()` reads the CSV, checks missing columns, converts dates and numbers, removes duplicate months, sorts chronologically, fills small numeric gaps by interpolation, and rejects negative values. Cleaning is essential because models cannot learn reliably from invalid types or inconsistent records. `validate_totals()` confirms that origin groups and travel-purpose groups independently add to total arrivals.

## 4. `src/features.py`

Models need numeric clues called features. Year and `time_index` represent long-term movement. Month plus sine/cosine represent annual seasonality without treating December and January as far apart. `lag_1`, `lag_3`, `lag_6`, and `lag_12` mean arrivals 1, 3, 6, and 12 months earlier. Rolling means smooth temporary noise. Every rolling calculation is shifted by one month so the model never sees the answer it is supposed to predict; this prevents data leakage.

## 5. `src/forecasting.py`

`regression_metrics()` calculates MAE (average absolute error), RMSE (penalizes large mistakes), and MAPE (average percentage error). `evaluate_models()` keeps the latest 12 months as unseen test data and compares a seasonal-naive baseline against Random Forest. A baseline is necessary: a complicated model is useful only if it improves on a simple rule. Random Forest combines many decision trees and handles nonlinear seasonality without requiring advanced mathematics.

`recursive_forecast()` predicts one future month, adds that prediction to history, rebuilds lag features, and then predicts the following month. This is necessary because future months do not yet have actual lag values.

## 6. `src/visualization.py`

Each function creates only one chart. `fig.tight_layout()` prevents labels from being cut off, `savefig()` stores the result, and `plt.close()` releases memory. The trend plot shows long-term change, the box plot shows monthly seasonality, and the forecast plot compares recent history with expected future demand.

## 7. `scripts/generate_sample_data.py`

This creates reproducible, realistic demonstration data from 2014–2024. It includes seasonality, gradual growth, the 2015 disruption, the pandemic collapse, and gradual recovery. `default_rng(42)` makes the same dataset every time. The generated values are not official statistics; their purpose is to make the full project executable before an official dataset is obtained.

## 8. `scripts/run_analysis.py`

This is the analysis entry point. It loads and validates raw data, writes a clean dataset, and produces the historical and seasonal charts. The `if __name__ == "__main__"` line means `main()` runs when the file is executed directly but not when it is imported by another file.

## 9. `scripts/train_forecast.py`

This evaluates models first, then trains the final Random Forest on all available history, creates the next 12 predictions, saves the model with `joblib`, and exports metrics, test predictions, the forecast CSV, and a graph. Training on all history after evaluation gives the final forecasting model the maximum available information. The baseline can sometimes score better, especially after unusual recovery years; the project reports that result honestly instead of hiding it.

## 10. `app.py`

Streamlit changes ordinary Python into an interactive dashboard. The sidebar selects years; metrics summarize the selected period; charts show historical demand, source markets, forecasts, and model errors. The dashboard reads saved forecast files rather than retraining at every click, which keeps it fast.

## 11. `tests/test_pipeline.py`

Tests automatically check that valid category totals pass and that all expected model features are created. Tests help detect mistakes after code changes.

## 12. How to use official data

Download monthly international-arrival data from a credible source such as Nepal Tourism Board or the Department of Immigration. Rename or reshape its columns to match the table described in `README.md`, preserve one row per month, and replace the raw CSV. Record the exact source URL and download date in the report. Then rerun the analysis and forecast scripts.

## 13. Important academic limitations

Tourism demand is affected by disasters, pandemics, flight capacity, prices, exchange rates, policy, and global economic conditions. This model mainly learns historical trend and seasonality, so it cannot foresee sudden events. Predictions should be presented with this limitation and should not be called guaranteed values.
