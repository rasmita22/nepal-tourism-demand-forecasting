from pathlib import Path
import sys

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FORECAST_DATA, METRICS_DATA, MODEL_FILE, RAW_DATA, TEST_MONTHS, RANDOM_STATE, FIGURE_DIR
from src.data_processing import load_and_clean_data
from src.features import FEATURE_COLUMNS, add_time_features
from src.forecasting import evaluate_models, recursive_forecast
from src.visualization import save_forecast_plot
from sklearn.ensemble import RandomForestRegressor


def main():
    df = load_and_clean_data(RAW_DATA)
    _, metrics, comparison = evaluate_models(df, TEST_MONTHS, RANDOM_STATE)

    full = add_time_features(df).dropna(subset=FEATURE_COLUMNS)
    final_model = RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=2,
                                        random_state=RANDOM_STATE, n_jobs=-1)
    final_model.fit(full[FEATURE_COLUMNS], full["total_arrivals"])
    forecast = recursive_forecast(df, final_model, 12)

    FORECAST_DATA.parent.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(FORECAST_DATA, index=False)
    metrics.to_csv(METRICS_DATA, index=False)
    comparison.to_csv(FORECAST_DATA.parent / "test_predictions.csv", index=False)
    joblib.dump(final_model, MODEL_FILE)
    save_forecast_plot(df, forecast, FIGURE_DIR / "future_forecast.png")
    print(metrics.round(2).to_string(index=False))
    print(f"Forecast saved to {FORECAST_DATA}")


if __name__ == "__main__":
    main()

