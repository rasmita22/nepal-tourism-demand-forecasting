from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "nepal_tourism_monthly.csv"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "tourism_clean.csv"
FORECAST_DATA = PROJECT_ROOT / "data" / "processed" / "future_forecast.csv"
METRICS_DATA = PROJECT_ROOT / "data" / "processed" / "model_metrics.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "tourism_model.joblib"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
TEST_MONTHS = 12
RANDOM_STATE = 42

