from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURE_DIR, PROCESSED_DATA, RAW_DATA
from src.data_processing import load_and_clean_data, validate_totals
from src.visualization import save_arrivals_trend, save_monthly_seasonality


def main():
    df = load_and_clean_data(RAW_DATA)
    if not validate_totals(df):
        raise ValueError("Origin or purpose categories do not match total arrivals.")
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA, index=False)
    save_arrivals_trend(df, FIGURE_DIR / "arrivals_trend.png")
    save_monthly_seasonality(df, FIGURE_DIR / "monthly_seasonality.png")
    print(f"Cleaned {len(df)} rows. Outputs saved under data/processed and reports/figures.")


if __name__ == "__main__":
    main()

