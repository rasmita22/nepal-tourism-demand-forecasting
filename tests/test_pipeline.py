import pandas as pd

from src.data_processing import load_and_clean_data, validate_totals
from src.features import FEATURE_COLUMNS, add_time_features


def test_data_is_valid(tmp_path):
    path = tmp_path / "small.csv"
    pd.DataFrame({
        "date": ["2024-01-01"], "total_arrivals": [100],
        "india": [30], "china": [20], "usa": [10], "uk": [10], "other": [30],
        "holiday": [50], "trekking": [20], "business": [10], "other_purpose": [20],
        "avg_stay_days": [12], "tourism_receipts_usd_m": [0.08],
    }).to_csv(path, index=False)
    assert validate_totals(load_and_clean_data(path))


def test_features_have_expected_columns():
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    featured = add_time_features(pd.DataFrame({"date": dates, "total_arrivals": range(100, 124)}))
    assert set(FEATURE_COLUMNS).issubset(featured.columns)

