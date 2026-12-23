import numpy as np


def add_time_features(df):
    """Create calendar, lag, and rolling features without using future values."""
    result = df.copy().sort_values("date")
    result["year"] = result["date"].dt.year
    result["month"] = result["date"].dt.month
    result["time_index"] = np.arange(len(result))
    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)
    for lag in (1, 3, 6, 12):
        result[f"lag_{lag}"] = result["total_arrivals"].shift(lag)
    result["rolling_mean_3"] = result["total_arrivals"].shift(1).rolling(3).mean()
    result["rolling_mean_12"] = result["total_arrivals"].shift(1).rolling(12).mean()
    return result


FEATURE_COLUMNS = [
    "year", "month", "time_index", "month_sin", "month_cos",
    "lag_1", "lag_3", "lag_6", "lag_12", "rolling_mean_3", "rolling_mean_12",
]

