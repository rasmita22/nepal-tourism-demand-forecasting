import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.features import FEATURE_COLUMNS, add_time_features


def regression_metrics(actual, predicted):
    """Return understandable error measures; lower values are better."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    nonzero = actual != 0
    mape = np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE_percent": mape}


def evaluate_models(df, test_months=12, random_state=42):
    """Use a time-based split and compare baseline and random-forest forecasts."""
    featured = add_time_features(df).dropna(subset=FEATURE_COLUMNS)
    train, test = featured.iloc[:-test_months], featured.iloc[-test_months:]
    if len(train) < 24:
        raise ValueError("At least 48 monthly rows are recommended for reliable training.")

    model = RandomForestRegressor(
        n_estimators=400, max_depth=8, min_samples_leaf=2,
        random_state=random_state, n_jobs=-1,
    )
    model.fit(train[FEATURE_COLUMNS], train["total_arrivals"])
    rf_prediction = model.predict(test[FEATURE_COLUMNS])
    baseline_prediction = test["lag_12"].to_numpy()

    metrics = pd.DataFrame([
        {"model": "Seasonal naive", **regression_metrics(test["total_arrivals"], baseline_prediction)},
        {"model": "Random forest", **regression_metrics(test["total_arrivals"], rf_prediction)},
    ])
    comparison = test[["date", "total_arrivals"]].copy()
    comparison["seasonal_naive"] = baseline_prediction
    comparison["random_forest"] = rf_prediction
    return model, metrics, comparison


def recursive_forecast(df, model, months=12):
    """Forecast one month at a time, feeding each prediction into later lags."""
    history = df[["date", "total_arrivals"]].copy().sort_values("date")
    forecasts = []
    for _ in range(months):
        next_date = history["date"].max() + pd.offsets.MonthBegin(1)
        next_row = pd.DataFrame({"date": [next_date], "total_arrivals": [np.nan]})
        candidate = pd.concat([history, next_row], ignore_index=True)
        featured = add_time_features(candidate).iloc[[-1]]
        prediction = max(0, float(model.predict(featured[FEATURE_COLUMNS])[0]))
        history.loc[len(history)] = [next_date, prediction]
        forecasts.append({"date": next_date, "forecast_arrivals": round(prediction)})
    return pd.DataFrame(forecasts)

