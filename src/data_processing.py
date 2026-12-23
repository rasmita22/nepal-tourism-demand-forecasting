import pandas as pd

REQUIRED_COLUMNS = {
    "date", "total_arrivals", "india", "china", "usa", "uk", "other",
    "holiday", "trekking", "business", "other_purpose", "avg_stay_days",
    "tourism_receipts_usd_m",
}


def load_and_clean_data(path):
    """Load, validate, sort, and clean the monthly tourism dataset."""
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    numeric_columns = list(REQUIRED_COLUMNS - {"date"})
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    df = df.drop_duplicates(subset="date").sort_values("date")
    df[numeric_columns] = df[numeric_columns].interpolate(limit_direction="both")
    df = df.dropna(subset=["date", "total_arrivals"]).reset_index(drop=True)

    if (df[numeric_columns] < 0).any().any():
        raise ValueError("Numeric tourism values cannot be negative.")
    return df


def validate_totals(df, tolerance=2):
    """Check whether category totals agree with total arrivals (rounding allowed)."""
    origins = df[["india", "china", "usa", "uk", "other"]].sum(axis=1)
    purposes = df[["holiday", "trekking", "business", "other_purpose"]].sum(axis=1)
    return bool(
        ((origins - df["total_arrivals"]).abs() <= tolerance).all()
        and ((purposes - df["total_arrivals"]).abs() <= tolerance).all()
    )

