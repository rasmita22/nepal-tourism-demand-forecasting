"""Generate reproducible demonstration data. It is not an official dataset."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import RAW_DATA


def split_integer(total, shares):
    values = np.floor(total * np.asarray(shares)).astype(int)
    values[-1] += total - values.sum()
    return values


def generate():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2014-01-01", "2024-12-01", freq="MS")
    seasonal = {1: .82, 2: .95, 3: 1.18, 4: 1.12, 5: .91, 6: .70,
                7: .64, 8: .72, 9: 1.03, 10: 1.38, 11: 1.25, 12: 1.02}
    rows = []
    for i, date in enumerate(dates):
        base = 70000 * (1.025 ** (i / 12)) * seasonal[date.month]
        if date.year == 2015 and date.month >= 4:
            base *= .55 if date.month <= 8 else .75
        if date.year == 2020 and date.month >= 3:
            base *= .04
        if date.year == 2021:
            base *= .10 if date.month <= 6 else .22
        if date.year == 2022:
            base *= .48 + .035 * date.month
        if date.year == 2023:
            base *= .88
        total = max(500, round(base * rng.normal(1, .055)))
        origin = split_integer(total, [.27, .13, .10, .06, .44])
        purpose = split_integer(total, [.55, .18, .10, .17])
        avg_stay = round(max(5, rng.normal(13.0, .8)), 1)
        receipts = round(total * avg_stay * rng.normal(62, 4) / 1_000_000, 2)
        rows.append([date.date(), total, *origin, *purpose, avg_stay, receipts])
    columns = ["date", "total_arrivals", "india", "china", "usa", "uk", "other",
               "holiday", "trekking", "business", "other_purpose", "avg_stay_days",
               "tourism_receipts_usd_m"]
    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(RAW_DATA, index=False)
    print(f"Created {RAW_DATA}")


if __name__ == "__main__":
    generate()

