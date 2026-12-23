import pandas as pd
import streamlit as st

from src.config import FORECAST_DATA, METRICS_DATA, RAW_DATA
from src.data_processing import load_and_clean_data

st.set_page_config(page_title="Nepal Tourism Forecast", page_icon="🏔️", layout="wide")
st.title("🏔️ Nepal Tourism Demand Forecasting")
st.caption("Educational dashboard using realistic demonstration data")

df = load_and_clean_data(RAW_DATA)
years = sorted(df["date"].dt.year.unique())
selected_years = st.sidebar.slider("Year range", int(min(years)), int(max(years)), (int(min(years)), int(max(years))))
filtered = df[df["date"].dt.year.between(*selected_years)]

c1, c2, c3 = st.columns(3)
c1.metric("Total arrivals", f"{filtered['total_arrivals'].sum():,.0f}")
c2.metric("Average monthly arrivals", f"{filtered['total_arrivals'].mean():,.0f}")
c3.metric("Average stay", f"{filtered['avg_stay_days'].mean():.1f} days")

st.subheader("Historical monthly demand")
st.line_chart(filtered.set_index("date")["total_arrivals"])

st.subheader("Main source markets")
markets = filtered[["india", "china", "usa", "uk", "other"]].sum().sort_values(ascending=False)
st.bar_chart(markets)

if FORECAST_DATA.exists():
    forecast = pd.read_csv(FORECAST_DATA, parse_dates=["date"])
    st.subheader("Next 12 months")
    st.line_chart(forecast.set_index("date")["forecast_arrivals"])
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    st.subheader("Model evaluation")
    st.dataframe(pd.read_csv(METRICS_DATA).round(2), use_container_width=True, hide_index=True)
else:
    st.info("Run `python scripts/train_forecast.py` to generate the forecast and metrics.")

st.warning("These values are demonstration data and must not be presented as official Nepal tourism statistics.")

