import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import FORECAST_DATA, METRICS_DATA, RAW_DATA
from src.data_processing import load_and_clean_data
from src.features import FEATURE_COLUMNS, add_time_features
from src.forecasting import evaluate_models, recursive_forecast
from src.config import RANDOM_STATE, TEST_MONTHS
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Nepal Tourism | Forecast Lab", page_icon="🏔️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--ink:#15241f;--muted:#738078;--green:#245e49;--lime:#d7f278;--paper:#f8f8f4;--line:#e6e9e2}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}.stApp{background:var(--paper)}.block-container{padding-top:2.1rem;max-width:1380px}[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
.brand{font-family:Manrope,sans-serif;font-weight:800;font-size:20px;letter-spacing:-.8px;padding:12px 4px 26px}.brand span{color:var(--green)}.eyebrow{text-transform:uppercase;letter-spacing:2px;font-size:11px;font-weight:700;color:var(--green)}
.hero{background:linear-gradient(120deg,#173a30,#245e49 63%,#3d795f);border-radius:22px;padding:42px 44px;color:white;position:relative;overflow:hidden;margin:8px 0 24px}.hero:after{content:'NEPAL';position:absolute;right:14px;bottom:-60px;color:rgba(255,255,255,.055);font:800 150px Manrope,sans-serif;letter-spacing:-12px}.hero h1{color:white;font:800 42px/1.12 Manrope,sans-serif;letter-spacing:-1.8px;max-width:690px;margin:12px 0}.hero p{color:#d7e8df;font-size:16px;max-width:610px;margin:0}.pill{display:inline-block;background:var(--lime);color:#19372b;border-radius:20px;padding:6px 11px;font-size:11px;font-weight:700;letter-spacing:.6px}
.section-title{font:800 22px Manrope,sans-serif;letter-spacing:-.5px;margin:26px 0 4px}.subtle{color:var(--muted);font-size:13px;margin-bottom:16px}.insight{background:white;border:1px solid var(--line);border-radius:15px;padding:18px 20px;height:100%}.insight b{font:700 15px Manrope,sans-serif}.insight p{font-size:13px;color:var(--muted);margin:7px 0 0}.notice{border-radius:12px;background:#f0f2e7;border:1px solid #e6e9d2;padding:12px 15px;color:#4c5742;font-size:12px}
div[data-testid="stMetric"]{background:white;border:1px solid var(--line);padding:17px 18px;border-radius:14px}div[data-testid="stMetricLabel"]{font-size:12px;color:var(--muted)}div[data-testid="stMetricValue"]{font-family:Manrope,sans-serif;font-weight:800}h2,h3{font-family:Manrope,sans-serif!important}.stPlotlyChart{background:white;border:1px solid var(--line);border-radius:15px;padding:8px}
</style>""", unsafe_allow_html=True)

df = load_and_clean_data(RAW_DATA)
if FORECAST_DATA.exists() and METRICS_DATA.exists():
    forecast = pd.read_csv(FORECAST_DATA, parse_dates=["date"])
    metrics = pd.read_csv(METRICS_DATA)
else:
    _, metrics, _ = evaluate_models(df, TEST_MONTHS, RANDOM_STATE)
    training = add_time_features(df).dropna(subset=FEATURE_COLUMNS)
    model = RandomForestRegressor(
        n_estimators=400, max_depth=8, min_samples_leaf=2,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    model.fit(training[FEATURE_COLUMNS], training["total_arrivals"])
    forecast = recursive_forecast(df, model, months=12)
pages = ["Overview", "Explore data", "Forecast", "Methodology"]
with st.sidebar:
    st.markdown('<div class="brand">HIMAL<span>AYA</span> / LAB</div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">PROJECT NAVIGATION</div>', unsafe_allow_html=True)
    page = st.radio("Pages", pages, label_visibility="collapsed")
    st.divider()
    st.markdown("**Nepal Tourism Demand**")
    st.caption("A forecasting and data storytelling project")
    st.markdown("---")
    st.caption("Built with Python · Pandas · Scikit-learn · Streamlit")

green = "#245e49"
if page == "Overview":
    st.markdown('<div class="hero"><span class="pill">DATA SCIENCE PORTFOLIO · 2025</span><h1>Reading the rhythm of Nepal’s tourism.</h1><p>An interactive look at monthly arrivals, source markets, and a 12-month demand forecast—built to make the analysis clear and the assumptions visible.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">THE PROJECT AT A GLANCE</div>', unsafe_allow_html=True)
    latest = int(df["date"].dt.year.max())
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Monthly records", f"{len(df):,}");c2.metric("Historical coverage", f"{df.date.dt.year.min()}–{latest}");c3.metric("Forecast horizon", "12 months")
    best=metrics.loc[metrics.MAE.idxmin()];c4.metric("Best test MAE", f"{best.MAE:,.0f}", best.model)
    st.markdown('<div class="section-title">From arrival records to a practical forecast</div><div class="subtle">A reproducible workflow that compares a machine learning model with a simple seasonal benchmark.</div>', unsafe_allow_html=True)
    a,b=st.columns([1.55,1])
    with a:
        hist=df.groupby("date",as_index=False)["total_arrivals"].sum();fig=px.area(hist,x="date",y="total_arrivals",labels={"date":"","total_arrivals":"Arrivals"});fig.update_traces(line_color=green,fillcolor="rgba(36,94,73,.12)",line_width=2);fig.update_layout(height=330,margin=dict(l=15,r=15,t=15,b=10),paper_bgcolor="white",plot_bgcolor="white",font_color="#738078",yaxis_tickformat=",",showlegend=False);fig.update_xaxes(showgrid=False);fig.update_yaxes(gridcolor="#edf0eb")
        st.markdown("**Monthly arrivals · historical series**");st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
    with b:
        st.markdown('<div class="insight"><b>What this project does</b><p>Validates the monthly dataset, explores demand patterns, and evaluates two approaches on the latest 12 months.</p></div>',unsafe_allow_html=True);st.write("")
        st.markdown('<div class="insight"><b>What the comparison says</b><p>The seasonal-naive benchmark has lower test error than Random Forest in this run. A more complex model is not automatically a better forecast.</p></div>',unsafe_allow_html=True);st.write("")
        st.markdown('<div class="notice">Demonstration dataset: values are synthetic and are not official Nepal tourism statistics.</div>',unsafe_allow_html=True)
elif page == "Explore data":
    st.markdown('<div class="eyebrow">01 / DATA EXPLORER</div>',unsafe_allow_html=True);st.title("Explore the arrival patterns");st.caption("Filter the historical series and inspect how demand is distributed across source markets and travel purposes.")
    years=sorted(df.date.dt.year.unique());selected=st.slider("Year range",int(years[0]),int(years[-1]),(int(years[0]),int(years[-1])));view=df[df.date.dt.year.between(*selected)]
    m1,m2,m3=st.columns(3);m1.metric("Arrivals in range",f"{view.total_arrivals.sum():,.0f}");m2.metric("Monthly average",f"{view.total_arrivals.mean():,.0f}");m3.metric("Average stay",f"{view.avg_stay_days.mean():.1f} days")
    left,right=st.columns(2)
    with left:
        st.markdown("**Arrival trend**");f=px.line(view,x="date",y="total_arrivals",labels={"date":"","total_arrivals":"Arrivals"});f.update_traces(line_color=green);f.update_layout(height=350,margin=dict(l=10,r=10,t=15,b=10),paper_bgcolor="white",plot_bgcolor="white");f.update_xaxes(showgrid=False);f.update_yaxes(gridcolor="#edf0eb",tickformat=",");st.plotly_chart(f,use_container_width=True,config={"displayModeBar":False})
    with right:
        st.markdown("**Source market mix**");cols=["india","china","usa","uk","other"];mk=view[cols].sum().sort_values(ascending=True).rename_axis("Market").reset_index(name="Arrivals");mk.Market=mk.Market.str.title();f=px.bar(mk,x="Arrivals",y="Market",orientation="h",text_auto=".2s",color_discrete_sequence=[green]);f.update_layout(height=350,margin=dict(l=10,r=20,t=15,b=10),paper_bgcolor="white",plot_bgcolor="white",showlegend=False);f.update_xaxes(showgrid=True,gridcolor="#edf0eb");f.update_yaxes(title="",showgrid=False);st.plotly_chart(f,use_container_width=True,config={"displayModeBar":False})
    purposes=["holiday","trekking","business","other_purpose"];mix=view[purposes].sum().sort_values(ascending=False).rename_axis("Purpose").reset_index(name="Arrivals");mix.Purpose=mix.Purpose.str.replace("_"," ").str.title();st.markdown("**Travel purpose mix**");f=px.pie(mix,names="Purpose",values="Arrivals",hole=.62,color_discrete_sequence=[green,"#85aa8a","#d7f278","#d9ded4"]);f.update_layout(height=360,margin=dict(l=10,r=10,t=15,b=10),paper_bgcolor="white",legend_title="");st.plotly_chart(f,use_container_width=True,config={"displayModeBar":False})
elif page == "Forecast":
    st.markdown('<div class="eyebrow">02 / MODEL OUTPUT</div>',unsafe_allow_html=True);st.title("A 12-month view ahead");st.caption("Saved Random Forest projections alongside holdout model evaluation.")
    start=df.date.max();joined=pd.concat([df[["date","total_arrivals"]].rename(columns={"total_arrivals":"Arrivals"}).tail(24),forecast.rename(columns={"forecast_arrivals":"Arrivals"})],ignore_index=True)
    f=go.Figure();f.add_trace(go.Scatter(x=joined.date.iloc[:24],y=joined.Arrivals.iloc[:24],name="Historical",mode="lines",line=dict(color="#9aa69d",width=2)));f.add_trace(go.Scatter(x=forecast.date,y=forecast.forecast_arrivals,name="Forecast",mode="lines+markers",line=dict(color=green,width=3),marker=dict(size=6),fill="tozeroy",fillcolor="rgba(36,94,73,.08)"));f.add_vline(x=start.timestamp()*1000,line_dash="dot",line_color="#b6beb8");f.update_layout(height=400,margin=dict(l=15,r=15,t=25,b=10),paper_bgcolor="white",plot_bgcolor="white",yaxis_title="Arrivals",xaxis_title="",legend=dict(orientation="h",y=1.08));f.update_xaxes(showgrid=False);f.update_yaxes(gridcolor="#edf0eb",tickformat=",");st.plotly_chart(f,use_container_width=True,config={"displayModeBar":False})
    st.markdown("**Holdout performance · latest 12 months**");display=metrics.rename(columns={"model":"Model","MAE":"MAE (arrivals)","RMSE":"RMSE (arrivals)","MAPE_percent":"MAPE (%)"}).copy();st.dataframe(display.style.format({"MAE (arrivals)":"{:,.0f}","RMSE (arrivals)":"{:,.0f}","MAPE (%)":"{:.1f}%"}),use_container_width=True,hide_index=True)
    st.markdown('<div class="notice">The seasonal-naive baseline scores better on this holdout set. The plotted future series is the saved Random Forest output; treat it as an educational projection, not an official outlook.</div>',unsafe_allow_html=True)
    with st.expander("View monthly forecast values"):st.dataframe(forecast.rename(columns={"date":"Month","forecast_arrivals":"Forecast arrivals"}),use_container_width=True,hide_index=True)
else:
    st.markdown('<div class="eyebrow">03 / HOW IT WORKS</div>',unsafe_allow_html=True);st.title("Methodology & project notes");st.caption("A transparent walkthrough of the data pipeline, evaluation design, and project limitations.")
    st.markdown('<div class="section-title">The workflow</div>',unsafe_allow_html=True);cols=st.columns(4)
    for col,num,title,desc in zip(cols,["01","02","03","04"],["Prepare","Explore","Evaluate","Forecast"],["Clean dates, validate totals, and prepare monthly records.","Study long-term movement, source markets, and seasonal patterns.","Hold out the latest year and compare two model approaches.","Train on available history and produce the next 12 months."]):
        with col:st.markdown(f'<div class="insight"><span class="eyebrow">STEP {num}</span><br><b>{title}</b><p>{desc}</p></div>',unsafe_allow_html=True)
    st.markdown('<div class="section-title">Models and evaluation</div>',unsafe_allow_html=True);st.markdown("**Seasonal naive** repeats each month’s arrivals from the previous year. **Random Forest** uses calendar signals, lagged arrivals, and rolling averages. Both are scored on the same final 12-month holdout using MAE, RMSE, and MAPE. The seasonal-naive approach performs better on this dataset, which is why both scores remain visible.")
    st.markdown('<div class="section-title">Limitations & responsible use</div>',unsafe_allow_html=True);st.markdown('<div class="notice"><b>Demonstration data, not official statistics.</b> The included values are realistic synthetic data created for this project. Sudden events, policy changes, transport capacity, and economic conditions are not explicitly modeled. Forecasts are educational estimates and should not be used as guaranteed predictions.</div>',unsafe_allow_html=True)
    st.markdown('<div class="section-title">Project stack</div><div class="subtle">Python · Pandas · NumPy · Scikit-learn · Plotly · Streamlit</div>',unsafe_allow_html=True);st.download_button("Download cleaned monthly dataset",df.to_csv(index=False).encode("utf-8"),"nepal_tourism_cleaned.csv","text/csv")
st.markdown("<br><div style='border-top:1px solid #e6e9e2;padding:14px 2px;color:#849087;font-size:11px'>HIMALAYA / LAB · NEPAL TOURISM DEMAND FORECASTING · PORTFOLIO PROJECT</div>",unsafe_allow_html=True)
