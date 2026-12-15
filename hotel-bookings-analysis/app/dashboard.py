"""Interactive hotel bookings dashboard.

    streamlit run app/dashboard.py
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from hotels.analysis import cancellation_by, kpis, monthly_profile, top_countries
from hotels.clean import MONTHS, clean, load_raw

st.set_page_config(page_title="Hotel bookings dashboard", page_icon="🏨", layout="wide")
COLORS = {"City Hotel": "#2a6fdb", "Resort Hotel": "#e8833a"}


@st.cache_data
def data() -> pd.DataFrame:
    df, _ = clean(load_raw())
    return df


try:
    df_all = data()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

# ---------------- filters ----------------
st.sidebar.title("🏨 Filters")
hotels = st.sidebar.multiselect("Hotel", sorted(df_all["hotel"].unique()), default=sorted(df_all["hotel"].unique()))
start, end = df_all["arrival_date"].min().date(), df_all["arrival_date"].max().date()
dates = st.sidebar.date_input("Arrival between", (start, end), min_value=start, max_value=end)
segments = st.sidebar.multiselect("Market segment", sorted(df_all["market_segment"].unique()))
customer = st.sidebar.multiselect("Customer type", sorted(df_all["customer_type"].unique()))
st.sidebar.caption("Data: 119k bookings, two hotels in Portugal, Jul 2015 – Aug 2017 (Antonio et al., 2019).")

df = df_all[df_all["hotel"].isin(hotels)]
if isinstance(dates, tuple) and len(dates) == 2:
    df = df[(df["arrival_date"].dt.date >= dates[0]) & (df["arrival_date"].dt.date <= dates[1])]
if segments:
    df = df[df["market_segment"].isin(segments)]
if customer:
    df = df[df["customer_type"].isin(customer)]

st.title("Hotel bookings: cancellations, prices and seasonality")
if df.empty:
    st.warning("No bookings match these filters.")
    st.stop()

k = kpis(df)
c = st.columns(5)
c[0].metric("Bookings", f"{k['bookings']:,}")
c[1].metric("Cancellation rate", f"{k['cancellation_rate']:.1%}")
c[2].metric("Avg daily rate (stays)", f"€{k['avg_daily_rate']:,.0f}")
c[3].metric("Avg nights (stays)", f"{k['avg_nights']:.1f}")
c[4].metric("Realised revenue", f"€{k['revenue'] / 1e6:,.2f}M")

tab1, tab2, tab3 = st.tabs(["Cancellations", "Seasonality & price", "Guests & channels"])

with tab1:
    left, right = st.columns(2)
    lt = cancellation_by(df, "lead_time_band").sort_index().reset_index()
    fig = px.bar(lt, x="lead_time_band", y="cancellation_rate", text_auto=".0%",
                 labels={"lead_time_band": "Days booked in advance", "cancellation_rate": "Cancellation rate"},
                 title="Cancellation rate by booking lead time", color_discrete_sequence=["#2a6fdb"])
    fig.update_yaxes(tickformat=".0%")
    left.plotly_chart(fig, width="stretch")

    seg = cancellation_by(df, "market_segment", min_bookings=50).reset_index()
    fig = px.bar(seg, x="cancellation_rate", y="market_segment", orientation="h", text_auto=".0%",
                 hover_data={"bookings": ":,"}, title="Cancellation rate by market segment (≥50 bookings)",
                 labels={"cancellation_rate": "Cancellation rate", "market_segment": ""},
                 color_discrete_sequence=["#2a6fdb"])
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    right.plotly_chart(fig, width="stretch")

    sr = cancellation_by(df, "total_of_special_requests").sort_index().reset_index()
    fig = px.bar(sr, x="total_of_special_requests", y="cancellation_rate", text_auto=".0%",
                 hover_data={"bookings": ":,"}, title="Guests with special requests cancel less",
                 labels={"total_of_special_requests": "Number of special requests", "cancellation_rate": "Cancellation rate"},
                 color_discrete_sequence=["#e8833a"])
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.info("Note: 'Non Refund' deposits show ~99% cancellations. 97% of them are Portuguese group / "
            "tour-operator bookings, so treat this as a data-quality question, not a causal effect.")

with tab2:
    m = monthly_profile(df)
    m["month"] = m["arrival_month"].astype(str).str[:3]
    m = m.sort_values("arrival_month")
    left, right = st.columns(2)
    fig = px.line(m, x="month", y="bookings_per_year", color="hotel", markers=True, color_discrete_map=COLORS,
                  title="Bookings per year by arrival month", labels={"bookings_per_year": "Bookings / year", "month": ""})
    left.plotly_chart(fig, width="stretch")
    fig = px.line(m, x="month", y="avg_daily_rate", color="hotel", markers=True, color_discrete_map=COLORS,
                  title="Average daily rate of stays (EUR)", labels={"avg_daily_rate": "EUR / night", "month": ""})
    right.plotly_chart(fig, width="stretch")
    st.caption("Bookings are divided by the number of years each month appears in the data, "
               "so July and August (three years) are not over-counted.")

with tab3:
    left, right = st.columns(2)
    tc = top_countries(df, 10).reset_index()
    fig = px.bar(tc, x="bookings", y="country", orientation="h", color="cancellation_rate",
                 color_continuous_scale="Blues", title="Top 10 countries (colour = cancellation rate)",
                 labels={"country": "", "cancellation_rate": "Cancel rate"})
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    left.plotly_chart(fig, width="stretch")
    seg = df.groupby("market_segment")["revenue"].sum().sort_values(ascending=False).reset_index()
    fig = px.pie(seg, names="market_segment", values="revenue", hole=0.5, title="Realised revenue by market segment")
    right.plotly_chart(fig, width="stretch")
