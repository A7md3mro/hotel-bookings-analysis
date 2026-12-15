# Hotel Bookings Analysis: why guests cancel and when hotels earn

Exploratory data analysis of **119,390 hotel bookings** (a city hotel and a resort hotel in Portugal, 2015–2017), plus an interactive Streamlit dashboard.

The analysis answers eight business questions about cancellations, pricing, seasonality and sales channels. It uses transparent data cleaning, statistical tests with effect sizes, and a clear account of two traps in the data.

**The full analysis is in [notebooks/analysis.ipynb](notebooks/analysis.ipynb).**

![Seasonality](reports/figures/04_seasonality.png)

## Key findings

| # | Finding | So what? |
|---|---|---|
| 1 | **37%** of bookings are cancelled: City Hotel 42%, Resort Hotel 28% | Plan capacity on expected stays, not bookings |
| 2 | Cancellation rises from **10%** (booked within a week) to **68%** (booked over a year ahead) | Firmer terms or reminders for long-lead bookings |
| 3 | Guests with a special request cancel half as often (22% vs 48%); past cancellers cancel again **92%** of the time | Cheap signals for overbooking and reminder policies |
| 4 | Resort prices rise almost **4×** from winter (49 €) to August (181 €); the city hotel is busiest April–June and September–October | Two different revenue models |
| 5 | Online travel agents bring **53%** of realised revenue; direct bookings have the lowest cancellation rate (15%) | Grow the direct channel |
| 6 | Portugal is 41% of bookings and has the highest cancellation rate (57%) | Home-market bookings need a closer look |

![Lead time](reports/figures/02_cancellation_by_lead_time.png)

![Behaviour signals](reports/figures/03_behaviour_signals.png)

### Two traps I found in the data

1. **The non-refundable paradox.** Non-refundable bookings are cancelled **99.4%** of the time, against 28% without a deposit. Read naively, deposits *cause* cancellations. In fact 97% of these bookings are Portuguese group or tour-operator bookings, so this is a booking practice or data-recording issue to check with the hotel, not a causal effect.
2. **Data leakage.** Guests assigned a different room than they reserved cancel only 5% of the time. Rooms are re-assigned *at check-in*, so only guests who arrived can have one. The column records something that happens *after* the outcome, and a cancellation model that used it would fail in production.

## Methods

**Cleaning.** Every removed or filled row is counted and reported:
- 182 erroneous rows removed (zero guests, a negative price, one price of 5,400 €);
- missing agent and company values turned into explicit categories;
- 31,980 identical rows kept: the data has no booking ID, so they are most likely group bookings. This judgement call is stated openly.

**Seasonality.** Bookings are divided by the number of years each month appears in the data. The data runs July 2015 to August 2017, so raw counts would over-weight summer.

**Statistics.**
- Mann-Whitney U test with rank-biserial effect size for lead time: r = 0.38.
- χ² test with Cramér's V for deposit type: V = 0.48.

With 119k rows almost everything is "significant", so effect sizes are reported alongside p-values.

## Dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard has:
- filters for hotel, arrival dates, market segment and customer type;
- KPI cards: bookings, cancellation rate, average daily rate, nights and realised revenue;
- interactive charts for cancellations, seasonality and price, and guests and channels.

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[viz,app,dev]"

python scripts/download_data.py        # data/raw/hotels.csv (row count verified)
python scripts/build_notebook.py       # re-runs the analysis notebook and figures
streamlit run app/dashboard.py
pytest                                 # tests for cleaning, metrics and statistics
```

## Project layout

```
src/hotels/clean.py        loading, cleaning rules (with a report), feature engineering
src/hotels/analysis.py     KPIs, cancellation tables, seasonality, statistical tests
notebooks/analysis.ipynb   the analysis, with narrative and outputs
scripts/build_notebook.py  notebook source; rebuilds and executes it
app/dashboard.py           Streamlit dashboard
reports/figures/           exported charts
tests/                     pytest suite (synthetic data, runs in CI)
```

## Data

N. Antonio, A. de Almeida and L. Nunes, "Hotel booking demand datasets", *Data in Brief* 22 (2019), via the [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11) project.

**Limitations:** two hotels in one country, before COVID-19. The associations reported here are not causal effects.
