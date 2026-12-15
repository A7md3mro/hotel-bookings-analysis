"""Build notebooks/analysis.ipynb from the cells below, then execute it so outputs are saved.

    python scripts/build_notebook.py

Keeping the notebook source in a script makes it easy to review and re-generate.
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

cells = [
md("""# Hotel bookings: why do guests cancel, and when do hotels earn the most?

**Data:** 119,390 bookings for a city hotel and a resort hotel in Portugal, July 2015 to August 2017
(Antonio, Almeida & Nunes, *Hotel booking demand datasets*, Data in Brief, 2019).

**Questions**
1. How many bookings are cancelled, and does it differ between the two hotels?
2. Does booking far in advance make a cancellation more likely?
3. Do deposits protect the hotel from cancellations?
4. Which guest behaviours signal a booking that will be kept?
5. When is the busy season, and how do prices follow demand?
6. Where do guests come from?
7. Which sales channels bring the revenue?
8. A trap: which "predictor" of cancellation is actually data leakage?"""),
code("""import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from hotels.analysis import cancellation_by, chi_square, kpis, lead_time_difference, monthly_profile, top_countries
from hotels.clean import MONTHS, clean, load_raw

FIG = '../reports/figures/'
sns.set_theme(style='whitegrid', font_scale=0.95)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold'})
HOTEL_COLORS = {'City Hotel': '#2a6fdb', 'Resort Hotel': '#e8833a'}
pd.set_option('display.float_format', '{:,.3f}'.format)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG + name, bbox_inches='tight')"""),
md("## 1. Load and clean\n\nEvery removed or filled row is counted, so nothing is hidden."),
code("""raw = load_raw()
df, report = clean(raw)
print(report.as_markdown())"""),
md("""**Decisions**
- Bookings with zero guests, a negative price, or a price of 5,400 (the next highest is about 510) are errors and are removed: 182 rows, 0.15%.
- Missing `agent` / `company` mean the booking came without one, so they become explicit categories, not missing values.
- The data has no booking ID, so 31,980 identical rows cannot be proven to be duplicates. Identical group bookings are expected, so they are **kept**. This is a judgement call and is stated here openly."""),
code("""pd.Series(kpis(df)).to_frame('value')"""),
md("## 2. How many bookings are cancelled?"),
code("""by_hotel = cancellation_by(df, 'hotel')
fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(by_hotel.index, by_hotel['cancellation_rate'], color=[HOTEL_COLORS[h] for h in by_hotel.index])
for i, (rate, n) in enumerate(zip(by_hotel['cancellation_rate'], by_hotel['bookings'])):
    ax.text(rate + 0.01, i, f'{rate:.0%}  of {n:,} bookings', va='center')
ax.set_xlim(0, 0.6); ax.xaxis.set_major_formatter('{x:.0%}')
ax.set_title('More than 1 in 3 bookings is cancelled')
save(fig, '01_cancellation_by_hotel.png')
by_hotel"""),
md("**37% of all bookings are cancelled**: 42% at the City Hotel and 28% at the Resort Hotel. For revenue planning, a booking is far from a guaranteed stay."),
md("## 3. Does booking far ahead make a cancellation more likely?"),
code("""lt = cancellation_by(df, 'lead_time_band').sort_index()
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.bar(lt.index.astype(str), lt['cancellation_rate'], color='#2a6fdb')
ax.bar_label(ax.containers[0], labels=[f'{r:.0%}' for r in lt['cancellation_rate']], padding=2)
ax.yaxis.set_major_formatter('{x:.0%}'); ax.set_ylabel('Cancellation rate'); ax.set_xlabel('Days between booking and arrival')
ax.set_title('The earlier the booking, the more likely it is cancelled')
save(fig, '02_cancellation_by_lead_time.png')
lead_time_difference(df)"""),
md("""Cancellation rises steadily with lead time: **10% for last-week bookings, 68% for bookings made over a year ahead**.
A one-sided Mann-Whitney U test confirms cancelled bookings were made further in advance (median 113 vs 45 days, p < 0.001) with a medium effect size (rank-biserial r = 0.38).
*Statistical significance alone means little with 119k rows; the effect size is what matters.*"""),
md("## 4. Do deposits protect the hotel? A paradox"),
code("""cancellation_by(df, 'deposit_type')"""),
code("""chi_square(df, 'deposit_type')"""),
md("""Non-refundable bookings are cancelled **99.4%** of the time, against 28% for bookings without a deposit, and the association is strong (Cramér's V = 0.48).
Taken at face value, this says asking for a non-refundable deposit *causes* cancellations, which makes no business sense. Who makes these bookings?"""),
code("""nr = df[df['deposit_type'] == 'Non Refund']
pd.DataFrame({'share of non-refundable bookings': pd.concat([
    nr['market_segment'].value_counts(normalize=True).head(3),
    nr['country'].value_counts(normalize=True).head(1)])})"""),
md("""**97% of non-refundable bookings come from Portugal, and 97% are group or tour-operator bookings.** This looks like a specific booking practice, or a recording issue, such as block reservations by agencies that are released later, not individual guests losing money.
**Conclusion:** deposit type should not be read as a cause. It needs to be checked with the hotel before anyone acts on it. Treat it as a data-quality question, not an insight."""),
md("## 5. Which guest behaviours signal a booking that will be kept?"),
code("""prev = df.assign(previous_cancellation=df['previous_cancellations'] > 0)
signals = pd.concat({
    'special requests': cancellation_by(df, 'total_of_special_requests').sort_index(),
    'repeat guest': cancellation_by(df, 'is_repeated_guest').sort_index(),
    'cancelled before': cancellation_by(prev, 'previous_cancellation').sort_index(),
})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, (name, t) in zip(axes, [('Special requests', signals.loc['special requests']),
                                ('Repeat guest (0 = no, 1 = yes)', signals.loc['repeat guest']),
                                ('Has cancelled before (0 = no, 1 = yes)', signals.loc['cancelled before'])]):
    ax.bar(t.index.astype(str), t['cancellation_rate'], color='#2a6fdb')
    ax.bar_label(ax.containers[0], labels=[f'{r:.0%}' for r in t['cancellation_rate']], padding=2, fontsize=8)
    ax.set_title(name); ax.yaxis.set_major_formatter('{x:.0%}')
axes[0].set_ylabel('Cancellation rate')
fig.suptitle('Engaged guests keep their bookings; past cancellers cancel again', fontweight='bold')
save(fig, '03_behaviour_signals.png')
signals"""),
md("""- Guests who make **any special request** cancel about half as often (22% vs 48%): a request signals a real plan.
- **Repeat guests** cancel 15% of the time vs 38% for new guests.
- Guests who **cancelled before** cancel again **92%** of the time (6,479 bookings).

These are cheap, available-at-booking-time signals that a hotel could use to target confirmation reminders or overbooking limits."""),
md("## 6. When is the busy season, and how do prices follow demand?"),
code("""m = monthly_profile(df)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for hotel, g in m.groupby('hotel'):
    g = g.sort_values('arrival_month')
    axes[0].plot(g['arrival_month'].astype(str).str[:3], g['bookings_per_year'], marker='o', label=hotel, color=HOTEL_COLORS[hotel])
    axes[1].plot(g['arrival_month'].astype(str).str[:3], g['avg_daily_rate'], marker='o', label=hotel, color=HOTEL_COLORS[hotel])
axes[0].set_title('Bookings per year by arrival month'); axes[0].set_ylabel('bookings / year')
axes[1].set_title('Average daily rate of stays (EUR)'); axes[1].set_ylabel('EUR per night')
axes[0].legend(frameon=False)
save(fig, '04_seasonality.png')
m.pivot(index='arrival_month', columns='hotel', values='avg_daily_rate').round(1)"""),
md("""*Bookings are divided by the number of years each month appears. The data runs July 2015 to August 2017, so raw counts would over-weight July and August.*

- **City Hotel:** demand is highest from **April to June and in September–October**, and prices move in a narrow band (82–121 EUR).
- **Resort Hotel:** demand varies less, but **prices nearly quadruple in summer** (49 EUR in January, 181 EUR in August). This is classic seasonal pricing.
- The two hotels make money in different ways: the city hotel through volume across the year, the resort through summer prices."""),
md("## 7. Where do guests come from?"),
code("""tc = top_countries(df, 8)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(tc.index[::-1], tc['bookings'][::-1], color='#c3cfe0')
for i, (n, r) in enumerate(zip(tc['bookings'][::-1], tc['cancellation_rate'][::-1])):
    ax.text(n, i, f'  {n:,}  ({r:.0%} cancelled)', va='center', fontsize=8)
ax.set_title('Top countries by bookings'); ax.set_xlabel('bookings'); ax.set_xlim(0, tc['bookings'].max() * 1.35)
save(fig, '05_top_countries.png')
tc"""),
md("""Portugal (the home market) makes up **41% of bookings** and also has by far the highest cancellation rate (**57%**), partly the non-refundable group bookings from section 4.
International guests (UK, France, Spain, Germany) cancel only 17–25% of the time."""),
md("## 8. Which channels bring the revenue?"),
code("""seg = df.groupby('market_segment').agg(bookings=('hotel', 'size'), cancellation_rate=('is_canceled', 'mean'),
                                       revenue=('revenue', 'sum'))
seg['revenue_share'] = seg['revenue'] / seg['revenue'].sum()
seg = seg.sort_values('revenue', ascending=False)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.bar(seg.index, seg['revenue_share'], color='#2a6fdb')
ax.bar_label(ax.containers[0], labels=[f'{s:.0%}' for s in seg['revenue_share']], padding=2)
ax.yaxis.set_major_formatter('{x:.0%}'); ax.set_title('Share of realised revenue by market segment')
plt.setp(ax.get_xticklabels(), rotation=25, ha='right')
save(fig, '06_revenue_by_segment.png')
seg"""),
md("""**Online travel agents bring 53% of realised revenue.** Group bookings are 17% of bookings but only 7% of revenue, because 61% of them are cancelled.
Direct bookings are only 11% of bookings but bring 16% of revenue, with a low 15% cancellation rate: the most reliable channel to grow."""),
md("## 9. A trap: data leakage"),
code("""cancellation_by(df, 'got_reserved_room')"""),
md("""Guests who were assigned a different room from the one they reserved cancel only **5%** of the time, against 42% for the others.
This looks like a strong predictor, but it is **leakage**: rooms are re-assigned at **check-in**, so only guests who actually arrived can have a different room. The column records what happened *after* the outcome.
The same applies to `reservation_status` (it *is* the outcome) and possibly `booking_changes` (it may be updated up to arrival; check how it is recorded before using it).
**Any cancellation model must exclude these columns, or it will look great in testing and fail in production.**"""),
md("""## Summary

| # | Finding | So what? |
|---|---|---|
| 1 | 37% of bookings are cancelled (City 42%, Resort 28%) | Plan capacity on expected stays, not bookings |
| 2 | Cancellation rises from 10% (booked within a week) to 68% (over a year ahead) | Firmer terms or reminders for long-lead bookings |
| 3 | "Non-refundable" bookings are 99% cancelled: 97% Portuguese groups | A data-quality or contract question, not a causal insight |
| 4 | Special requests, repeat stays → fewer cancellations; past cancellers cancel again 92% | Cheap signals for overbooking and reminder policies |
| 5 | Resort prices nearly 4× from winter to summer; the city hotel is busiest April–June and September–October | Two different revenue models |
| 6 | Online travel agents bring 53% of revenue; direct bookings are the most reliable | Invest in the direct channel |
| 7 | Room re-assignment "predicts" cancellation only through leakage | Exclude post-arrival columns from any model |

**Limitations:** two hotels in one country, 2015–2017, before COVID-19. The duplicates cannot be verified without a booking ID. Associations here are not causal effects."""),
]

nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = ROOT / "notebooks" / "analysis.ipynb"
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(out.parent)}})
nbformat.write(nb, out)
print("written and executed ->", out)
