import numpy as np
import pandas as pd
import pytest

from hotels.analysis import cancellation_by, chi_square, kpis, lead_time_difference, monthly_profile
from hotels.clean import clean


def booking(**over):
    row = dict(hotel="City Hotel", is_canceled=0, lead_time=10, arrival_date_year=2016,
               arrival_date_month="July", arrival_date_week_number=27, arrival_date_day_of_month=1,
               stays_in_weekend_nights=1, stays_in_week_nights=2, adults=2, children=0.0, babies=0,
               meal="BB", country="PRT", market_segment="Direct", distribution_channel="Direct",
               is_repeated_guest=0, previous_cancellations=0, previous_bookings_not_canceled=0,
               reserved_room_type="A", assigned_room_type="A", booking_changes=0, deposit_type="No Deposit",
               agent=np.nan, company=np.nan, days_in_waiting_list=0, customer_type="Transient", adr=100.0,
               required_car_parking_spaces=0, total_of_special_requests=0, reservation_status="Check-Out",
               reservation_status_date="2016-07-04")
    row.update(over)
    return row


@pytest.fixture
def raw():
    return pd.DataFrame([
        booking(),
        booking(is_canceled=1, lead_time=200, arrival_date_month="January", arrival_date_year=2017),
        booking(adults=0),                    # zero guests -> removed
        booking(adr=-5.0),                    # negative price -> removed
        booking(adr=5400.0),                  # data-entry error -> removed
        booking(children=np.nan, country=np.nan, agent=9.0),
        booking(hotel="Resort Hotel", is_canceled=1, lead_time=300),
    ])


def test_cleaning_removes_and_reports_bad_rows(raw):
    df, rep = clean(raw)
    assert len(df) == 4 == rep.rows_out
    assert rep.removed == {"bookings with zero guests": 1, "negative average daily rate": 1,
                           "average daily rate above 1000": 1}
    assert rep.filled["children missing -> 0"] == 1


def test_missing_values_become_explicit_categories(raw):
    df, _ = clean(raw)
    assert not df[["children", "country", "agent", "company"]].isna().any().any()
    assert set(df["agent"]) == {"No agent", "9"}
    assert "Unknown" in set(df["country"])


def test_features(raw):
    df, _ = clean(raw)
    first = df.iloc[0]
    assert first["nights"] == 3 and first["guests"] == 2
    assert first["arrival_date"] == pd.Timestamp("2016-07-01")
    assert first["season"] == "Summer"
    assert first["revenue"] == pytest.approx(300.0)
    # Cancelled bookings earn nothing.
    assert df.loc[df["is_canceled"] == 1, "revenue"].eq(0).all()


def test_kpis(raw):
    df, _ = clean(raw)
    k = kpis(df)
    assert k["bookings"] == 4
    assert k["cancellation_rate"] == pytest.approx(0.5)
    assert k["revenue"] == pytest.approx(600.0)


def test_cancellation_by_respects_min_bookings(raw):
    df, _ = clean(raw)
    t = cancellation_by(df, "hotel", min_bookings=2)
    assert list(t.index) == ["City Hotel"]
    assert t.loc["City Hotel", "cancellation_rate"] == pytest.approx(1 / 3)


def test_monthly_profile_divides_by_years_present():
    rows = [booking(arrival_date_year=y) for y in (2015, 2016, 2017)] + [booking(arrival_date_month="January")]
    df, _ = clean(pd.DataFrame(rows))
    m = monthly_profile(df).set_index("arrival_month")
    assert m.loc["July", "bookings_per_year"] == pytest.approx(1.0)      # 3 bookings over 3 years
    assert m.loc["January", "bookings_per_year"] == pytest.approx(1.0)   # 1 booking over 1 year


def test_statistical_tests_detect_a_clear_difference():
    rng = np.random.default_rng(0)
    n = 400
    lead = np.r_[rng.integers(100, 300, n), rng.integers(0, 60, n)]
    df = pd.DataFrame({"is_canceled": [1] * n + [0] * n, "lead_time": lead,
                       "deposit_type": ["Non Refund"] * n + ["No Deposit"] * n})
    lt = lead_time_difference(df)
    assert lt["p_value"] < 0.001 and lt["rank_biserial"] > 0.9
    cs = chi_square(df, "deposit_type")
    assert cs["cramers_v"] == pytest.approx(1.0, abs=0.01)
