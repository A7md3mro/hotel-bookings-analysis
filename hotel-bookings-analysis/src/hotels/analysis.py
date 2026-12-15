"""Reusable analysis functions: shared by the notebook, the dashboard and the tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def kpis(df: pd.DataFrame) -> dict[str, float]:
    stayed = df[df["is_canceled"] == 0]
    return {
        "bookings": len(df),
        "cancellation_rate": float(df["is_canceled"].mean()) if len(df) else float("nan"),
        "avg_daily_rate": float(stayed["adr"].mean()) if len(stayed) else float("nan"),
        "avg_nights": float(stayed["nights"].mean()) if len(stayed) else float("nan"),
        "revenue": float(df["revenue"].sum()),
    }


def cancellation_by(df: pd.DataFrame, col: str, min_bookings: int = 0) -> pd.DataFrame:
    """Cancellation rate per group, with the number of bookings so small groups can be judged."""
    g = df.groupby(col, observed=True)["is_canceled"].agg(bookings="size", cancellation_rate="mean")
    return g[g["bookings"] >= min_bookings].sort_values("cancellation_rate", ascending=False)


def monthly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per hotel and arrival month: average bookings per year and average daily rate of stays.

    The data covers July 2015 to August 2017, so some months appear in three years and others in
    two. Dividing by the number of years each month appears avoids over-counting summer.
    """
    years_per_month = df.groupby("arrival_month", observed=True)["arrival_date_year"].nunique()
    counts = df.groupby(["hotel", "arrival_month"], observed=True).size().rename("bookings").reset_index()
    counts["bookings_per_year"] = counts["bookings"] / counts["arrival_month"].map(years_per_month).astype(float)
    adr = (df[df["is_canceled"] == 0].groupby(["hotel", "arrival_month"], observed=True)["adr"].mean()
           .rename("avg_daily_rate").reset_index())
    return counts.merge(adr, on=["hotel", "arrival_month"])


def top_countries(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    g = df.groupby("country")["is_canceled"].agg(bookings="size", cancellation_rate="mean")
    g["share"] = g["bookings"] / g["bookings"].sum()
    return g.sort_values("bookings", ascending=False).head(n)


def chi_square(df: pd.DataFrame, col: str, target: str = "is_canceled") -> dict[str, float]:
    """Chi-square test of independence with Cramér's V as the effect size."""
    table = pd.crosstab(df[col], df[target])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof), "cramers_v": v}


def lead_time_difference(df: pd.DataFrame) -> dict[str, float]:
    """Mann-Whitney U test: do cancelled bookings have longer lead times than kept ones?"""
    canceled = df.loc[df["is_canceled"] == 1, "lead_time"]
    kept = df.loc[df["is_canceled"] == 0, "lead_time"]
    u, p = stats.mannwhitneyu(canceled, kept, alternative="greater")
    # Rank-biserial correlation: effect size in [-1, 1].
    effect = 2 * u / (len(canceled) * len(kept)) - 1
    return {"median_canceled": float(canceled.median()), "median_kept": float(kept.median()),
            "p_value": float(p), "rank_biserial": float(effect)}
