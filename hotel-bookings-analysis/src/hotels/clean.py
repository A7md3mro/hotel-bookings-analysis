"""Loading and cleaning the hotel bookings dataset.

Every rule that removes or changes rows is counted, so the cleaning is transparent and can be
reported (see `CleaningReport`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "hotels.csv"
SOURCE_URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
              "data/2020/2020-02-11/hotels.csv")

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
LEAD_TIME_BINS = [-1, 7, 30, 90, 180, 365, np.inf]
LEAD_TIME_LABELS = ["0-7 days", "8-30 days", "31-90 days", "91-180 days", "181-365 days", "365+ days"]
ADR_MAX = 1000  # one booking has ADR 5,400 while the next highest is ~510: a data-entry error


@dataclass
class CleaningReport:
    rows_in: int = 0
    removed: dict[str, int] = field(default_factory=dict)
    filled: dict[str, int] = field(default_factory=dict)
    exact_duplicates_kept: int = 0

    @property
    def rows_out(self) -> int:
        return self.rows_in - sum(self.removed.values())

    def as_markdown(self) -> str:
        lines = [f"- Rows in: **{self.rows_in:,}**"]
        lines += [f"- Removed, {k}: {v:,}" for k, v in self.removed.items()]
        lines += [f"- Filled, {k}: {v:,}" for k, v in self.filled.items()]
        lines += [f"- Exact duplicate rows kept: {self.exact_duplicates_kept:,} (the data has no booking ID, "
                  "so identical rows are most likely separate bookings made together, e.g. groups)",
                  f"- Rows out: **{self.rows_out:,}**"]
        return "\n".join(lines)


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    return pd.read_csv(path)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return the cleaned bookings and a report of everything that was removed or filled."""
    report = CleaningReport(rows_in=len(raw))
    df = raw.copy()

    # ---- fill missing values (they have a clear meaning) ----
    report.filled["children missing -> 0"] = int(df["children"].isna().sum())
    df["children"] = df["children"].fillna(0).astype(int)
    report.filled["country missing -> 'Unknown'"] = int(df["country"].isna().sum())
    df["country"] = df["country"].fillna("Unknown")
    for col, label in [("agent", "No agent"), ("company", "No company")]:
        missing = df[col].isna() | df[col].astype(str).isin(["NULL", "nan"])
        report.filled[f"{col} missing -> '{label}'"] = int(missing.sum())
        df[col] = np.where(missing, label, df[col].astype(str).str.replace(r"\.0$", "", regex=True))

    # ---- remove impossible or erroneous rows ----
    no_guests = (df["adults"] + df["children"] + df["babies"]) == 0
    report.removed["bookings with zero guests"] = int(no_guests.sum())
    df = df[~no_guests]
    negative_adr = df["adr"] < 0
    report.removed["negative average daily rate"] = int(negative_adr.sum())
    df = df[~negative_adr]
    extreme_adr = df["adr"] > ADR_MAX
    report.removed[f"average daily rate above {ADR_MAX}"] = int(extreme_adr.sum())
    df = df[~extreme_adr]

    report.exact_duplicates_kept = int(df.duplicated().sum())
    return add_features(df.reset_index(drop=True)), report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    month_num = out["arrival_date_month"].map({m: i for i, m in enumerate(MONTHS, start=1)})
    out["arrival_date"] = pd.to_datetime(dict(year=out["arrival_date_year"], month=month_num,
                                              day=out["arrival_date_day_of_month"]))
    out["arrival_month"] = pd.Categorical(out["arrival_date_month"], categories=MONTHS, ordered=True)
    out["season"] = month_num.map(SEASONS)
    out["nights"] = out["stays_in_weekend_nights"] + out["stays_in_week_nights"]
    out["guests"] = out["adults"] + out["children"] + out["babies"]
    out["has_kids"] = (out["children"] + out["babies"]) > 0
    out["lead_time_band"] = pd.cut(out["lead_time"], LEAD_TIME_BINS, labels=LEAD_TIME_LABELS)
    out["got_reserved_room"] = out["reserved_room_type"] == out["assigned_room_type"]
    # Revenue is only realised when the guest actually stays.
    out["revenue"] = np.where(out["is_canceled"] == 0, out["adr"] * out["nights"], 0.0)
    return out
