"""Download the hotel bookings dataset into data/raw/hotels.csv."""
from __future__ import annotations

import urllib.request

from hotels.clean import RAW_PATH, SOURCE_URL

EXPECTED_ROWS = 119_390


def main() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as resp:
        RAW_PATH.write_bytes(resp.read())
    rows = sum(1 for _ in RAW_PATH.open(encoding="utf-8")) - 1
    if rows != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} rows, got {rows}")
    print(f"saved {rows:,} bookings -> {RAW_PATH}")


if __name__ == "__main__":
    main()
