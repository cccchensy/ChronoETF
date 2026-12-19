"""Shanghai/Shenzhen ETF session grid. Annual notices linked in README."""

import pandas as pd

# Inclusive exchange closures. Fail closed outside verified calendar coverage.
HOLIDAYS = {
    2022: "0103 0131-0204 0404-0405 0502-0504 0603 0912 1003-1007",
    2023: "0102 0123-0127 0405 0501-0503 0622-0623 0929 1002-1006",
    2024: "0101 0209-0216 0404-0405 0501-0503 0610 0916-0917 1001-1007",
    2025: "0101 0128-0204 0404 0501-0505 0602 1001-1008",
    2026: "0101-0102 0216-0223 0406 0501-0505 0619 0925 1001-1007",
}
DAYS = pd.bdate_range("2021-12-01", "2026-12-31")
for year, ranges in HOLIDAYS.items():
    for span in ranges.split():
        endpoints = span.split("-")
        DAYS = DAYS.difference(
            pd.date_range(str(year) + endpoints[0], str(year) + endpoints[-1])
        )


def require_grid(index, start, end):
    expected = DAYS[(DAYS >= pd.Timestamp(start)) & (DAYS <= pd.Timestamp(end))]
    if (
        not index.equals(expected)
        or not len(expected)
        or pd.Timestamp(start) < DAYS[0]
        or pd.Timestamp(end) > DAYS[-1]
    ):
        raise ValueError("incomplete or unsupported session grid")


def check_clock(frame, asof, nxt, expected):
    now = pd.Timestamp(asof)
    execution = pd.Timestamp(nxt)
    if now.tz is None or execution.tz is None:
        raise ValueError("explicit time zone required")
    now = now.tz_convert("Asia/Shanghai")
    today = now.tz_localize(None).normalize()
    pos = DAYS.searchsorted(today)
    if pos + 1 >= len(DAYS) or DAYS[pos] != today or now >= execution:
        raise ValueError("invalid decision date or clock")
    target = DAYS[pos + 1]
    if execution != target.tz_localize("Asia/Shanghai") + pd.Timedelta(
        hours=9, minutes=30
    ) or target.to_period("W") == today.to_period("W"):
        raise ValueError("expected next weekly session")
    if frame[["role", "asset_id", "date", "available_at"]].isna().any().any():
        raise ValueError("missing field")
    ids = frame.groupby("role").asset_id.first().astype(str).to_dict()
    if (
        ids != dict(enumerate(expected))
        or frame.duplicated(["date", "role"]).any()
        or frame.groupby("role").asset_id.nunique().max() != 1
    ):
        raise ValueError("unexpected universe or duplicate event")
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    require_grid(dates, "2021-12-01", today)
    if len(frame) != len(dates) * len(expected):
        raise ValueError("missing quote")
    close = pd.to_datetime(frame.date).dt.tz_localize("Asia/Shanghai") + pd.Timedelta(
        hours=15
    )
    for name in ["available_at", "received_at"]:
        raw = frame[name].astype(str)
        if not raw.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
            raise ValueError("missing event timezone")
        stamp = pd.to_datetime(raw, utc=True, format="ISO8601")
        if stamp.isna().any() or (stamp < close).any() or (stamp > now).any():
            raise ValueError("premature or unavailable data")
        close = stamp
    return now, execution, target, dates, stamp
