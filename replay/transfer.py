import re

import fetch as f
import numpy as np
import pandas as pd
from market import Market

CODES = f.TRANSFER + ["159934", "511520", "511270", "511030"]


def download(path):
    path.mkdir(exist_ok=True, parents=True)
    for c in CODES[3:]:
        for a in ("hfq", ""):
            p = path / (c + "_" + (a or "raw") + ".csv")
            if p.exists():
                continue
            rows = f.src.load_history(
                ("sz" if c.startswith("1") else "sh") + c,
                f.date(2023, 12, 1),
                f.date(2026, 11, 30),
                a,
            )
            pd.DataFrame.from_dict(
                rows, orient="index", columns=(*f.src.PRICE_COLUMNS, "lots")
            ).sort_index().rename_axis("date").to_csv(p)
        f.folder = path
        f.get(c)


def build(data, path):
    m = Market(data, True)
    m.codes = CODES
    for j, c in enumerate(CODES[3:], 3):
        for a, keys in [("raw", ("o", "c", "l")), ("hfq", ("z", "a"))]:
            r = pd.read_csv(
                path / (c + "_" + a + ".csv"), index_col=0, parse_dates=True
            )
            assert r.index.equals(m.d[m.d >= "2023-12-01"]) and (r["lots"] > 0).all()
            if a == "raw":
                m.blocked[-len(r) :, j] = r.high.eq(r.low).values
            for key, col in zip(keys, ["open", "close", "lots"]):
                getattr(m, key)[-len(r) :, j] = r[col].values
        m.div[:, j] = 0
        m.pay[:, j] = 0
        m.split[:, j] = 1
        for _, _, dt, amt, pay in pd.read_csv(path / (c + "_div.csv")).values:
            if dt in m.d:
                i = m.d.get_loc(dt)
                m.div[i, j] = float(re.search(r"现金([0-9.]+)", amt)[1]) / 10
                m.pay[i, j] = m.d.searchsorted(pay)
    # discard all fields outside the transfer horizon
    lo = m.d.searchsorted("2023-12-01")
    m.d = m.d[lo:]
    m.start = m.d.searchsorted("2025-12-01")
    m.months = pd.period_range("2025-12", "2026-11", freq="M")
    m.cal = pd.date_range("2025-12-01", "2026-11-30")
    for k in ("a", "z", "o", "c", "l", "div", "split", "pay", "blocked"):
        setattr(m, k, getattr(m, k)[lo:].copy())
    m.pay = np.maximum(m.pay - lo, 0)
    week = m.d.to_period("W")
    m.t = np.union1d(np.where(week[1:] != week[:-1])[0] + 1, [m.start])
    m.t = m.t[m.t >= 122]
    m.keep = m.t >= m.start
    # Two historical share consolidations occur in the training block only.
    m.split[m.d.get_loc("2025-03-19"), 6] = 0.1
    m.split[m.d.get_loc("2025-09-22"), 3] = 0.9481260353749482
    return m
