import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

p = Path(sys.argv[1])
rng = np.random.default_rng(20260917)
rows = []
for c in "510300 510500 159915 518880 511010 511260 511220 159928 510050 510880 159934 511520 511270 511030".split():
    ticker = ("sz" if c.startswith("1") else "sh") + c
    u = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol="
        + ticker
        + "&scale=240&ma=no&datalen=1500"
    )
    r = requests.get(u, timeout=20)
    r.raise_for_status()
    b = pd.DataFrame(r.json()).set_index("day").astype(float)
    a = pd.read_csv(
        (p if (p / (c + "_raw.csv")).exists() else p / "disjoint") / (c + "_raw.csv"),
        index_col=0,
    ).loc["2021-12-01":"2026-11-30"]
    chosen = set(rng.choice(a.index, 30, replace=False)) | set(
        a.close.pct_change().abs().nlargest(6).index
    )
    for dt in sorted(chosen):
        gaps = (
            [
                abs(a.loc[dt, k] - b.loc[dt, k]) / max(0.001, 0.001 * a.loc[dt, k])
                for k in ["open", "high", "low", "close"]
            ]
            if dt in b.index
            else [np.inf]
        )
        volume = (
            abs(a.loc[dt, "lots"] * 100 / b.loc[dt, "volume"] - 1)
            if dt in b.index
            else np.inf
        )
        rows.append(
            [
                c,
                dt,
                max(gaps),
                volume,
                max(gaps) <= 1.000001 and volume <= 0.01,
                hashlib.sha256(r.content).hexdigest(),
            ]
        )
d = pd.DataFrame(
    rows,
    columns="asset date price_tolerance_units volume_gap passed source_sha".split(),
)
print(d.groupby("asset").passed.agg(["count", "sum"]))
d.to_csv(p / "source_check.tsv", sep="\t", index=False)
if not d.passed.all():
    raise ValueError("cross-source mismatch")
