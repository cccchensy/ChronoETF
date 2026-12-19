import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path

import pandas as pd
import prepare_daily as src
import requests

ROOT = Path(__file__).resolve().parent
PRIMARY = "510300 510500 159915 518880 511010 511260 511220".split()
TRANSFER = "159928 510050 510880".split()


def get(c):
    for a in ("hfq", ""):
        p = folder / f"{c}_{a or 'raw'}.csv"
        if not p.exists():
            rows = src.load_history(
                ("sz" if c[0] == "1" else "sh") + c,
                date(2021, 11, 1),
                date(2026, 11, 30),
                a,
            )
            f = pd.DataFrame.from_dict(
                rows, orient="index", columns=(*src.PRICE_COLUMNS, "lots")
            ).sort_index()
            assert len(f) > 1100
            f.rename_axis("date").to_csv(p)
    p = folder / f"{c}_div.csv"
    if not p.exists():
        for pause in (1, 5, 15, 30):
            time.sleep(pause)
            r = requests.get(
                "https://fundf10.eastmoney.com/fhsp_" + c + ".html", timeout=25
            )
            if r.ok:
                break
        r.raise_for_status()
        x = next(
            x
            for x in pd.read_html(io.StringIO(r.content.decode("utf8")))
            if "除息" in str(x.columns)
        )
        x = x[x.iloc[:, 2].astype(str).str.match("202[1-6]-")].copy()
        x = x.loc[(x.iloc[:, 2] >= "2021-12-01") & (x.iloc[:, 2] <= "2026-11-30")]
        if c == "510050" and len(x) != 4:
            raise ValueError(
                "Incomplete dividend history for 510050; check source before replay."
            )
        x.to_csv(p, index=False)
    print(c, "ready", flush=True)


def manifest(folder):
    return {
        p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in sorted(folder.glob("*.csv"))
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(get, PRIMARY + TRANSFER))
    print(manifest(folder))
