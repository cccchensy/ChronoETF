import numpy as np
import pandas as pd
from market import K, returns
from model import limit, pool
from scipy.stats import kurtosis, norm, skew

SEED = 20260917


def paired(tab, out):
    vals = []
    diffs = {}
    for block in (20, 10, 40):
        rng = np.random.default_rng(SEED)
        ix = []
        for i in (0, 1, 2):
            l = tab.index.searchsorted(pd.Timestamp(2023 + i, 12, 1))
            n = tab.index.searchsorted(pd.Timestamp(2024 + i, 12, 1)) - l
            ix.append(
                (
                    rng.integers(n, size=(10000, (n + block - 1) // block, 1))
                    + np.arange(block)
                ).reshape(10000, -1)[:, :n]
                % n
                + l
            )
        idx = np.hstack(ix)
        for key, ctrl in [
            ("challenge", "Bstar"),
            ("ewma", "Bstar"),
            ("switch", "Bstar"),
            ("challenge", "no_filter"),
            ("challenge", "no_state"),
            ("challenge", "no_adapt"),
            ("ewma", "ewma_no_guard"),
            ("challenge", "no_trend"),
            ("challenge", "no_band"),
            ("challenge", "equal_pool"),
        ]:
            x = tab[key].values
            y = tab[ctrl].values
            diffs[key + "-" + ctrl] = x - y
            z = (x - y)[idx].mean(1) * 365
            v = x[idx]
            s = v.mean(1) * np.sqrt(365) / v.std(1, ddof=1)
            point = (x - y).mean() * 365
            vals.append(
                [
                    block,
                    key,
                    ctrl,
                    point,
                    np.quantile(z, 0.05),
                    np.quantile(s, 0.05),
                    (1 + (z - point >= point).sum()) / 10001,
                ]
            )
    a = pd.DataFrame(
        vals, columns="block model control mean_gap lower95 sharpe_lower95 p".split()
    )
    for block in (10, 20, 40):
        t = a[
            (a.block == block) & a.control.isin(["no_filter", "no_state", "no_adapt"])
        ].sort_values("p")
        a.loc[t.index, "holm"] = np.minimum(
            1, np.maximum.accumulate(t.p.values * [3, 2, 1])
        )
    a.to_csv(out / "paired.csv", index=False)
    pd.DataFrame(diffs, index=tab.index).to_csv(out / "differences.csv")


def dsr(tab, out):
    panel = tab[
        list(tab.columns[tab.columns.str.match("^(trend|reversal|beta|variance)_")])
    ]
    corr = panel.corr()
    corr.to_csv(out / "correlation.csv")
    roots = np.linalg.eigvalsh(corr)
    eff = roots.sum() ** 2 / (roots @ roots)
    trials = panel.mean() / panel.std()
    rows = []
    for k in ["challenge", "ewma"]:
        x = tab[k]
        s = x.mean() / x.std()
        g = skew(x, bias=False)
        b = kurtosis(x, fisher=False, bias=False)
        for n in [eff, len(trials)]:
            threshold = trials.std() * (
                (1 - 0.5772156649) * norm.ppf(1 - 1 / n)
                + 0.5772156649 * norm.ppf(1 - 1 / (n * np.e))
            )
            prob = norm.cdf(
                (s - threshold)
                * np.sqrt(len(x) - 1)
                / np.sqrt(1 - s * g + s * s * (b - 1) / 4)
            )
            rows.append([k, n, len(x), g, b, trials.var(), s, threshold, prob])
    pd.DataFrame(
        rows,
        columns="model trials days skew kurtosis variance daily_sr threshold dsr".split(),
    ).to_csv(out / "dsr.csv", index=False)


def random_control(m, summary, out):
    # Only pre-scoring books supply exposure samples. Randomly draw blocks of weeks.
    rng = np.random.default_rng(SEED)
    q = m.base[~m.keep]
    bank = np.c_[
        q[:, :4] * 0.75,
        np.full((len(q), 1), 0.295),
        np.repeat(np.maximum(0, q[:, 4:5] - 0.3) / 2, 2, 1),
    ]
    trend_bank = pool(m)["trend_90"][~m.keep]
    rows = []
    for i in range(10000):
        h = rng.choice([1, 2, 4, 8])
        n = m.keep.sum()
        sample = (
            rng.integers(len(q), size=((n + h - 1) // h, 1)) + np.arange(h)
        ).ravel()[:n] % len(q)
        x = bank[sample].copy()
        if i % 2:
            # Sample contiguous public trend blocks from the pre-score period.
            train = trend_bank
            f = rng.uniform(0.20, 0.75)
            x = (1 - f) * x + f * train[sample]
        x[:, :4] *= rng.uniform(0.78, 1.12)
        x[:, 4:] *= rng.uniform(0.87, 1.03)
        w = np.zeros((len(m.t), 7))
        w[m.keep] = x
        p = m.book(limit(m, w))[0]
        r = returns(m, p)
        s = r.mean() * np.sqrt(365) / r.std()
        z = p[:, 5].sum()
        a = p[:, 8].mean()
        rows.append([i, h, s, z, a])
        if (i + 1) % 1000 == 0:
            df = pd.DataFrame(rows, columns="id block sharpe turn gross".split())
            for k in ("challenge", "ewma"):
                ref = summary.loc[k]
                df[k] = (abs(df.turn / ref.turn - 1) <= 0.10) & (
                    abs(df.gross / ref.gross - 1) <= 0.10
                )
            if min(df.challenge.sum(), df.ewma.sum()) >= 200:
                break
    df.to_csv(out / "random.csv", index=False)


def attr(m, tab, books, out):
    rows = []
    states = []
    assets = []
    years = []
    market = np.log(m.a[:, :3]).mean(1)
    x = np.diff(market, prepend=np.nan)
    hist = np.array([x[i - 60 : i] for i in m.t])
    vol = hist.std(1)
    trend = abs(hist.sum(1)) / np.maximum(1e-10, np.linalg.norm(hist, axis=1))
    for k in (
        "challenge",
        "ewma",
        "Bstar",
        "no_filter",
        "no_state",
        "no_adapt",
        "ewma_no_guard",
    ):
        p, d = books[k]
        profits = d[:, :, 8].sum(0)
        for c, num in zip(m.codes, profits):
            assets.append([k, c, num, max(num, 0) / np.maximum(profits, 0).sum()])
        for j in range(3):
            i, jj = (
                m.d.searchsorted([f"{2023 + j}-12-01", f"{2024 + j}-12-01"]) - m.start
            )
            path = np.r_[K if not i else p[i - 1, 2], p[i:jj, :3].ravel()]
            years.append(
                [
                    k,
                    j + 1,
                    path[-1] / path[0] - 1,
                    (1 - path / np.maximum.accumulate(path)).max(),
                ]
            )
        for i in np.where(m.keep)[0]:
            tr = (m.period >= m.period[i] - 24) & (m.period < m.period[i])
            a, b = (
                m.t[i] - m.start,
                m.t[i + 1] - m.start if i + 1 < len(m.t) else len(p),
            )
            states.append(
                [
                    k,
                    m.d[m.t[i]],
                    int(vol[i] > np.median(vol[tr])),
                    int(trend[i] > np.median(trend[tr])),
                    p[b - 1, 2] / (p[a - 1, 2] if a else K) - 1,
                ]
            )
        bm = (
            pd.Series(x[m.start :], index=m.d[m.start :])
            .reindex(m.cal, fill_value=0)
            .values
        )
        reg = np.linalg.lstsq(np.c_[np.ones(len(bm)), bm], tab[k], rcond=None)[0]
        rows.append([k, *reg])
    for file, data, columns in [
        ("beta", rows, "model intercept beta"),
        ("assets", assets, "model code profit positive_share"),
        ("years", years, "model year ret dd"),
        ("regimes", states, "model date high_vol directional ret"),
    ]:
        pd.DataFrame(data, columns=columns.split()).to_csv(
            out / (file + ".csv"), index=False
        )
