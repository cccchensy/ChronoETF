"""Locked model, paired risk attribution and simultaneous historical search sensitivity."""

from pathlib import Path

import numpy as np
import pandas as pd
from duo import blend
from market import K, returns, stats
from overlay import adjust, trend_rule
from scipy.stats import kurtosis, norm, skew
from tests import SEED
from trial_trace import fingerprints, now


def sampling(index):
    rng = np.random.default_rng(SEED)
    ix = []
    for year in range(2023, 2026):
        a, b = index.searchsorted([f"{year}-12-01", f"{year + 1}-12-01"])
        n = b - a
        starts = rng.integers(n, size=(10000, (n + 19) // 20, 1))
        ix.append(a + ((starts + np.arange(20)).reshape(10000, -1)[:, :n] % n))
    return np.hstack(ix)


def risk_intervals(tab, idx, arms, keep, out, books, dates):
    # Keep the open, close before fills and closing NAV together on each sampled day.
    samples = {}

    def sample(key):
        if key in samples:
            return samples[key]
        x = tab[key].to_numpy()
        path = books[key][0][:, :3]
        rel = np.ones((len(x), 3))
        rel[tab.index.get_indexer(dates)] = path / np.r_[K, path[:-1, 2]][:, None]
        assert np.allclose(rel[:, 2], 1 + x)

        def measures(j):
            r = x[j]
            nav = np.cumprod(1 + r, axis=1)
            prev = np.column_stack([np.ones(len(j)), nav[:, :-1]])
            marks = (prev[:, :, None] * rel[j]).reshape(len(j), -1)
            top = np.maximum(1, np.maximum.accumulate(marks, axis=1))
            vol = r.std(1, ddof=1) * np.sqrt(365)
            return np.c_[vol, (1 - marks / top).max(1), 365 * r.mean(1) / vol]

        point = measures(np.arange(len(x))[None, :])
        boot = np.vstack([measures(j) for j in np.array_split(idx, 50)])
        samples[key] = (point, boot)
        return point, boot

    rows = []
    for key, control in [
        ("challenge", k)
        for k in ["Bstar", "no_filter", "no_state", "no_adapt", "no_trend", "no_band"]
    ] + [("ewma", "ewma_no_guard")]:
        a, b = sample(key)
        c, d = sample(control)
        point = a - c
        boot = b - d
        changed = (np.abs(arms[key][keep] - arms[control][keep]).max(1) > 1e-9).sum()
        for i, name in enumerate(["annual_vol", "mdd", "sharpe"]):
            lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
            rows.append([key, control, changed, name, point[0, i], lo, hi])
    pd.DataFrame(
        rows, columns="model control changed_targets metric gap lower upper".split()
    ).to_csv(out / "risk.csv", index=False)


def analyze(m, arms, books, out):
    tab = pd.read_csv(out / "returns.csv", index_col=0, parse_dates=True)
    index = sampling(tab.index)
    risk_intervals(tab, index, arms, m.keep, out, books, m.d[m.start :])
    states = pd.read_csv(out / "regimes.csv").pivot(
        index=["date", "high_vol", "directional"], columns="model", values="ret"
    )
    states["gap"] = states.challenge - states.Bstar
    grouped = states.groupby(["high_vol", "directional"])
    result = grouped[["challenge", "Bstar", "gap"]].mean()
    result["weeks"] = grouped.size()
    result["wins"] = grouped.gap.apply(lambda r: (r > 0).sum())
    # Resample all consecutive weeks together to preserve runs of a regime.
    rng = np.random.default_rng(SEED)
    n = len(states)
    starts = rng.integers(n, size=(10000, (n + 3) // 4, 1))
    week_index = (starts + np.arange(4)).reshape(10000, -1)[:, :n] % n
    for group in result.index:
        chosen = states.index.droplevel("date") == group
        resampled = chosen[week_index]
        valid = resampled.sum(1) > 0
        values = (states.gap.to_numpy()[week_index] * resampled).sum(1)[
            valid
        ] / resampled.sum(1)[valid]
        result.loc[group, ["lo", "hi"]] = np.quantile(values, [0.025, 0.975])
        result.loc[group, "valid"] = len(values)
    result.to_csv(out / "state_summary.csv")
    paths = {}
    records = []
    hashes = fingerprints()
    for stage in ["screen", "screen2"]:
        grid = pd.read_csv(Path("archive") / (stage + ".csv"))
        for row in grid.itertuples():
            started = now()
            style = "both" if stage == "screen" else row.mode
            trend = trend_rule(
                m, arms["trend_90"], row.mode if stage == "screen" else "raw"
            )
            w = blend(m, arms["switch"], trend, odds=row.odds)[0]
            path = m.book(adjust(m, w, row.band, style))[0]
            key = f"{row.mode}_{row.odds}_{row.band}"
            paths[key] = returns(m, path)
            records.append(
                dict(
                    trial_id=key,
                    parent_id=stage,
                    mode=row.mode,
                    odds=row.odds,
                    band=row.band,
                    **hashes,
                    started_utc=started,
                    finished_utc=now(),
                    role="locked" if key == "buy_2.0_0.015" else "diagnostic",
                    seed="deterministic",
                    **stats(m, path),
                )
            )
    panel = pd.DataFrame(paths)
    assert panel.shape[1] == 96 and np.allclose(
        panel["buy_2.0_0.015"], tab.challenge, atol=1e-12, rtol=0
    )
    panel.to_csv(
        out / "search_paths.csv.gz", compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(records).to_csv(out / "search_records.csv", index=False)
    x = tab.challenge
    gap = (x - tab.Bstar).mean() * 365
    weights = np.array([np.bincount(i, minlength=len(tab)) for i in index], float) * (
        365 / len(tab)
    )
    diff = panel.values - tab.Bstar.values[:, None]
    errors = (weights @ diff - diff.mean(0) * 365).max(1)
    p = (1 + (errors >= gap).sum()) / (len(errors) + 1)
    unique = panel.T.round(12).drop_duplicates().T
    roots = np.linalg.eigvalsh(unique.corr())
    eff = roots.sum() ** 2 / (roots @ roots)
    g = skew(x, bias=False)
    b = kurtosis(x, fisher=False, bias=False)
    sr = x.mean() / x.std()
    rows = []
    for policy, n, data in [
        ("effective", eff, unique),
        ("raw", 96, panel),
        ("legacy_count_only", 96 + len(pd.read_csv("archive/history.csv")), panel),
    ]:
        sd = (data.mean() / data.std()).std()
        threshold = max(
            0.0,
            sd
            * (
                (1 - np.euler_gamma) * norm.ppf(1 - 1 / n)
                + np.euler_gamma * norm.ppf(1 - 1 / (n * np.e))
            ),
        )
        probability = norm.cdf(
            (sr - threshold)
            * np.sqrt(len(x) - 1)
            / np.sqrt(1 - sr * g + sr * sr * (b - 1) / 4)
        )
        rows.append(
            [
                policy,
                len(unique.columns),
                n,
                len(x),
                g,
                b,
                sd**2,
                sr,
                threshold,
                probability,
                gap,
                p,
            ]
        )
    pd.DataFrame(
        rows,
        columns="policy unique trials days skew kurtosis variance daily_sr threshold dsr gap joint_p".split(),
    ).to_csv(out / "search.csv", index=False)
    print("96-path joint p", p, flush=True)
