"""Rebuild equity from fills and ex-date entitlements. No reuse of simulated cash."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from market import K, Market
from model import erc, research


def verify(folder, out):
    m = Market(folder)
    orders = pd.read_csv(
        out / "orders.csv", dtype={"asset_id": str}, parse_dates=["date"]
    )
    scores = pd.read_csv(out / "scores.csv", index_col=0)
    ledger = pd.read_csv(out / "ledger.csv", parse_dates=["date"])
    policy = pd.read_csv(out / "decisions.csv", dtype={"asset_id": str})
    assert (policy.data_available_until <= policy.decision_time).all()
    assert (policy.decision_time.str[:10] < policy.execution).all()
    assert (policy.target_weight.abs() <= 0.30 + 1e-10).all()
    folds = pd.read_csv(out / "folds.csv")
    assert (
        len(folds) == 144 and (folds.train_last_label < folds.valid_first_signal).all()
    )
    days = m.d[m.start :]
    checks = []
    for k in scores.index:
        sub = orders[orders.model == k]
        fills = (
            sub.pivot(index="date", columns="asset_id", values="fill")
            .reindex(index=days, columns=m.codes)
            .fillna(0)
        )
        assert (fills.values % 100 == 0).all()
        q = fills.cumsum().values
        assert q.min() >= 0 and not q[-1].any()
        q0 = np.vstack([np.zeros(q.shape[1]), q[:-1]])
        amount = (
            -(sub.price * sub.fill + sub.commission)
            .groupby(sub.date)
            .sum()
            .reindex(days, fill_value=0)
            .values
        )
        div = (q0 * m.div[m.start :]).sum(1)
        paid = np.zeros(len(days) + 1)
        np.add.at(
            paid,
            np.clip(m.pay[m.start :] - m.start, 0, len(days)),
            q0 * m.div[m.start :],
        )
        cash = K + (amount + paid[:-1]).cumsum()
        bank = K + (amount + div).cumsum()
        observed = ledger[ledger.model == k]
        assert np.allclose(cash, observed.cash, atol=1e-5, rtol=0)
        assert np.allclose(bank - cash, observed.receivable, atol=1e-5, rtol=0)
        assert np.allclose(
            sub.commission,
            np.where(
                sub.fill != 0, np.maximum(5.0, abs(sub.fill * sub.price) * 0.0003), 0
            ),
        )
        assert (sub.fill.abs() <= sub.request.abs()).all()
        price = m.o[m.start :]
        v = np.c_[
            bank - amount + (q0 * price).sum(1),
            bank - amount + (q0 * m.c[m.start :]).sum(1),
            bank + (q * m.c[m.start :]).sum(1),
        ]
        error = np.max(
            abs(
                v
                - ledger.loc[ledger.model == k, ["open_pre", "close_pre", "nav"]].values
            )
        )
        participation = np.max(
            abs(fills.values)
            / (100 * np.minimum(m.l[m.start - 1 : -1], m.l[m.start :]))
        )
        assert not fills.values[m.blocked[m.start :]].any()
        path = np.r_[K, v.flatten()]
        assert (
            error < 1
            and abs(
                (1 - path / np.maximum.accumulate(path)).max() - scores.loc[k, "mdd"]
            )
            < 1e-9
        )
        assert (
            participation <= 0.01 + 1e-10
            and ledger.loc[ledger.model == k, "cash"].min() >= -0.000001
        )
        checks.append([k, error, participation, scores.loc[k, "peak"], v[-1, 2]])
    pd.DataFrame(
        checks, columns="model max_difference max_participation peak terminal".split()
    ).to_csv(out / "checks.csv", index=False)
    assert scores.loc[["challenge", "Bstar", "ewma"], "peak"].max() <= 0.30
    # Also inspect passive overnight drift in all other baselines.
    drift = ledger.loc[(ledger.max_open > 0.30) | (ledger.max_close > 0.30)]
    for row in drift.itertuples():
        if row.max_open > 0.30:
            fills = orders[(orders.model == row.model) & (orders.date == row.date)]
            assert not (fills.fill > 0).any()
    drift.to_csv(out / "drift.csv", index=False)
    assert not (ledger.max_close > 0.30).any()
    arms = research(m)[0]
    # Simulate a later revision of every field. Compare targets already known at the cutoff.
    changed = copy.deepcopy(m)
    date = days[len(days) // 2]
    for field in ("a", "z", "c", "o", "l"):
        getattr(changed, field)[changed.d > date] *= 1.1
    modified = research(changed)[0]
    diff = max(
        abs(arms[k][m.d[m.t - 1] <= date] - modified[k][m.d[m.t - 1] <= date]).max()
        for k in arms
    )
    assert diff < 1e-8
    ordered = policy.sort_values(["strategy_id", "execution", "asset_id"]).reset_index(
        drop=True
    )
    assert ordered.equals(
        policy.sample(frac=1, random_state=1)
        .sort_values(["strategy_id", "execution", "asset_id"])
        .reset_index(drop=True)
    )
    for k in ["ewma", "challenge", "switch", "Bstar"]:
        p, d = m.book(arms[k])
        assert np.max(abs(p[:, 2] - ledger[ledger.model == k].nav.values)) < 1
    assert np.allclose(erc(np.diag([1.0, 4.0, 16.0])), np.array([4, 2, 1]) / 7)
    print(
        "verified",
        len(checks),
        "paths, max CNY error",
        max(x[1] for x in checks),
        "prefix error",
        diff,
        "peak",
        scores.peak.max(),
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
