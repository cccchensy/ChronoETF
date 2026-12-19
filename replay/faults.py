import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from decision import generate, submit_local
from market import K, Market, ledger
from model import research


def test(folder):
    m = Market(folder)
    stop = m.d.get_loc("2026-11-23")
    idx = m.d[:stop].strftime("%Y-%m-%d")
    cols = []
    for j, c in enumerate(m.codes):
        cols.append(
            pd.DataFrame(
                dict(
                    date=idx,
                    available_at=idx + "T15:15:00+08:00",
                    received_at=idx + "T15:16:00+08:00",
                    locked=m.blocked[:stop, j],
                    role=j,
                    asset_id=c,
                    open=m.o[:stop, j],
                    close=m.c[:stop, j],
                    lots=m.l[:stop, j],
                    adj_open=m.z[:stop, j],
                    adj_close=m.a[:stop, j],
                    div=m.div[:stop, j],
                    pay=m.d[m.pay[:stop, j]].strftime("%Y-%m-%d"),
                )
            )
        )
    f = pd.concat(cols, ignore_index=True)
    nxt = "2026-11-23T09:30:00+08:00"
    now = "2026-11-20T16:00:00+08:00"
    y = generate(f, nxt, now)
    shuffled = f.sample(frac=1, random_state=67).copy()
    shuffled.asset_id = "anon" + shuffled.role.astype(str)
    b = generate(
        shuffled, nxt, now, expected=["anon" + str(i) for i in range(len(m.codes))]
    )
    arms = research(m)[0]
    for left, right in zip(y, b):
        assert left["target_weight"] == right["target_weight"]
        assert (
            abs(
                left["target_weight"]
                - arms[left["strategy_id"]][
                    np.where(m.t == stop)[0][0], m.codes.index(left["asset_id"])
                ]
            )
            < 1e-8
        )
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "journal.sqlite")
        early = f.copy()
        early.loc[early.date == "2026-11-20", ["available_at", "received_at"]] = (
            "2026-11-20T09:30:00+08:00"
        )
        cases = [
            (f, nxt, now, 1, False),
            (f, nxt, now, 0, True),
            (pd.concat([f, f.iloc[:1]]), nxt, now, 1, True),
            (f.iloc[:-1], nxt, now, 1, True),
            (f[f.date != "2026-11-19"], nxt, now, 1, True),
            (f[f.role != 6], nxt, now, 1, True),
            (f.assign(available_at="2027-01-01T12:00:00+08:00"), nxt, now, 1, True),
            (f.assign(received_at="2027-01-01T12:00:00+08:00"), nxt, now, 1, True),
            (f.assign(open=np.nan), nxt, now, 1, True),
            (f.assign(lots=0), nxt, now, 1, True),
            (early, nxt, "2026-11-20T10:00:00+08:00", 1, True),
            (f, "2026-11-28T09:30:00+08:00", now, 1, True),
            (f, "2026-11-23T09:31:00+08:00", now, 1, True),
            (f, "2026-11-30T09:30:00+08:00", now, 1, True),
            (shuffled, nxt, now, 1, True),
        ]
        for frame, when, at, fee, enabled in cases:
            try:
                submit_local(db, frame, when, at, fee, enabled)
            except ValueError:
                continue
            raise AssertionError("failed to halt")
        try:
            submit_local(db, f, nxt, now, 1, True, prospective=True)
        except ValueError as exc:
            assert "prospective" in str(exc)
        else:
            raise AssertionError("retroactive receipt")
        h = submit_local(db, f, nxt, now, 1, True)
        assert submit_local(db, f, nxt, now, 1, True) == h
        try:
            submit_local(
                db, f.assign(received_at=f.date + "T15:17:00+08:00"), nxt, now, 1, True
            )
        except ValueError as exc:
            assert "conflicting" in str(exc)
        else:
            raise AssertionError("replaced committed event")
        with closing(sqlite3.connect(db)) as con:
            assert con.execute("SELECT count(*) FROM decisions").fetchone()[0] == 1
            assert (
                con.execute("SELECT count(*) FROM errors").fetchone()[0]
                == len(cases) + 2
            )
    execution_tests()
    print(
        "PASS: historical equivalence, remap, shuffle, halt",
        len(cases),
        "restart, duplicate, liquidity, cost, locks and cash",
    )


def execution_tests():
    def trade(prior=1000, volume=1000, locked=False, price=10.0, capital=K):
        x = np.ones((3, 1))
        close = x * 10
        close[1] = price
        return ledger(
            x * 10,
            close,
            np.array([[prior], [volume], [1000.0]]),
            x * 0,
            np.zeros((3, 1), int),
            x,
            np.array([[0.2], [0.0]]),
            1,
            capital,
            1.0,
            np.full((3, 1), locked),
        )

    for args in [
        dict(prior=0),
        dict(volume=0),
        dict(volume=np.nan),
        dict(volume=99),
        dict(locked=True),
        dict(price=11.0),
    ]:
        path, d = trade(**args)
        assert d[0, 0, 0] > 0 and not d[0, 0, 1:5].any() and path[0, 3] == K
    assert not trade(price=11.2)[1][0, 0, 1]
    # Closing a position on a simulated limit-down day must also be blocked.
    x = np.ones((3, 1))
    c = 10 * x
    c[2] = 9.0
    _, d = ledger(
        10 * x,
        c,
        x * 1000,
        x * 0,
        np.zeros((3, 1), int),
        x,
        np.array([[0.2], [0.0]]),
        1,
        K,
        1.0,
    )
    assert d[1, 0, 0] < 0 and d[1, 0, 1] == 0
    assert trade(price=9.0)[1][0, 0, 1] == 1000
    p, d = trade()
    assert d[0, 0, 0] == 20000 and d[0, 0, 1] == 1000 and d[1, 0, 1] == -1000
    assert (d[:, 0, 3] == 5).all() and (d[:, 0, 4] > 0).all()
    assert abs(p[-1, 2] - (K - p[:, 6].sum())) < 1e-6
    assert trade(volume=300)[1][0, 0, 1] == 300
    assert trade(prior=300)[1][0, 0, 1] == 300
    assert not trade(capital=1000)[1][:, :, 1].any()
    from sessions import DAYS

    assert pd.Timestamp("2026-10-01") not in DAYS and pd.Timestamp("2026-10-08") in DAYS


if __name__ == "__main__":
    test(Path(sys.argv[1]))
