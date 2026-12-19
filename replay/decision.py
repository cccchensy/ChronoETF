"""Local paper-only close decision. No networking, external timestamps or order transmission."""

import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import sha256

import numpy as np
import pandas as pd
from market import PRIMARY, Market
from model import research
from sessions import check_clock


def generate(frame, next_open, asof, fee=1.0, enabled=True, expected=PRIMARY):
    if not enabled or fee != 1:
        raise ValueError("trading disabled or unregistered cost")
    now, nxt, target, dates, stamp = check_clock(frame, asof, next_open, expected)
    ids = list(expected)
    mo = target.to_period("M")
    if dates[0] > (mo - 24).start_time or len(dates) < 460:
        raise ValueError("insufficient history")
    m = Market.__new__(Market)
    m.d = dates.append(pd.DatetimeIndex([target]))
    m.codes = ids
    for field, key in [
        ("open", "o"),
        ("close", "c"),
        ("lots", "l"),
        ("adj_open", "z"),
        ("adj_close", "a"),
    ]:
        a = (
            frame.pivot(index="date", columns="role", values=field)
            .sort_index()
            .values.astype(float)
        )
        if not np.isfinite(a).all() or a.min() <= 0:
            raise ValueError("bad quote")
        # Last slot only represents next session on calendar. The forecast stops at last close.
        setattr(m, key, np.ascontiguousarray(np.vstack([a, a[-1]])))
    m.blocked = np.zeros_like(m.c, dtype=bool)
    if "locked" not in frame or not frame.locked.isin([0, 1]).all():
        raise ValueError("missing trading status")
    m.blocked[:-1] = (
        frame.pivot(index="date", columns="role", values="locked").sort_index().values
    )
    if not np.isfinite(frame["div"]).all() or (frame["div"] < 0).any():
        raise ValueError("bad dividend")
    m.div = np.zeros_like(m.c)
    m.pay = np.zeros_like(m.c, int)
    m.split = np.ones_like(m.c)
    for role, day, factor in [(1, "2022-08-29", 1.14539), (6, "2023-01-16", 10.0)]:
        if day in dates:
            m.split[dates.get_loc(day), role] = factor
    for role, dt, amt, pay in frame.loc[
        frame["div"] > 0, ["role", "date", "div", "pay"]
    ].values:
        if pd.isna(pay) or pd.Timestamp(pay) < pd.Timestamp(dt):
            raise ValueError("bad payment")
        m.div[dates.get_loc(dt), role] = amt
        m.pay[dates.get_loc(dt), role] = dates.searchsorted(pay)
    m.start = m.d.searchsorted(mo.start_time)
    m.months = [mo]
    week = m.d.to_period("W")
    m.t = np.flatnonzero(week[1:] != week[:-1]) + 1
    if pd.Timestamp("2023-12-01") in dates:
        m.t = np.union1d(m.t, [dates.get_loc("2023-12-01")])
    m.t = m.t[m.t >= 122]
    m.keep = m.t >= m.start
    arms, info, *_ = research(m)
    result = []
    for k in ("ewma", "challenge"):
        for asset, w in zip(ids, arms[k][-1]):
            result.append(
                dict(
                    decision_time=str(now),
                    data_available_until=str(stamp.max()),
                    asset_id=asset,
                    target_weight=float(w),
                    strategy_id=k,
                    reason_code="WEEKLY",
                    risk_state=info.iloc[-1][["equity_guard", "gold_guard"]]
                    .astype(int)
                    .tolist(),
                    next_open=str(nxt),
                )
            )
    return result


def submit_local(db, frame, nxt, asof, fee, enabled, prospective=False):
    with closing(sqlite3.connect(db)) as cx, cx:
        cx.execute("BEGIN IMMEDIATE")
        cx.execute(
            "CREATE TABLE IF NOT EXISTS decisions (event TEXT PRIMARY KEY, digest TEXT, record TEXT)"
        )
        cx.execute("CREATE TABLE IF NOT EXISTS errors (event TEXT, reason TEXT)")
        try:
            if pd.Timestamp(nxt).tz is None:
                raise ValueError("timezone required")
            nxt = pd.Timestamp(nxt).tz_convert("Asia/Shanghai").isoformat()
            from trial_trace import fingerprints

            if prospective:
                instant = pd.Timestamp.now(tz="Asia/Shanghai")
                if not pd.Timedelta(0) <= instant - pd.Timestamp(asof) <= pd.Timedelta(
                    minutes=5
                ) or instant >= pd.Timestamp(nxt):
                    raise ValueError("invalid prospective recording time")
                cx.execute(
                    "CREATE TABLE IF NOT EXISTS freeze (id INTEGER PRIMARY KEY CHECK(id=1), config TEXT)"
                )
                frozen = json.dumps(fingerprints(), sort_keys=True)
                cx.execute("INSERT OR IGNORE INTO freeze VALUES (1,?)", (frozen,))
                if cx.execute("SELECT config FROM freeze").fetchone()[0] != frozen:
                    raise ValueError("frozen program changed")
            inputs = frame.sort_values(["date", "role"]).to_csv(
                index=False, lineterminator="\n"
            )
            doc = json.dumps(
                dict(
                    mode="prospective" if prospective else "rehearsal",
                    targets=generate(frame, nxt, asof, fee, enabled),
                    **fingerprints(),
                    input_hash=sha256(inputs.encode()).hexdigest(),
                ),
                sort_keys=True,
            )
            h = sha256(doc.encode()).hexdigest()
            if prospective and pd.Timestamp.now(tz="UTC") >= pd.Timestamp(nxt):
                raise ValueError("execution already started")
            old = cx.execute(
                "SELECT digest FROM decisions WHERE event=?", (nxt,)
            ).fetchone()
            if old and old[0] != h:
                raise ValueError("conflicting replay")
            cx.execute("INSERT OR IGNORE INTO decisions VALUES (?,?,?)", (nxt, h, doc))
            cx.execute(
                "CREATE TABLE IF NOT EXISTS stamps (event TEXT PRIMARY KEY, receipt TEXT, digest TEXT)"
            )
            cx.execute(
                "INSERT OR IGNORE INTO stamps VALUES (?,?,?)",
                (nxt, pd.Timestamp.now(tz="UTC").isoformat(), h),
            )
            return h
        except Exception as exc:
            cx.execute("INSERT INTO errors VALUES (?,?)", (nxt, str(exc)))
            cx.commit()
            raise


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ["input", "next", "asof", "db", "fee"]:
        a.add_argument("--" + k, required=True)
    a.add_argument("--enabled", action="store_true")
    a.add_argument("--prospective", action="store_true")
    b = a.parse_args()
    print(
        submit_local(
            b.db,
            pd.read_csv(b.input),
            b.next,
            b.asof,
            float(b.fee),
            b.enabled,
            b.prospective,
        )
    )
