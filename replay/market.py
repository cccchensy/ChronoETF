"""One cash ledger for every arm. All indices refer to exchange sessions."""

import re

import numpy as np
import pandas as pd
from fetch import PRIMARY, TRANSFER
from numba import njit
from sessions import require_grid

K = 1000000.0


class Market:
    def __init__(self, path, transfer=False):
        self.codes = (TRANSFER + PRIMARY[3:]) if transfer else PRIMARY.copy()

        def frames(suffix):
            return [
                pd.read_csv(
                    path / f"{c}_{suffix}.csv", index_col=0, parse_dates=True
                ).loc["2021-12":"2026-11"]
                for c in self.codes
            ]

        raw, adj = frames("raw"), frames("hfq")
        self.d = raw[0].index
        require_grid(self.d, "2021-12-01", "2026-11-30")
        for f in raw + adj:
            if not (
                f.index.equals(self.d)
                and self.d.is_unique
                and self.d.is_monotonic_increasing
                and np.isfinite(f.values).all()
                and (f.values > 0).all()
                and (f.high >= f[["open", "close"]].max(axis=1)).all()
                and (f.low <= f[["open", "close"]].min(axis=1)).all()
            ):
                raise ValueError("data quality")

        def col(fs, k):
            return np.column_stack([f[k].values for f in fs]).astype(float)

        self.o, self.c, self.l = map(lambda k: col(raw, k), ["open", "close", "lots"])
        self.blocked = col(raw, "high") == col(raw, "low")
        self.a, self.z = col(adj, "close"), col(adj, "open")
        self.div = np.zeros_like(self.o)
        self.pay = np.zeros_like(self.o, int)
        self.split = np.ones_like(self.o)
        for j, c in enumerate(self.codes):
            for _, _, dt, amt, pay in pd.read_csv(path / f"{c}_div.csv").values:
                if dt in self.d:
                    i = self.d.get_loc(dt)
                    self.div[i, j] = float(re.search(r"现金([0-9.]+)", amt)[1]) / 10
                    self.pay[i, j] = self.d.searchsorted(pay)
            for asset, dt, k in [
                ("510500", "2022-08-29", 1.14539),
                ("511220", "2023-01-16", 10.0),
            ]:
                if c == asset:
                    self.split[self.d.get_loc(dt), j] = k
        self.start = self.d.searchsorted("2024-12-01" if transfer else "2023-12-01")
        self.months = pd.period_range(self.d[self.start], self.d[-1], freq="M")
        self.cal = pd.date_range(self.d[self.start].replace(day=1), "2026-11-30")
        week = self.d.to_period("W")
        self.t = np.union1d(np.where(week[1:] != week[:-1])[0] + 1, [self.start])
        self.t = self.t[self.t >= 122]
        self.keep = self.t >= self.start

    def book(self, w, start=None, end=None, capital=K, fee=1.0, delay=False):
        i = self.start if start is None else start
        n = len(self.d) if end is None else end
        target = np.full((n - i, len(self.codes)), -1.0)
        at = self.t[(self.t >= i) & (self.t < n)] - i
        if len(w) == len(self.t):
            w = w[(self.t >= i) & (self.t < n)]
        assert len(at) == len(w)
        if delay:
            target[at[1:]] = w[:-1]
        else:
            target[at] = w
        return ledger(
            self.o,
            self.c,
            self.l,
            self.div,
            self.pay,
            self.split,
            target,
            i,
            capital,
            fee,
            self.blocked,
        )


@njit(cache=True)
def ledger(o, c, l, div, pay, split, w, start, capital, fee, blocked=None):
    n, h = w.shape
    qty = np.zeros(h)
    cash = capital
    rec = 0.0
    due = np.zeros(len(o) + 1)
    path = np.zeros((n, 10))
    detail = np.zeros((n, h, 9))
    last = capital
    for b in range(n):
        i = start + b
        cash += due[i]
        rec -= due[i]
        for j in range(h):
            qty[j] = np.ceil(qty[j] * split[i, j])
            d = qty[j] * div[i, j]
            if d:
                if pay[i, j] < i:
                    raise ValueError("invalid payment date")
                if pay[i, j] == i:
                    cash += d
                else:
                    rec += d
                    due[pay[i, j]] += d
            detail[b, j, 5] = d
        if (
            not np.isfinite(w[b]).all()
            or not np.isfinite(o[i]).all()
            or not np.isfinite(c[i]).all()
            or np.min(o[i]) <= 0
            or np.min(c[i]) <= 0
        ):
            raise ValueError("unusable valuation")
        eq = cash + rec + qty @ o[i]
        pre = qty * o[i] / eq
        path[b, 0] = eq
        path[b, 1] = cash + rec + qty @ c[i]
        breach = np.max(pre) > 0.30 or (b > 0 and path[b - 1, 7] > 0.30)
        if b == n - 1 or w[b, 0] >= 0 or breach:
            goal = qty.copy()
            if b == n - 1:
                goal *= 0.0
            elif w[b, 0] >= 0:
                goal = np.floor(w[b] * eq / o[i] / 100 + 1e-10) * 100
            else:
                goal = np.minimum(qty, np.floor(0.295 * eq / o[i] / 100) * 100)
            if breach:
                goal = np.minimum(
                    goal, np.minimum(qty, np.floor(0.295 * eq / o[i] / 100) * 100)
                )
            delta = goal - qty
            for j in np.argsort(delta):
                if not delta[j]:
                    continue
                detail[b, j, 0] = delta[j]
                prior_lots = l[i - 1, j] if i > 0 else 0.0
                # At the open only yesterday's liquidity is known. Resolve participation at session end.
                today = l[i, j]
                if (
                    not np.isfinite(prior_lots)
                    or not np.isfinite(today)
                    or prior_lots <= 0
                    or today <= 0
                    or (blocked is not None and blocked[i, j])
                ):
                    continue
                # Conservative directional proxy; a strong rally must not itself forbid a sale.
                if (
                    i
                    and split[i, j] == 1
                    and np.sign(delta[j]) * (c[i, j] / c[i - 1, j] - 1) >= 0.099
                ):
                    continue
                capacity = min(
                    1000000, int(prior_lots * 0.01) * 100, int(today * 0.01) * 100
                )
                num = max(-capacity, min(capacity, delta[j]))
                if not num:
                    continue
                while True:
                    part = abs(num) / (100 * today)
                    friction = (
                        0.0002 + 0.0003 + 0.0002 * max(1.0, np.sqrt(part / 0.001))
                    ) * fee
                    px = (
                        c[i, j]
                        + np.sign(num) * np.ceil(c[i, j] * friction * 1000) * 0.001
                    )
                    if num <= 0 or num * px + max(5.0, num * px * 0.0003) * fee <= cash:
                        break
                    num -= 100
                if num == 0 or px <= 0:
                    continue
                commission = max(5.0, abs(num) * px * 0.0003) * fee if num else 0.0
                cash -= num * px + commission
                qty[j] += num
                detail[b, j, 1] = num
                detail[b, j, 2] = px
                detail[b, j, 3] = commission
                detail[b, j, 4] = num * (px - c[i, j])
                path[b, 5] += abs(num * px) / eq
                path[b, 6] += detail[b, j, 4] + commission
        nav = cash + rec + qty @ c[i]
        path[b, 2] = nav
        path[b, 3] = cash
        path[b, 4] = rec
        path[b, 7] = np.max(qty * c[i]) / nav
        path[b, 8] = qty @ c[i] / nav
        path[b, 9] = np.max(pre)
        for j in range(h):
            detail[b, j, 6] = qty[j]
            detail[b, j, 7] = qty[j] * c[i, j]
            old = detail[b - 1, j, 7] if b else 0.0
            detail[b, j, 8] = (
                detail[b, j, 7]
                - old
                - detail[b, j, 1] * detail[b, j, 2]
                - detail[b, j, 3]
                + detail[b, j, 5]
            )
        assert (
            cash >= -1e-5
            and np.min(qty) >= 0
            and abs(nav - last - detail[b, :, 8].sum()) < 1e-5
        )
        last = nav
    return path, detail


def returns(m, p, K0=K):
    v = pd.Series(p[:, 2], index=m.d[m.start :]).reindex(m.cal).ffill().fillna(K0)
    return v / v.shift(1, fill_value=K0) - 1


def stats(m, p, k=K):
    r = returns(m, p, k)
    v = np.r_[k, p[:, :3].flatten()]
    dd = (1 - v / np.maximum.accumulate(v)).max()
    a = (v[-1] / k) ** (365 / len(r)) - 1
    h = (1 + r).resample("ME").prod() - 1
    pos = h[h > 0]
    return dict(
        sharpe=r.mean() * np.sqrt(365) / r.std() if r.std() > 0 else 0,
        cagr=a,
        mdd=dd,
        vol=r.std() * np.sqrt(365),
        calmar=a / dd if dd else 0,
        months=len(pos),
        H=pos.max() / pos.sum() if len(pos) else 1,
        total=v[-1] / k - 1,
        turn=p[:, 5].sum(),
        gross=p[:, 8].mean(),
        fees=p[:, 6].sum(),
        peak=p[:, [7, 9]].max(),
        sortino=r.mean()
        * np.sqrt(365)
        / max(1e-14, np.sqrt(np.mean(np.minimum(r, 0) ** 2))),
    )
