"""Monthly rolling validation for a previously explored ETF strategy pool."""

import numpy as np
import pandas as pd
from market import K
from numba import njit
from scipy.optimize import brentq


@njit(cache=True)
def erc(cov):
    h = len(cov)
    x = 1 / np.sqrt(np.maximum(np.diag(cov), 1e-15))
    for _ in range(200):
        before = x.copy()
        for j in range(h):
            v = max(1e-15, cov[j, j])
            other = cov[j] @ x - v * x[j]
            x[j] = (np.sqrt(other**2 + 4 * v) - other) / (2 * v)
        if np.max(np.abs(x / before - 1)) < 1e-11:
            break
    return x / x.sum()


def shrink(x, a):
    cov = np.cov(x, rowvar=False)
    return cov * (1 - a) + np.diag(cov.diagonal()) * a


def base(x):
    ratio = 1 / np.maximum(x[:, :3].std(0), 1e-10)
    ratio /= ratio.sum()
    w = erc(shrink(np.c_[x[:, :3] @ ratio, x[:, 3:5]], 0.1))
    cap = np.array([0.65, 0.45, 0.7])
    for _ in range(3):
        if (w <= cap + 1e-14).all():
            break
        high = w >= cap
        w[high] = cap[high]
        w[~high] *= (1 - w[high].sum()) / w[~high].sum()
    return np.r_[w[0] * ratio, w[1:]]


def scale(g, v):
    return np.clip(g / np.sqrt(np.maximum(v, 1e-10)), 0.35, 1.0)


def budget(m, ix, cut, w, raw, cal, fee, level):
    ends = np.r_[ix[1:], cut]
    held = ends - ix
    capital = w[:, :4].sum(1) * held
    g = brentq(
        lambda z: np.average(scale(z, raw), weights=capital) - level,
        0,
        np.sqrt(raw.max()) * 1.1,
    )
    orders = ix - ix[0]
    o = m.z[ix[0] : cut, :5]
    c = m.a[ix[0] : cut, :5]
    own = np.repeat(np.arange(len(ix)), held)

    def sd(amp):
        alloc = w.copy()
        alloc[:, :4] *= amp[:, None]
        q = alloc / o[orders]
        cash = 1 - alloc.sum(1)
        old = q[:-1] * o[orders[1:]]
        eq = old.sum(1) + cash[:-1]
        fees = (
            0.0010
            * fee
            * np.abs(alloc - np.vstack([np.zeros(5), old / eq[:, None]])).sum(1)
        )
        marks = (q[own] * c).sum(1) + cash[own]
        r = marks / np.r_[1, marks[:-1]]
        r[orders] = marks[orders] * (1 - fees) * np.r_[1, eq / marks[orders[1:] - 1]]
        return r.std(ddof=1)

    ref = sd(scale(g, raw))
    return brentq(lambda z: sd(scale(z, cal)) - ref, 0, np.sqrt(cal.max()) * 1.01)


def prepare(m):
    m.x = np.diff(np.log(m.a), axis=0, prepend=np.nan)
    m.u = np.diff(np.log(m.z), axis=0, prepend=np.nan)
    m.roll = m.x[m.t[:, None] + np.arange(-60, 0)]
    m.base = np.array([base(x) for x in m.roll])
    m.groups = np.c_[m.base[:, :3].sum(1), m.base[:, 3]]
    m.project = m.base[:, :4] / m.groups.sum(1, keepdims=True)

    def downside(x, w):
        v = np.c_[x[:, :3] @ (w[:3] / w[:3].sum()), x[:, 3]]
        return np.maximum.reduce(
            [
                np.where(
                    (v[-h:] < 0).sum(0) > h / 2,
                    np.maximum(
                        0,
                        -v[-h:].sum(0)
                        / np.maximum(np.linalg.norm(v[-h:], axis=0), 1e-8),
                    ),
                    0,
                )
                for h in (10, 20)
            ]
        )

    m.trail = np.array([downside(x, b) for x, b in zip(m.roll, m.base)])
    m.y = np.array(
        [
            np.mean((m.u[t + 1 : t + 6, :4] @ w) ** 2) if t + 5 < len(m.d) else np.nan
            for t, w in zip(m.t, m.project)
        ]
    )
    m.period = m.d[m.t].to_period("M")


def limit(m, w):
    w = np.clip(w, 0, 0.295)
    w[:, :4] = np.minimum(0.25, w[:, :4])
    w[:, 5:] = np.minimum(0.275, w[:, 5:])
    vol = (m.roll @ w[..., None])[..., 0].std(1, ddof=1) * np.sqrt(252)
    return w / np.maximum.reduce([np.ones(len(w)), vol / 0.1, w.sum(1)])[:, None]


def core(m, fee=1, alpha=0.06, level=0.75, cutback=0.8, entry=0.8, leave=0.55):
    raw = np.zeros(len(m.t))
    info = []
    folds = []
    for month in m.months:
        lo, mid = m.d.searchsorted([(month - 24).start_time, month.start_time])
        test = np.where(m.period == month)[0]
        if not len(test):
            continue
        cut = min(mid, m.t[test[0]] - 1)
        ix = np.where((m.t >= lo + 122) & (m.period <= month))[0]
        train = ix[m.t[ix] + 5 < cut]
        for j in ix:
            moves = m.x[lo + 1 : m.t[j], :4] @ m.project[j]
            coef = alpha * (1 - alpha) ** np.arange(len(moves) - 1, -1, -1)
            coef[0] /= alpha
            raw[j] = coef @ (moves * moves)
        val = []
        cal = []
        for k in range(4):
            l, h = m.d.searchsorted(
                [(month - 12 + k * 3).start_time, (month - 9 + k * 3).start_time]
            )
            v = train[(m.t[train] >= l) & (m.t[train] < h)]
            a = train[m.t[train] + 5 < min(l, m.t[v[0]] - 1)]
            assert len(a) > 5 and m.t[a[-1]] + 5 < m.t[v[0]] - 1
            val.extend(v)
            cal.extend(raw[v] * np.mean(m.y[a] / raw[a]))
            folds.append(
                [
                    month,
                    k,
                    m.d[lo],
                    m.d[m.t[a[-1]] + 5],
                    m.d[m.t[v[0]] - 1],
                    len(a),
                    len(v),
                ]
            )
        goal = budget(
            m, m.t[val], cut, m.base[val], raw[val], np.array(cal), fee, level
        )
        est = raw[test] * np.mean(m.y[train] / raw[train])
        upper = np.maximum(np.quantile(m.trail[train], entry, axis=0), 1e-8)
        lower = np.quantile(m.trail[train], leave, axis=0)
        active = np.zeros(2, bool)
        for j in ix:
            active = np.where(active, m.trail[j] > lower, m.trail[j] >= upper)
            if j in test:
                amp = scale(goal, est[np.searchsorted(test, j)])
                info.append(
                    [
                        m.d[m.t[j] - 1],
                        m.d[m.t[j]],
                        m.d[m.t[train[-1]] + 5],
                        goal,
                        amp,
                        *active,
                    ]
                )
    f = pd.DataFrame(
        info,
        columns="decision execution max_label goal amp equity_guard gold_guard".split(),
    )
    b = np.zeros((len(m.t), m.a.shape[1]))
    b[:, :5] = m.base
    b[:, 5:] = np.maximum(0, b[:, 4:5] - 0.30) / (b.shape[1] - 5)
    off = b.copy()
    off[m.keep, :4] *= f.amp.values[:, None]
    on = off.copy()
    on[m.keep, :3] *= np.where(f.equity_guard, cutback, 1)[:, None]
    on[m.keep, 3] *= np.where(f.gold_guard, cutback, 1)
    fixed = b.copy()
    fixed[:, :4] *= 0.75
    return limit(m, on), limit(m, off), limit(m, fixed), f, folds


FAMILIES = {
    "trend": [60, 20, 40, 90, 120],
    "reversal": [20, 1, 5, 10, 15],
    "beta": [60, 20, 40, 90, 120],
    "variance": [20, 10, 40, 60, 90],
}


def pool(m):
    out = {}
    for family, grid in FAMILIES.items():
        for h in grid:
            r = m.x[m.t[:, None] + np.arange(-h, 0)]
            if family == "trend":
                w = (r.sum(1) > 0).astype(float)
            if family == "reversal":
                w = (r.sum(1) < 0).astype(float)
            if family == "beta":
                benchmark = r.mean(2)
                b = (
                    r * (benchmark - benchmark.mean(1, keepdims=True))[:, :, None]
                ).sum(1)
                w = (b <= np.median(b, axis=1, keepdims=True)).astype(float)
            if family == "variance":
                w = 1 / np.maximum(r.var(1), 1e-12)
            out[f"{family}_{h}"] = limit(m, w / np.maximum(w.sum(1, keepdims=True), 1))
    return out


def score(m, w, l, h, capital, fee, delay):
    p = m.book(w, l, h, capital, fee, delay)[0]
    r = np.diff(np.r_[capital, p[:, 2]]) / np.r_[capital, p[:-1, 2]]
    n = (m.d[h - 1] - m.d[l]).days + 1
    s = np.sqrt(max(0.0, (r @ r - r.sum() ** 2 / n) / (n - 1)))
    return r.sum() / n * np.sqrt(365) / s if s > 0 else 0.0


def research(m, capital=K, fee=1.0, delay=False, **params):
    prepare(m)
    band = params.pop("band", 0.015)
    odds = params.pop("odds", 2.0)
    risk = params.pop("risk", 1.0)
    span = params.pop("span", 60)
    anchor = params.pop("anchor", 90)
    hurdle = params.pop("hurdle", 1.0)
    orig, off, fixed, detail, folds = core(m, fee, **params)
    trials = pool(m)
    family = np.mean(list(trials.values()), axis=0)
    er = np.array(
        [
            erc(
                shrink(
                    m.x[m.d.searchsorted(m.d[i - 1] - pd.Timedelta(days=59)) : i], 0.20
                )
            )
            for i in m.t
        ]
    )
    fixedset = {k: trials[k] for k in list(trials)[::5]}
    buy = np.full_like(orig, -1.0)
    equal = limit(m, np.full_like(orig, 1 / orig.shape[1]))
    buy[m.keep.argmax()] = equal[m.keep.argmax()]
    fixedset.update(family=family, erc=limit(m, er), hold=buy, flat=np.zeros_like(orig))
    choose = orig.copy()
    winner = orig.copy()
    best = orig.copy()
    scores = []
    selection = []
    baselines = []
    for mo in m.months:
        l, h, end = m.d.searchsorted(
            [(mo - 24).start_time, (mo - 6).start_time, mo.start_time]
        )
        test = np.where(m.period == mo)[0]
        if not len(test):
            continue
        end = min(end, m.t[test[0]])

        # all training objects are closed before any test orders
        def sr(w, a, b):
            return score(m, w, a, b, capital, fee, delay)

        def highest(d):
            return min(d, key=lambda k: (-d[k], k))

        bound = m.d.searchsorted(
            [(mo - j).start_time for j in (12, 9, 6, 3)]
        ).tolist() + [end]
        candidates = {}
        first = {}
        for k, w in trials.items():
            values = [sr(w, a, b) for a, b in zip(bound, bound[1:])]
            scores.append([mo, k, *values])
            candidates[k] = np.mean(values)
            first[k] = sr(w, l + 121, h)
        family_ids = [
            highest({k: v for k, v in candidates.items() if k.startswith(f + "_")})
            for f in FAMILIES
        ]
        choose[test] = np.mean([trials[k][test] for k in family_ids], axis=0)
        win = highest(first)
        winner[test] = trials[win][test]
        bh = buy.copy()
        bh[:] = -1
        first_ix = np.where(m.t >= h)[0][0]
        bh[first_ix] = equal[first_ix]
        panel = {**fixedset, "winner": trials[win], "hold": bh}
        ranking = {k: sr(w, h, end) for k, w in panel.items()}
        bid = highest(ranking)
        baselines.extend([[mo, k, x] for k, x in ranking.items()])
        best[test] = panel[bid][test]
        if bid == "hold" and (not selection or selection[-1][-1] != "hold"):
            best[test[0]] = equal[test[0]]
        selection.append([mo, m.d[end - 1], *family_ids, win, bid])

    def blend(x, y):
        return limit(m, 0.80 * x + 0.20 * y)

    arms = dict(
        ewma=orig,
        challenge=blend(orig, choose),
        no_filter=blend(orig, family),
        no_state=blend(off, choose),
        no_adapt=blend(fixed, choose),
        ewma_no_guard=off,
        Bstar=best,
        winner=winner,
        **{**fixedset, **trials},
    )
    from duo import blend as allocate
    from screen import choose as select
    from screen import windows

    validation = windows(m, orig, fee, capital, delay, **params)
    switch, picks = select(m, arms, validation, risk, hurdle=hurdle)
    trend = arms["trend_" + str(anchor)]
    combo, mix = allocate(m, switch, trend, span, odds)
    flags = m.period.astype(str).isin(picks.loc[picks.pick == "ewma", "month"])
    no_guard = switch.copy()
    no_guard[flags] = off[flags]
    arms.update(
        legacy=arms["challenge"],
        challenge=combo,
        switch=switch,
        equal_pool=family,
        no_filter=allocate(m, family, trend, span, odds)[0],
        no_trend=switch.copy(),
        no_band=combo.copy(),
        no_adapt=allocate(m, switch, trend, gate="fixed")[0],
        no_state=allocate(m, no_guard, trend, span, odds)[0],
    )
    from overlay import adjust

    for key in (
        "challenge",
        "no_filter",
        "no_state",
        "no_adapt",
        "no_trend",
        "equal_pool",
    ):
        arms[key] = adjust(m, arms[key], band, "buy")
    detail["trend_share"] = mix[m.keep]
    detail["switch"] = (
        picks.set_index("month").pick.loc[m.period[m.keep].astype(str)].values
    )
    m.picks = picks
    m.validation = validation
    return arms, detail, folds, scores, selection, baselines
