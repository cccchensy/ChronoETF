from datetime import datetime, timezone

import numpy as np
import pandas as pd
from market import K
from model import limit, pool, scale
from scipy.optimize import brentq


def windows(
    m,
    ew,
    fee=1.0,
    capital=K,
    delay=False,
    alpha=0.06,
    level=0.75,
    entry=0.8,
    leave=0.55,
    cutback=0.8,
):
    trials = pool(m)
    rows = []
    m.validation_paths = []
    for mo in m.months:
        lo = m.d.searchsorted((mo - 24).start_time)
        bounds = m.d.searchsorted([(mo - k).start_time for k in [12, 9, 6, 3, 0]])
        vew = ew.copy()
        for i, (l, h) in enumerate(zip(bounds, bounds[1:])):
            test = np.where((m.t >= l) & (m.t < h))[0]
            tr = np.where((m.t >= lo + 122) & (m.t + 5 < min(l, m.t[test[0]] - 1)))[0]
            assert len(tr) > 6

            def ewma(j):
                z = m.x[lo + 1 : m.t[j], :4] @ m.project[j]
                a = alpha * (1 - alpha) ** np.arange(len(z) - 1, -1, -1)
                a[0] /= alpha
                return a @ (z * z)

            raw = np.array([ewma(j) for j in tr])
            cal = np.mean(m.y[tr] / raw)
            goal = brentq(
                lambda z: scale(z, raw * cal).mean() - level,
                0,
                np.sqrt((raw * cal).max()) * 1.1,
            )
            hi, low = np.quantile(m.trail[tr], [entry, leave], axis=0)
            active = np.zeros(2, bool)
            for j in np.arange(tr[0], test[-1] + 1):
                active = np.where(active, m.trail[j] > low, m.trail[j] >= hi)
                if j >= test[0]:
                    b = m.base[j].copy()
                    b[:4] *= scale(goal, cal * ewma(j))
                    b[:3] *= cutback if active[0] else 1
                    b[3] *= cutback if active[1] else 1
                    vew[j, :5] = b
            vew = limit(m, vew)
            for key, w in dict(ewma=vew, **trials).items():
                t0 = datetime.now(timezone.utc).isoformat()
                p, _ = m.book(w, l, h, capital, fee, delay)
                m.validation_paths.append(
                    (
                        str(mo),
                        i,
                        key,
                        l,
                        h,
                        np.diff(np.r_[capital, p[:, 2]]) / np.r_[capital, p[:-1, 2]],
                    )
                )
                v = np.r_[capital, p[:, :3].flatten()]
                rows.append(
                    [
                        str(mo),
                        i,
                        key,
                        m.d[m.t[tr[-1]] + 5],
                        m.d[m.t[test[0]] - 1],
                        v[-1] / capital - 1,
                        (1 - v / np.maximum.accumulate(v)).max(),
                        p[:, 5].sum(),
                        t0,
                        datetime.now(timezone.utc).isoformat(),
                    ]
                )
    return pd.DataFrame(
        rows,
        columns="month fold model maturity decision net dd turn started_utc finished_utc".split(),
    )


def choose(m, arms, df, risk=1, rule="se", hurdle=1.0):
    w = arms["ewma"].copy()
    selections = []
    for mo, g in df.groupby("month"):
        scores = g.assign(score=g.net - risk * g.dd).pivot(
            index="model", columns="fold", values="score"
        )
        dif = scores.sub(scores.loc["ewma"])
        if rule == "se":
            good = dif.mean(1) > hurdle * dif.std(axis=1) / 2
        else:
            good = dif.min(axis=1) > 0
        good.loc["ewma"] = True
        key = scores[good].mean(1).idxmax()
        test = m.period == pd.Period(mo)
        w[test] = arms[key][test]
        selections.append(
            [mo, key, good.sum(), scores.loc[key].mean(), scores.loc["ewma"].mean()]
        )
    return w, pd.DataFrame(
        selections, columns=["month", "pick", "eligible", "score", "reference"]
    )
