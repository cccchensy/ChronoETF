import numpy as np
from model import limit


def adjust(m, w, band=0.0, style="both"):
    if not band:
        return w
    a = w.copy()
    for j in np.flatnonzero(m.keep):
        if not j or m.period[j] != m.period[j - 1]:
            continue
        u = a[j - 1] * m.a[m.t[j] - 1] / m.z[m.t[j - 1]]
        u /= 1 - a[j - 1].sum() + u.sum()
        gap = w[j] - u
        keep = (w[j] > 0) & (abs(gap) < band)
        if style == "buy":
            keep &= gap > 0
        if style == "held":
            keep &= u > 0
        a[j] = np.where(keep, u, w[j])
        if style == "edge":
            a[j] = np.where(w[j] > 0, w[j] - np.clip(gap, -band, band), 0)
        a[j] = np.clip(a[j], 0, [0.25] * 4 + [0.295] + [0.275] * (len(u) - 5))
        a[j] /= max(1, a[j].sum(), (m.roll[j] @ a[j]).std(ddof=1) * np.sqrt(252) / 0.10)
    return a


def trend_rule(m, w, mode):
    if mode == "raw":
        return w
    if mode.startswith("avg"):
        n = int(mode[3:])
        return limit(
            m, np.array([w[max(0, j + 1 - n) : j + 1].mean(0) for j in range(len(w))])
        )
    if mode.startswith("vol"):
        u = (w > 0) / np.maximum(m.roll.std(1), 1e-8) ** float(mode[3:])
        return limit(m, u / np.maximum(u.sum(1, keepdims=True), 1e-8))
    if mode == "guard":
        x = m.roll[:, -20:, :4]
        z = np.maximum(0, -x.sum(1) / np.maximum(np.linalg.norm(x, axis=1), 1e-8))
        u = w.copy()
        u[:, :4] *= 1 / (1 + z)
        return limit(m, u)
    raise ValueError(mode)
