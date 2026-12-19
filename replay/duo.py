import numpy as np
from model import limit


def blend(m, x, y, span=60, odds=1.0, gate="none"):
    recent = (
        m.roll[:, -span:] if span <= 60 else m.x[m.t[:, None] + np.arange(-span, 0)]
    )
    xvol = np.std((recent @ x[..., None])[..., 0], axis=1)
    yvol = np.std((recent @ y[..., None])[..., 0], axis=1)
    a = odds * xvol / np.maximum(odds * xvol + yvol, 1e-10)
    if gate == "breadth":
        a[(y[:, :4] > 0).sum(1) < 2] = 0
    if gate == "consensus":
        a[(y[:, :3] > 0).sum(1) < 2] = 0
    if gate == "nonequity":
        a[y[:, :3].sum(1) == 0] = 0
    if gate == "empty":
        a[y[:, :4].sum(1) == 0] = 0
    if gate == "relative":
        a[yvol >= 0.1 / np.sqrt(252)] = 0
    if gate == "fixed":
        a[:] = 0.5
    return limit(m, (1 - a[:, None]) * x + a[:, None] * y), a
