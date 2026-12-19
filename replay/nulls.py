import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from market import Market, stats
from model import research

SEED = 20260917


def null(args):
    folder, n = args
    m = Market(folder)
    rng = np.random.default_rng(SEED + n)
    r = m.c[1 : m.start] / m.c[: m.start - 1] - 1
    x = np.clip(r[rng.integers(len(r), size=len(m.c))], -0.2, 0.2) * rng.choice(
        [-1.0, 1.0], (len(m.c), 1)
    )
    # Preserve product scales, sample volumes separately. Fixed spread in the engine.
    m.c = m.a = m.c[0] * np.cumprod(1 + x, axis=0)
    m.o = m.z = np.vstack([m.c[0] / (1 + x[0]), m.c[:-1]])
    m.l = m.l[rng.integers(m.start, size=len(m.l))]
    m.blocked[:] = False
    m.div[:] = 0
    m.split[:] = 1
    arms = research(m)[0]
    return [
        n,
        SEED + n,
        *[
            stats(m, m.book(arms[k])[0])["sharpe"]
            for k in ("challenge", "ewma", "Bstar")
        ],
    ]


def run(folder, out, n=100):
    with ProcessPoolExecutor(max_workers=4) as p:
        a = []
        for row in p.map(null, [(folder, k) for k in range(n)]):
            a.append(row)
            if len(a) % 10 == 0:
                print(len(a), flush=True)
    pd.DataFrame(a, columns=["rep", "seed", "challenge", "ewma", "Bstar"]).to_csv(
        out / "null.csv", index=False
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
