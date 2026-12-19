"""Offline research entry point."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fetch import manifest
from market import PRIMARY, K, Market, returns, stats
from model import research
from nulls import run as run_null
from tests import SEED, attr, dsr, paired, random_control


def save(m, out):
    arms, info, folds, scores, selection, base = research(
        m, **json.loads(Path("protocol.json").read_text())["parameters"]
    )
    m.picks.to_csv(out / "picks.csv", index=False)
    m.validation.to_csv(out / "screen_validation.csv", index=False)
    info.to_csv(out / "signals.csv", index=False)
    for fname, d, cols in [
        (
            "folds",
            folds,
            "month fold start train_last_label valid_first_signal train_n valid_n",
        ),
        ("validation", scores, "month trial v1 v2 v3 v4"),
        (
            "selection",
            selection,
            "month data_end trend reversal beta variance winner Bstar",
        ),
        ("baseline_validation", base, "month baseline sharpe"),
    ]:
        pd.DataFrame(d, columns=cols.split()).to_csv(
            out / (fname + ".csv"), index=False
        )
    books = {k: m.book(w) for k, w in arms.items()}
    summary = pd.DataFrame({k: stats(m, p) for k, (p, d) in books.items()}).T
    summary.index.name = "model"
    summary.to_csv(out / "scores.csv")
    tab = pd.DataFrame({k: returns(m, p) for k, (p, d) in books.items()})
    tab.to_csv(out / "returns.csv")
    ((1 + tab).cumprod() * K).to_csv(out / "nav.csv")
    ((1 + tab).resample("ME").prod() - 1).to_csv(out / "monthly.csv")
    ledger = []
    hold = []
    decisions = []
    for k, (p, d) in books.items():
        ledger.append(
            pd.DataFrame(
                p,
                columns="open_pre close_pre nav cash receivable turnover friction max_close gross_close max_open".split(),
            ).assign(date=m.d[m.start :], model=k)
        )
        z = pd.DataFrame(
            d.reshape(-1, 9),
            columns="request fill price commission slippage dividend shares value pnl".split(),
        )
        z["date"] = np.repeat(m.d[m.start :], len(m.codes))
        z["asset_id"] = np.tile(m.codes, len(p))
        z["model"] = k
        hold.append(z)
        for j in np.where(m.keep)[0]:
            i = m.t[j]
            w = arms[k][j].copy()
            if i == len(m.d) - 1:
                w[:] = 0
            if w[0] < 0:
                w = (
                    d[i - m.start - 1, :, 7] / p[i - m.start - 1, 2]
                    if i > m.start
                    else np.zeros(len(m.codes))
                )
            state = info.loc[j - m.keep.argmax()]
            for asset, weight in zip(m.codes, w):
                reason = (
                    "EXIT"
                    if i == len(m.d) - 1
                    else ("NO_TRADE" if k == "flat" or arms[k][j, 0] < 0 else "WEEKLY")
                )
                risk = (
                    "E"
                    + str(int(state.equity_guard))
                    + "G"
                    + str(int(state.gold_guard))
                    if k in ["ewma", "challenge", "no_filter"]
                    else "COMMON"
                )
                decisions.append(
                    [
                        str(m.d[i - 1].date()) + "T16:00:00+08:00",
                        str(m.d[i - 1].date()) + "T15:00:00+08:00",
                        m.d[i],
                        asset,
                        weight,
                        k,
                        reason,
                        risk,
                    ]
                )
    pd.concat(ledger).to_csv(out / "ledger.csv", index=False)
    h = pd.concat(hold)
    h.to_csv(
        out / "holdings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    orders = h[h.request.ne(0)].copy()
    orders["status"] = np.select(
        [orders.fill == 0, orders.fill != orders.request],
        ["REJECTED", "PARTIAL"],
        "FILLED",
    )
    days = m.d.get_indexer(orders.date)
    assets = pd.Index(m.codes).get_indexer(orders.asset_id)
    cap = np.minimum(m.l[days, assets], m.l[days - 1, assets])
    orders["unfilled"] = orders.request - orders.fill
    orders["reason"] = np.select(
        [
            orders.unfilled == 0,
            m.blocked[days, assets],
            np.sign(orders.request) * (m.c[days, assets] / m.c[days - 1, assets] - 1)
            >= 0.099,
            orders.fill.abs() >= np.minimum(1000000, np.floor(cap * 0.01) * 100),
        ],
        ["COMPLETE", "LOCKED", "PRICE_GUARD", "CAPACITY"],
        "CASH",
    )
    orders["residual_policy"] = "cancel_at_close"
    orders.to_csv(out / "orders.csv", index=False)
    pd.DataFrame(
        decisions,
        columns="decision_time data_available_until execution asset_id target_weight strategy_id reason_code risk_state".split(),
    ).to_csv(out / "decisions.csv", index=False)
    attr(m, tab, books, out)
    paired(tab, out)
    dsr(tab, out)
    return arms, books, summary


def scenarios(folder, out, m, arms, books):
    rows = []

    def case(tag, market=m, cap=K, cost=1.0, delay=False, **params):
        audit(
            out,
            "scenario",
            case=tag,
            capital=cap,
            cost=cost,
            delay=delay,
            params=params,
        )
        w = research(market, capital=cap, fee=cost, delay=delay, **params)[0]
        for k in ("challenge", "ewma", "Bstar"):
            p, d = market.book(w[k], capital=cap, fee=cost, delay=delay)
            rows.append(
                dict(
                    case=tag,
                    model=k,
                    **stats(market, p, cap),
                    residual=d[-1, :, 7].sum(),
                    partial=(d[:, :, 0] != d[:, :, 1]).sum(),
                )
            )
        audit(out, "scenario_complete", case=tag, results=rows[-3:])

    case("K0")
    case("3K0", cap=3 * K)
    case("10K0", cap=10 * K)
    case("cost2", cost=2)
    case("delay", delay=True)
    from transfer import build, download

    external = folder / "disjoint"
    if not external.exists():
        download(external)
    if manifest(external) != json.loads(Path("disjoint_hash.json").read_text()):
        raise ValueError("Transfer data mismatch")
    tm = build(folder, external)
    case("transfer", tm)
    transferred = research(tm)[0]
    pd.DataFrame(
        {k: returns(tm, tm.book(transferred[k])[0]) for k in transferred}
    ).to_csv(out / "disjoint_returns.csv")
    tm.picks.to_csv(out / "disjoint_picks.csv", index=False)
    for var, default in [
        ("band", 0.015),
        ("alpha", 0.06),
        ("entry", 0.8),
        ("leave", 0.55),
        ("cutback", 0.8),
        ("level", 0.75),
        ("odds", 2.0),
        ("risk", 1.0),
        ("hurdle", 1.0),
    ]:
        for sign in [0.8, 1.2]:
            case(var + str(sign), **{var: default * sign})
    for span in [59, 61]:
        case("span" + str(span), span=span)
    for anchor in [60, 120]:
        case("anchor" + str(anchor), anchor=anchor)
    pd.DataFrame(rows).to_csv(out / "stress.csv", index=False)
    rows = []
    for k in ["challenge", "ewma"]:
        p, d = books[k]
        j = d[:, :, 8].sum(0).argmax()
        w = arms[k].copy()
        w[:, j] = 0
        x = m.book(w)[0]
        rows.append(dict(model=k, drop=m.codes[j], **stats(m, x)))
        r = returns(m, p)
        for label, group in [("year", np.arange(36) // 12), ("month", np.arange(36))]:
            monthly = (1 + r).resample("ME").prod() - 1
            best = ((1 + monthly).groupby(group).prod() - 1).idxmax()
            for a, b in [(0, best), (best + 1, max(group) + 1)]:
                if a >= b:
                    continue
                ix = monthly.index[(group >= a) & (group < b)].to_period("M")
                x = r[r.index.to_period("M").isin(ix)]
                rows.append(
                    dict(
                        model=k,
                        drop=label + str(best + 1),
                        segment=str(ix[0]) + ".." + str(ix[-1]),
                        total=(1 + x).prod() - 1,
                        sharpe=x.mean() / x.std() * np.sqrt(365),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "drop.csv", index=False)


from trial_trace import audit, fingerprints, finish


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    args = argparse.ArgumentParser()
    args.add_argument("--data", type=Path, default=Path("data"))
    args.add_argument("--out", type=Path, default=Path("output"))
    opt = args.parse_args()
    folder, out = opt.data, opt.out
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("use a fresh output directory")
    audit(out, "started", **fingerprints())
    try:
        execute(folder, out)
    except BaseException as exc:
        audit(out, "failed", reason=str(exc))
        raise
    audit(out, "completed")
    finish(out)


def execute(folder, out):
    cfg = json.loads(Path("protocol.json").read_text())
    if cfg["universe"] != PRIMARY or cfg["capital"] != K or cfg["seed"] != SEED:
        raise ValueError("protocol mismatch")
    from transfer import CODES

    if cfg["transfer"] != CODES:
        raise ValueError("transfer mismatch")
    if not (folder / "510300_raw.csv").exists():
        import subprocess

        subprocess.run([sys.executable, "-B", "fetch.py", str(folder)], check=True)
    timer = time.time()
    if json.loads(Path("sources.json").read_text(encoding="utf8")) != manifest(folder):
        raise ValueError("Data hash mismatch; inspect before rerunning.")
    m = Market(folder)
    arms, books, summary = save(m, out)
    from trial_trace import trace

    trace(m, out)
    print(summary.iloc[:8, :6].round(6), flush=True)
    scenarios(folder, out, m, arms, books)
    random_control(m, summary, out)
    run_null(folder, out)
    for name in ["null", "random"]:
        f = pd.read_csv(out / (name + ".csv"))
        for k in ("challenge", "ewma"):
            x = f[k] if name == "null" else f.loc[f[k], "sharpe"]
            audit(
                out,
                name,
                model=k,
                valid=len(x),
                p=(1 + (x >= summary.loc[k, "sharpe"]).sum()) / (1 + len(x)),
            )
            print(
                name,
                k,
                len(x),
                (1 + (x >= summary.loc[k, "sharpe"]).sum()) / (1 + len(x)),
            )
    from diagnostics import analyze
    from faults import test
    from verify import verify

    analyze(m, arms, books, out)
    verify(folder, out)
    test(folder)
    print(platform.platform(), sys.version, "seconds", time.time() - timer)


if __name__ == "__main__":
    main()
