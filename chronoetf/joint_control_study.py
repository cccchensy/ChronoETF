"""Evaluate the registered 2-by-2 volatility and drawdown guard ablation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from backtest import CODES, Market, load_market
from cash_anchor_study import FEES, RISK_METRICS, equity_gold, return_statistics
from cash_sleeve import load_cash, simulate_cash
from constrained_return import cash_checks
from horizon import holm_adjust
from joint_signals import (ANCHORS, HORIZONS, NAMES, guard_limits, observations,
                           tail_predictions, variance_predictions)
from prepare_daily import PRICE_COLUMNS, load_history
from residual_policy import prepare
from risk import qlike
from strategy import bootstrap_difference, circular_blocks, performance_stats
from tmave import period_ranges
from volatility_policy import risk_multiplier


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT.parent / "report" / "evidence" / "joint_controls"
ARCHIVE = ROOT.parent / "report" / "evidence" / "cash_anchors"
MARKET_CUTOFF = pd.Timestamp("2026-10-30")
NOV_END = pd.Timestamp("2026-11-27")
LOCK = pd.Timestamp("2026-11-29")
ARMS = ("base", "vol", "drawdown", "combined")
MIN_SESSIONS = 126
MIN_WEEKS = 25


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def as_date(value):
    return None if pd.isna(value) else str(value.date())


def lock_fingerprint(market_hashes):
    files = ("joint_control_study.py", "joint_signals.py", "cash_sleeve.py", "cash_anchor_study.py",
             "residual_policy.py", "risk.py", "volatility_policy.py", "backtest.py", "tmave.py",
             "sleeves.py", "strategy.py", "horizon.py", "constrained_return.py", "prepare_daily.py")
    return {"protocol_sha256": hash_file(EVIDENCE / "PROTOCOL.md"),
            "engine_sha256": {name: hash_file(ROOT / name) for name in files},
            "archive_risk_thresholds_sha256": hash_file(ARCHIVE / "risk_calibration.csv"),
            "archive_cash_sha256": hash_file(ROOT / "cash_data" / "511880_201231-261030_raw.csv"),
            "archive_market": market_hashes}


def download_snapshot(folder, cutoff):
    folder.mkdir(parents=True, exist_ok=True)
    tickers = dict(zip((*CODES, "511880"), ("sh510300", "sh510500", "sz159915", "sh518880", "sh511010", "sh511880")))
    with ThreadPoolExecutor(max_workers=len(tickers)) as pool:
        jobs = {code: pool.submit(load_history, ticker, date(2026, 10, 1), cutoff.date(),
                                  "" if code == "511880" else "hfq")
                for code, ticker in tickers.items() if not (folder / f"{code}.csv").exists()}
        for code, job in jobs.items():
            bars = job.result()
            if not bars:
                raise ValueError(f"No source rows for {code}")
            frame = pd.DataFrame.from_dict(bars, orient="index", columns=(*PRICE_COLUMNS, "volume_lots"))
            frame.sort_index().rename_axis("date").to_csv(folder / f"{code}.csv")


def update_market(market, args):
    as_of = pd.Timestamp(args.as_of)
    if as_of == MARKET_CUTOFF:
        return market, {}, None
    if as_of < MARKET_CUTOFF:
        raise ValueError("The observation endpoint cannot predate the historical archive")
    if as_of <= NOV_END:
        expected = pd.bdate_range(MARKET_CUTOFF + pd.Timedelta(days=1), as_of)
    else:
        if not args.sessions or not args.market_dir:
            raise ValueError("Pass the verified exchange dates and six updated market snapshots after November")
        expected = pd.DatetimeIndex(pd.read_csv(args.sessions, parse_dates=["date"]).date)
        if not expected.is_unique or not expected.is_monotonic_increasing:
            raise ValueError("Updated sessions must be unique and ordered")
        expected = expected[(expected > MARKET_CUTOFF) & (expected <= as_of)]
    if len(expected) == 0 or expected[-1] != as_of:
        raise ValueError("The requested cutoff must be a verified common trading session")
    folder = args.market_dir or ROOT / "results" / "forward-qlike-20261127"
    checks, frames = {}, {}
    for code in CODES:
        path = folder / f"{code}.csv"
        current = pd.read_csv(path, parse_dates=["date"]).set_index("date").loc[:as_of]
        archive = pd.read_csv(ROOT / "data" / f"{code}_150105-261030.csv", parse_dates=["date"]).set_index("date")
        overlap = archive.index.intersection(current.index)
        fields = ["open", "high", "low", "close"]
        if len(overlap) < 10:
            raise ValueError(f"Insufficient price overlap for {code}")
        ratios = (archive.loc[overlap, fields] / current.loc[overlap, fields]).to_numpy()
        multiplier = 1. if np.max(np.abs(ratios - 1.)) <= 1e-4 else float(np.median(ratios))
        error = float(np.max(np.abs(ratios / multiplier - 1.)))
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError(f"Unverified prefactor for {code}")
        new = current.loc[current.index > MARKET_CUTOFF].copy()
        check_quotes(new, expected, code)
        new[fields] *= multiplier
        frames[code] = new
        checks[code] = {"price_sha256": hash_file(path), "overlap_days": len(overlap),
                        "multiplier": multiplier, "max_price_error": error}
    values = [pd.DataFrame({code: frames[code][field] for code in CODES})
              for field in ("open", "close", "volume_lots")]
    updated = Market(*(pd.concat((old, new)) for old, new in zip((market.opening, market.close, market.volume), values)))
    cash_file = args.market_dir / "511880.csv" if args.market_dir else None
    return updated, checks, cash_file


def check_quotes(quotes, expected, symbol):
    prices = quotes[["open", "high", "low", "close"]]
    valid = (quotes.index.equals(expected) and np.isfinite(prices).all().all()
             and prices.gt(0).all().all() and np.isfinite(quotes.volume_lots).all()
             and quotes.volume_lots.ge(0).all()
             and (prices.low <= prices[["open", "close"]].min(axis=1)).all()
             and (prices.high >= prices[["open", "close"]].max(axis=1)).all())
    if not valid:
        raise ValueError(f"Missing dates or invalid quote data for {symbol}")


def cash_data(dates, supplement, announcements):
    old, prior = load_cash(dates[dates <= MARKET_CUTOFF])
    if supplement is None:
        use, metadata = load_cash(dates)
        pd.testing.assert_frame_equal(use.loc[prior["first"]:MARKET_CUTOFF], old.loc[prior["first"]:MARKET_CUTOFF],
                                      check_freq=False)
        return use, metadata
    additional = pd.read_csv(supplement, parse_dates=["date"]).set_index("date").loc[:dates[-1]]
    expected = dates[dates > MARKET_CUTOFF]
    overlap = old.loc[prior["first"]:MARKET_CUTOFF].index.intersection(additional.index)
    fields = ["open", "high", "low", "close"]
    if len(overlap) < 10:
        raise ValueError("511880 needs at least 10 original trading dates to verify its price basis")
    np.testing.assert_allclose(additional.loc[overlap, fields], old.loc[overlap, fields], rtol=0, atol=1e-8)
    additional = additional.loc[additional.index > MARKET_CUTOFF]
    check_quotes(additional, expected, "511880")
    quotes = pd.concat([old, additional])
    events = list(prior["announcements"])
    if dates[-1].year > MARKET_CUTOFF.year or dates[-1].month == 12:
        if not announcements:
            raise ValueError("Provide a reviewed 511880 announcement receipt for future cash data")
        receipt = json.loads(announcements.read_text(encoding="utf-8"))
        if pd.Timestamp(receipt["verified_through"]) < dates[-1]:
            raise ValueError("511880 corporate action receipt ends before the study cutoff")
        for row in receipt["events"]:
            announced, record, ex, paid = (pd.Timestamp(row[key]) for key in ("announced", "record", "ex", "paid"))
            if record <= MARKET_CUTOFF or record > dates[-1]:
                continue
            if not (announced <= record < ex < paid and record in quotes.index and row["per_share"] > 0
                    and str(row["source"]).startswith("https://")):
                raise ValueError(f"Invalid 511880 distribution: {row}")
            if ex <= dates[-1]:
                gap = quotes.loc[ex, "open"] - quotes.loc[record, "close"]
                if abs(gap + row["per_share"]) >= .5:
                    raise ValueError(f"Cash distribution and unadjusted quote mismatch on {ex.date()}")
                events.append(row)
        known_ex = [pd.Timestamp(row["ex"]) for row in events]
        gap = quotes.open.sub(quotes.close.shift()).loc[expected]
        if (gap[~gap.index.isin(known_ex)] < -.5).any():
            raise ValueError("Unexplained 511880 price reset, verify exchange announcements")
    return quotes, {**prior, "supplement_sha256": hash_file(supplement), "announcements": events,
                    "announcement_receipt_sha256": hash_file(announcements) if announcements else None,
                    "last": as_date(dates[-1])}


def windows(dates, schedule):
    boundaries = {"history": ("2024-01-02", MARKET_CUTOFF),
                  "stress": (pd.Timestamp("2026-08-24") + pd.Timedelta(days=1), MARKET_CUTOFF),
                  "november": ("2026-11-02", NOV_END)}
    sections = {}
    for key, (start, stop) in boundaries.items():
        begin, end = dates.searchsorted(pd.Timestamp(start)), dates.searchsorted(pd.Timestamp(stop), side="right")
        if end > begin:
            sections[key] = dates[begin:end]
    forward = schedule.execution_date[schedule.signal_date.gt(LOCK)]
    if len(forward):
        sections["forward"] = dates[dates >= forward.iloc[0]]
    return sections


def targets(base, ids, amp, cap):
    target = base.copy()
    scales = np.minimum(np.broadcast_to(np.asarray(amp).reshape(-1, 1), cap.shape), cap)
    target[ids, :3] *= scales[:, 0, None]
    target[ids, 3] *= scales[:, 1]
    assert np.isfinite(target).all() and (target >= 0).all() and (target.sum(axis=1) <= 1 + 1e-10).all()
    np.testing.assert_array_equal(target[:, 4], base[:, 4])
    return target


def study(market, schedule, periods, base, predictions, caps, quotes, events):
    dates = market.close.index
    sections = windows(dates, schedule)
    ids = schedule.signal_row.to_numpy()
    no_cap = np.ones((len(schedule), 2))
    future = schedule.signal_date.gt(LOCK)
    mature = future & schedule.label_row.lt(len(dates))
    primary = len(sections.get("forward", [])) >= MIN_SESSIONS and int(mature.sum()) >= MIN_WEEKS
    reference = pd.read_csv(ARCHIVE / "risk_calibration.csv").query("lane == 'dev_vol'")
    goals = [reference.loc[reference.anchor.eq(a) & reference.arm.eq(arm), "goal_daily_sd"].iat[0]
             for a, arm in (("ewma", "base"), ("garch", "full"))]
    dev_dates = dates[slice(*periods["development"])]
    replay = (periods["replay"][0], len(dates))
    return_paths, records, calibration = {}, [], []
    index_close = market.close.loc[:, "510300"]
    rally = index_close.pct_change()
    rebound = index_close.pct_change(5).shift().lt(-.03) & rally.gt(0)

    def store(path, index, key, rate):
        chosen = path.loc[index]
        values = performance_stats(chosen)
        dates_in_rally = index[rebound.reindex(index, fill_value=False)]
        participation = (chosen.net_return.loc[dates_in_rally].sum() / rally.loc[dates_in_rally].sum()
                         if len(dates_in_rally) else np.nan)
        record = {"phase": key[0], "lane": key[1], "anchor": key[2], "candidate": key[3], "arm": key[4],
                  "basket_bps": rate[0], "cash_bps": rate[1], **values,
                  "average_equity_gold": equity_gold(chosen), "average_511880": chosen.cash_etf_weight.mean(),
                  "rebound_days": len(dates_in_rally), "rebound_participation": participation}
        records.append(record)
        if rate == FEES[0]:
            return_paths[key] = chosen.net_return.copy()

    for anchor, goal in zip(ANCHORS, goals):
        variance = predictions[anchor]
        active = schedule.phase.ne("formation")
        # Formation signals never trade in the account, so their missing early forecasts have neutral scaling.
        v = np.where(active, variance, 1.)

        def amplitude(arm, scalar):
            dynamic = arm in ("vol", "combined")
            return (risk_multiplier(goal * scalar, v) if dynamic
                    else np.full(len(v), np.clip(.75 * scalar, .35, 1.)))

        def book(arm, protect, scalar):
            return targets(base, ids, amplitude(arm, scalar), protect if arm in ("drawdown", "combined") else no_cap)

        @lru_cache(maxsize=128)
        def simple_account(arm, scalar, interval, rate):
            return simulate_cash(market, book(arm, no_cap, scalar), interval, rate[0], quotes, events, rate[1])

        def account(arm, protect, scalar, interval, rate=FEES[0]):
            if arm in ("base", "vol"):
                return simple_account(arm, scalar, interval, rate)
            return simulate_cash(market, book(arm, protect, scalar), interval, rate[0], quotes, events, rate[1])

        source_dev = equity_gold(account("vol", no_cap, 1., periods["development"]))
        reference_replay = account("vol", no_cap, 1., replay)
        references = {name: equity_gold(reference_replay.loc[index]) for name, index in sections.items()}
        for candidate in NAMES:
            protect = caps[(anchor, candidate)]
            for arm in ARMS:
                def fit(evaluate, target):
                    def gap(scalar):
                        return equity_gold(evaluate(scalar)) - target

                    if arm == "vol":
                        return 1., gap(1.)
                    low, high = .01, 8.
                    endpoint = [gap(low), gap(high)]
                    if endpoint[0] * endpoint[1] > 0:
                        idx = int(np.argmin(np.abs(endpoint)))
                        return (low, high)[idx], endpoint[idx]
                    scalar = brentq(gap, low, high, xtol=1e-9)
                    return scalar, gap(scalar)

                scalar, gap = fit(lambda s: account(arm, protect, s, periods["development"]), source_dev)
                calibration.append({"phase": "development", "lane": "locked", "anchor": anchor, "candidate": candidate,
                                    "arm": arm, "scalar": scalar, "exposure_reference": source_dev, "exposure_gap": gap})
                for rate in FEES:
                    dev_path = account(arm, protect, scalar, periods["development"], rate)
                    store(dev_path, dev_dates, ("development", "locked", anchor, candidate, arm), rate)
                    run = account(arm, protect, scalar, replay, rate)
                    cash_checks(run, quotes, events, rate[1])
                    for phase, index in sections.items():
                        store(run, index, (phase, "locked", anchor, candidate, arm), rate)
                for phase, index in sections.items():
                    interval = (replay[0], dates.get_loc(index[-1]) + 1)
                    scalar, gap = fit(lambda s: account(arm, protect, s, interval).loc[index], references[phase])
                    watch = schedule.execution_date.isin(index)
                    binding = (protect < amplitude(arm, scalar)[:, None] - 1e-10).any(axis=1) & watch
                    calibration.append({"phase": phase, "lane": "matched", "anchor": anchor, "candidate": candidate,
                                        "arm": arm, "scalar": scalar, "exposure_reference": references[phase], "exposure_gap": gap,
                                        "signal_weeks": int(watch.sum()),
                                        "binding_weeks": int(binding.sum()) if arm in ("drawdown", "combined") else 0})
                    for rate in FEES:
                        run = account(arm, protect, scalar, interval, rate)
                        cash_checks(run, quotes, events, rate[1])
                        store(run, index, (phase, "matched", anchor, candidate, arm), rate)
    frame = pd.DataFrame(records)
    return frame, return_paths, pd.DataFrame(calibration), sections, int(mature.sum()), primary


def intervals(paths, calibration, sections, primary):
    rows = []
    gaps = calibration.set_index(["phase", "lane", "anchor", "candidate", "arm"]).exposure_gap
    for phase in ("history", "forward"):
        if phase not in sections or phase == "forward" and not primary:
            continue
        for block in (20, 10, 40):
            draws = circular_blocks(np.random.default_rng(42), len(sections[phase]), block)
            for anchor in ANCHORS:
                for candidate in NAMES:
                    key = (phase, "matched", anchor, candidate)
                    branch = {arm: paths[(*key, arm)].to_numpy() for arm in ARMS}
                    direct = {arm: return_statistics(values) for arm, values in branch.items()}
                    simulated = {arm: return_statistics(values[draws]) for arm, values in branch.items()}
                    for arm, against in (("combined", "vol"), ("drawdown", "base"), ("vol", "base"),
                                         ("combined", "drawdown")):
                        if max(abs(gaps[(*key, arm)]), abs(gaps[(*key, against)])) >= 2e-6:
                            continue
                        difference = direct[arm] - direct[against]
                        distribution = simulated[arm] - simulated[against]
                        for i, metric in enumerate(RISK_METRICS):
                            main = candidate == "trend" and arm == "combined" and against == "vol" and i in (1, 2, 4)
                            rows.append({"phase": phase, "lane": "matched", "anchor": anchor, "candidate": candidate,
                                         "arm": arm, "comparator": against, "block_days": block, "metric": metric,
                                         "primary": main, **bootstrap_difference(float(difference[i]), distribution[:, i], True)})
    result = pd.DataFrame(rows)
    for _, group in result.loc[result.primary].groupby(["phase", "block_days"]):
        result.loc[group.index, "p_holm"] = holm_adjust(group.p_raw)
    return result


def score_monitoring(monitor, labels, downside, schedule, dates, sections):
    phases = pd.DatetimeIndex(schedule.execution_date)
    t = schedule.signal_row.to_numpy()
    rows = []
    for phase, section in sections.items():
        end = dates.get_loc(section[-1])
        select = phases.isin(section)
        for g, group in enumerate(("equity", "gold")):
            for anchor, (raw, calibrated) in monitor.items():
                for h, horizon in enumerate(HORIZONS):
                    valid = select & (t + horizon + 1 <= end) & np.isfinite(labels[:, g, h])
                    if not valid.any():
                        continue
                    observed = labels[valid, g, h]
                    for name, estimates in (("quantile", raw), ("adaptive", calibrated)):
                        guess = estimates[valid, g, h]
                        error = observed - guess
                        rows.append({"phase": phase, "target": "drawdown", "anchor": anchor, "variant": name,
                                     "group": group, "horizon": horizon, "n": int(valid.sum()),
                                     "coverage": (error <= 0).mean(), "average_forecast": guess.mean(),
                                     "mean_loss": np.maximum(.9 * error, -.1 * error).mean()})
            valid = select & (t + 6 <= end) & np.isfinite(labels[:, g, 2])
            if valid.any():
                for gtype, name in enumerate(("symmetric_har", "asymmetric_har")):
                    guess = downside[valid, gtype, g]
                    rows.append({"phase": phase, "target": "downside_variance", "variant": name,
                                 "group": group, "horizon": 5, "n": int(valid.sum()), "average_forecast": guess.mean(),
                                 "mean_loss": qlike(labels[valid, g, 2], guess).mean()})
    return pd.DataFrame(rows)


def run(args):
    archived, _, original_hashes = load_market()
    lock_file = EVIDENCE / "forward_lock.json"
    fingerprint = lock_fingerprint(original_hashes)
    registered = lock_file.exists()
    if registered:
        locked = json.loads(lock_file.read_text(encoding="utf-8"))
        if locked["fingerprints"] != fingerprint:
            raise ValueError("Engine or data no longer matches the registered forward protocol")
    elif pd.Timestamp(args.as_of) > NOV_END:
        raise ValueError("Register a lock using the pre-forward data first")
    if args.download:
        if not args.market_dir:
            raise ValueError("Pass a dated --market-dir for the downloaded snapshot")
        download_snapshot(args.market_dir, pd.Timestamp(args.as_of))
    market, added, supplemental = update_market(archived, args)
    dates = market.close.index
    quotes, cash = cash_data(dates, supplemental, args.announcements)
    periods, _ = period_ranges(dates, str(LOCK.date()))
    periods.pop("independent", None)
    if dates[-1] > MARKET_CUTOFF:
        periods["extension"] = (dates.searchsorted(MARKET_CUTOFF, side="right"), len(dates))
    schedule, risk, features, _, base, _, _ = prepare(market, str(LOCK.date()), evaluation_periods=periods)
    forecasts = variance_predictions(market, schedule, risk, base, features)
    daily, labels, scenarios = observations(market, schedule, base)
    quantile, downside = tail_predictions(schedule, features, daily, labels)
    caps, monitoring = guard_limits(schedule, daily, labels, scenarios, quantile, downside)
    metrics, paths, calibration, sections, weeks, primary = study(
        market, schedule, periods, base, forecasts, caps, quotes, cash["announcements"])
    scores = score_monitoring(monitoring, labels, downside, schedule, dates, sections)
    confidence = intervals(paths, calibration, sections, primary)
    dev = calibration.loc[calibration.lane.eq("locked"), ["anchor", "candidate", "arm", "scalar"]]
    scalars = {f"{row.anchor}/{row.candidate}/{row.arm}": row.scalar for row in dev.itertuples()}
    if registered:
        assert scalars.keys() == locked["development_scalars"].keys()
        for key, value in scalars.items():
            np.testing.assert_allclose(value, locked["development_scalars"][key], atol=1e-8, rtol=0)
    else:
        lock_file.write_text(json.dumps({"registered": as_date(LOCK), "fingerprints": fingerprint,
                                         "development_scalars": scalars}, indent=2) + "\n", encoding="utf-8")
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in (("portfolio", metrics), ("calibration", calibration), ("intervals", confidence),
                        ("tail_scores", scores)):
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.12g")
    daily_returns = {"/".join(key): value for key, value in paths.items() if key[1] == "matched"}
    pd.DataFrame(daily_returns).to_csv(folder / "matched_daily_returns.csv", float_format="%.12g")
    phase_data = {key: {"sessions": len(val), "start": as_date(val[0]), "end": as_date(val[-1])}
                  for key, val in sections.items()}
    result = {"lock_date": as_date(LOCK), "as_of": as_date(dates[-1]), "market_archive": original_hashes,
              "market_extension": added, "cash": cash, "phases": phase_data, "forward_sessions": len(sections.get("forward", [])),
              "forward_mature_weeks": weeks, "forward_interval_ready": primary,
              "forward_lock_sha256": hash_file(lock_file),
              "protocol_sha256": hash_file(EVIDENCE / "PROTOCOL.md"),
              "code_sha256": {p.name: hash_file(p) for p in (Path(__file__), ROOT / "joint_signals.py")}}
    (folder / "verification.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(phase_data, indent=2))
    selected = metrics.query("lane == 'matched' and candidate == 'trend' and basket_bps == 5")
    print(selected[["phase", "anchor", "arm", "annual_vol", "max_drawdown", "sharpe", "average_equity_gold"]]
          .to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=str(NOV_END.date()))
    parser.add_argument("--market-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--announcements", type=Path)
    parser.add_argument("--output", type=Path, default=EVIDENCE)
    run(parser.parse_args())
