"""Test whether a proportional reduction makes the registered drawdown signal binding."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from backtest import load_market
from cash_anchor_study import FEES, RISK_METRICS, equity_gold, return_statistics
from cash_sleeve import simulate_cash
from constrained_return import cash_checks
from horizon import holm_adjust
from joint_control_study import (ARCHIVE, EVIDENCE, LOCK, MARKET_CUTOFF, NOV_END, cash_data, hash_file,
                                 lock_fingerprint, targets, update_market, windows)
from joint_signals import ANCHORS, guard_limits, observations, tail_predictions, variance_predictions
from residual_policy import prepare
from strategy import bootstrap_difference, circular_blocks, performance_stats
from tmave import period_ranges
from volatility_policy import risk_multiplier


ARMS = ("vol", "absolute", "relative")
HAIRCUT = .80
OUTPUT = EVIDENCE / "relative_cap"


def compare_predictions(args):
    original, _, hashes = load_market()
    lock_path = EVIDENCE / "forward_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["fingerprints"] != lock_fingerprint(hashes):
        raise ValueError("The registered experiment and input archive must match")
    market, _, supplemental = update_market(original, args)
    dates = market.close.index
    quotes, cash = cash_data(dates, supplemental, args.announcements)
    periods, _ = period_ranges(dates, str(LOCK.date()))
    periods.pop("independent", None)
    periods["extension"] = (dates.searchsorted(MARKET_CUTOFF, side="right"), len(dates))
    schedule, risk, features, _, base, _, _ = prepare(market, str(LOCK.date()), evaluation_periods=periods)
    variance = variance_predictions(market, schedule, risk, base, features)
    daily, labels, scenarios = observations(market, schedule, base)
    quantile, downside = tail_predictions(schedule, features, daily, labels)
    caps, _ = guard_limits(schedule, daily, labels, scenarios, quantile, downside)
    return market, quotes, cash, periods, schedule, base, variance, caps


def summarize(path):
    m = performance_stats(path)
    return {"sessions": m["trading_days"], "return": m["total_return"], "vol": m["annual_vol"],
            "drawdown_depth": -m["max_drawdown"], "cdar95": m["cdar95"], "sharpe": m["sharpe"],
            "cagr": m["cagr"], "average_equity_gold": equity_gold(path)}


def ablation(args):
    market, quotes, cash, periods, schedule, base, variance, caps = compare_predictions(args)
    dates = market.close.index
    sections = windows(dates, schedule)
    sections["development"] = dates[slice(*periods["development"])]
    goals = pd.read_csv(ARCHIVE / "risk_calibration.csv").query("lane == 'dev_vol'")
    reference = pd.read_csv(args.archive / "calibration.csv").query("candidate == 'trend'")
    reference_metrics = pd.read_csv(args.archive / "portfolio.csv").query("candidate == 'trend'")
    ids = schedule.signal_row.to_numpy()
    events = cash["announcements"]
    score_rows, activation_rows, paths = [], [], {}
    for anchor, source, version in zip(ANCHORS, ("ewma", "garch"), ("base", "full")):
        goal = goals.loc[goals.anchor.eq(source) & goals.arm.eq(version), "goal_daily_sd"].iat[0]
        cap = caps[(anchor, "trend")]
        flags = cap < 1.
        v = np.where(schedule.phase.ne("formation"), variance[anchor], 1.)

        def orders(arm, scalar):
            amp = risk_multiplier(goal * scalar, v)
            cap_values = np.ones_like(cap)
            if arm == "absolute":
                cap_values = cap
            elif arm == "relative":
                cap_values = amp[:, None] * np.where(flags, HAIRCUT, 1.)
            return targets(base, ids, amp, cap_values), amp, cap_values

        def replay(arm, scalar, section, rate):
            begin = periods["development"][0] if section == "development" else periods["replay"][0]
            end = dates.get_loc(sections[section][-1]) + 1
            target, _, _ = orders(arm, scalar)
            return simulate_cash(market, target, (begin, end), rate[0], quotes, events, rate[1])

        def match_relative(phase, exposure):
            def gap(scalar):
                path = replay("relative", scalar, phase, FEES[0]).loc[sections[phase]]
                return equity_gold(path) - exposure

            scalar = brentq(gap, .01, 8., xtol=1e-9)
            if abs(gap(scalar)) > 2e-6:
                raise ValueError(f"Exposure could not be matched for {anchor}, {phase}")
            return scalar

        dev = reference.query("anchor == @anchor and phase == 'development' and lane == 'locked' and arm == 'combined'")
        relative_dev = match_relative("development", dev.exposure_reference.iat[0])
        for phase, index in sections.items():
            lanes = ("locked",) if phase == "development" else ("locked", "matched")
            for lane in lanes:
                fit_phase = "development" if lane == "locked" else phase
                row = reference.query("anchor == @anchor and phase == @fit_phase and lane == @lane and arm == 'combined'")
                scalars = {"vol": 1., "absolute": row.scalar.iat[0], "relative": relative_dev if lane == "locked"
                           else match_relative(phase, row.exposure_reference.iat[0])}
                for arm, scalar in scalars.items():
                    for fee in FEES:
                        path = replay(arm, scalar, phase, fee)
                        cash_checks(path, quotes, events, fee[1])
                        metrics = summarize(path.loc[index])
                        score_rows.append({"phase": phase, "lane": lane, "anchor": anchor, "arm": arm,
                                           "basket_bps": fee[0], "cash_bps": fee[1], "scalar": scalar, **metrics})
                        if arm != "relative":
                            peer_arm = "combined" if arm == "absolute" else "vol"
                            basket_fee = fee[0]
                            old = reference_metrics.query("anchor == @anchor and phase == @phase and lane == @lane "
                                                          "and arm == @peer_arm and basket_bps == @basket_fee").iloc[0]
                            np.testing.assert_allclose([metrics["vol"], metrics["drawdown_depth"], metrics["sharpe"]],
                                                       [old.annual_vol, -old.max_drawdown, old.sharpe], atol=1e-8)
                        if fee == FEES[0] and lane == "matched":
                            paths[phase, anchor, arm] = path.loc[index, "net_return"]
                    if lane == "matched":
                        _, amp, cap_values = orders(arm, scalar)
                        select = schedule.execution_date.isin(index)
                        for t in np.flatnonzero(select):
                            scale = np.minimum(amp[t], cap_values[t])
                            activation_rows.append({
                                "phase": phase, "anchor": anchor, "arm": arm,
                                "signal_date": schedule.signal_date.iat[t],
                                "execution_date": schedule.execution_date.iat[t],
                                "equity_flag": flags[t, 0], "gold_flag": flags[t, 1], "variance_multiplier": amp[t],
                                "equity_multiplier": scale[0], "gold_multiplier": scale[1],
                                "effective": bool((scale < amp[t] - 1e-10).any()),
                            })
    return pd.DataFrame(score_rows), pd.DataFrame(activation_rows), paths


def paired_intervals(paths, phase):
    n = len(paths[phase, ANCHORS[0], "vol"])
    draws = circular_blocks(np.random.default_rng(42), n, 20)
    rows = []
    for anchor in ANCHORS:
        observations = {arm: paths[phase, anchor, arm].to_numpy() for arm in ARMS}
        points = {arm: return_statistics(array) for arm, array in observations.items()}
        samples = {arm: return_statistics(array[draws]) for arm, array in observations.items()}
        for comparator in ("vol", "absolute"):
            differences = points["relative"] - points[comparator]
            simulated = samples["relative"] - samples[comparator]
            for i, metric in enumerate(RISK_METRICS):
                rows.append({"phase": phase, "anchor": anchor, "arm": "relative", "comparator": comparator, "metric": metric,
                             **bootstrap_difference(float(differences[i]), simulated[:, i], True)})
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_adjust(result.p_raw)
    return result


def run(args):
    protocol = EVIDENCE / "RELATIVE_CAP_DIAGNOSTIC.md"
    verification_path = args.archive / "verification.json"
    primary = json.loads(verification_path.read_text(encoding="utf-8"))
    if primary["as_of"] != args.as_of or primary["forward_lock_sha256"] != hash_file(EVIDENCE / "forward_lock.json"):
        raise ValueError("Primary archive must match the requested endpoint and registered lock")
    receipt = OUTPUT / "forward_lock.json"
    fingerprint = {"protocol_sha256": hash_file(protocol), "engine_sha256": hash_file(Path(__file__)),
                   "registered_forward_sha256": primary["forward_lock_sha256"], "factor": HAIRCUT}
    registered = receipt.exists()
    if registered:
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved["fingerprints"] != fingerprint:
            raise ValueError("Relative-cap diagnostic differs from its prospective lock")
    elif pd.Timestamp(args.as_of) > NOV_END:
        raise ValueError("Register relative cap on the pre-forward archive before extending")
    metrics, activation, paths = ablation(args)
    stages = ["history", "forward"] if primary["forward_interval_ready"] else ["history"]
    confidence = pd.concat([paired_intervals(paths, stage) for stage in stages], ignore_index=True)
    fixed = metrics.query("phase == 'development' and basket_bps == 5 and arm == 'relative'")
    scalars = fixed.set_index("anchor").scalar.to_dict()
    OUTPUT.mkdir(exist_ok=True)
    if registered:
        np.testing.assert_allclose([scalars[k] for k in ANCHORS],
                                   [saved["development_scalars"][k] for k in ANCHORS], rtol=0, atol=1e-8)
    else:
        receipt.write_text(json.dumps({"date": str(LOCK.date()), "fingerprints": fingerprint,
                                       "development_scalars": scalars}, indent=2) + "\n", encoding="utf-8")
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, frame in (("portfolio", metrics), ("signals", activation), ("intervals", confidence)):
        frame.to_csv(args.output / f"{filename}.csv", index=False, float_format="%.12g")
    pd.DataFrame({"/".join(key): value for key, value in paths.items()}).to_csv(
        args.output / "daily_returns.csv", float_format="%.12g")
    meta = {"as_of": args.as_of, **fingerprint, "primary_archive_sha256": hash_file(verification_path),
            "relative_lock_sha256": hash_file(receipt), "forward_sessions": primary["forward_sessions"],
            "forward_mature_weeks": primary["forward_mature_weeks"], "forward_interval_ready": primary["forward_interval_ready"]}
    (args.output / "verification.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    show = metrics.query("lane == 'matched' and basket_bps == 5")
    print(show[["phase", "anchor", "arm", "vol", "drawdown_depth", "sharpe"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=str(NOV_END.date()))
    parser.add_argument("--market-dir", type=Path)
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--announcements", type=Path)
    parser.add_argument("--archive", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args())
