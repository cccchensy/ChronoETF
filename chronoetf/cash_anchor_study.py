"""Compare the same T-MAVE states on three variance anchors in a 511880 ledger."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.signal import lfilter

from backtest import CODES, PER_YEAR, load_market
from cash_sleeve import load_cash, simulate_cash
from constrained_return import cash_checks
from drawdown_research import SLOW, risk_stats
from horizon import holm_adjust
from residual_policy import fit_model, forecast, prepare
from risk import HORIZON, VAR_FLOOR, qlike
from sleeves import build_factors
from strategy import bootstrap_difference, circular_blocks, performance_stats
from volatility_policy import calibrate_goal, fit_sleeve_forecasts, risk_multiplier


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT.parent / "report" / "evidence" / "cash_anchors"
ANCHORS = ("ewma", "garch", "har")
READOUTS = ("joint_static", "short", "joint_full")
ARMS = {"base": "calibrated", "static": "joint_static_paired",
        "short": "short_paired", "full": "joint_full_paired"}
FEES = ((5, 2), (10, 5))
RISK_METRICS = ("cagr", "annual_vol", "max_drawdown_depth", "cdar95", "sharpe")
STUDY_CUTOFF = pd.Timestamp("2026-10-30")


def garch_forecast(squared):
    """Gaussian QMLE on a fixed-weight return history, with zero conditional mean."""
    scale = max(squared.mean(), VAR_FLOOR)
    shocks = squared / scale

    def variance_path(params):
        level, persistence, share = params
        alpha, beta = persistence * share, persistence * (1 - share)
        omega = level * (1 - persistence)
        path, end = lfilter([1], [1, -beta], omega + alpha * shocks[:-1], zi=[beta])
        return np.r_[1., path], omega + alpha * shocks[-1] + end[0]

    def objective(params):
        level, persistence, share = params
        var, _ = variance_path(params)
        beta = persistence * (1 - share)
        source = np.column_stack((np.full(len(var) - 1, 1 - persistence),
                                  -level + share * shocks[:-1] + (1 - share) * var[:-1],
                                  persistence * (shocks[:-1] - var[:-1])))
        gradient = lfilter([1], [1, -beta], source, axis=0)
        ratio = shocks / var
        return (np.mean(np.log(var) + ratio),
                gradient.T @ ((1 - ratio[1:]) / var[1:]) / len(var))

    fitted = minimize(objective, (1., .92, .08), jac=True, method="L-BFGS-B",
                      bounds=((.05, 20.), (.01, .999), (0., .95)),
                      options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 400})
    if not fitted.success:
        raise RuntimeError(f"GARCH QMLE failed: {fitted.message}")
    level, persistence, share = fitted.x
    _, first = variance_path(fitted.x)
    prediction = scale * np.mean(level + (first - level) * persistence ** np.arange(HORIZON))
    return prediction, scale * level * (1 - persistence), persistence * share, persistence * (1 - share)


def har_forecast(squared):
    """Log-linked HAR with daily squared returns as the volatility proxy."""
    series = pd.Series(squared)
    features = np.log(np.maximum(np.column_stack([series.rolling(n).mean() for n in (1, 5, 22)]),
                                 VAR_FLOOR))
    matured = series.rolling(HORIZON).mean().shift(-HORIZON).to_numpy()
    rows = np.arange(len(series))
    scale = max(squared.mean(), VAR_FLOOR)
    log_var, beta, _, _, _ = fit_model(features, np.full(len(series), scale), matured,
                                     rows < len(rows) - HORIZON, rows == rows[-1])
    return scale * np.exp(log_var[0]), *beta


def input_variances(market, schedule, risk, reference):
    changes = np.log(market.close.iloc[:, :4]).diff().to_numpy()
    alternatives = []
    for stamp, t in zip(schedule.signal_date, schedule.signal_row):
        weights = reference[t, :4]
        mask = weights > 0
        if not mask.any():
            raise ValueError(f"Missing stock/gold reference at {stamp}")
        weights = weights[mask] / weights.sum()
        moves = changes[max(1, t - 503):t + 1, mask] @ weights
        moves = moves[np.isfinite(moves)]
        if len(moves) < 120:
            raise ValueError(f"Invalid anchor estimation window at {stamp}")
        squares = moves ** 2
        garch, omega, alpha, beta = garch_forecast(squares)
        har, intercept, day, week, month = har_forecast(squares)
        alternatives.append({"signal_date": stamp, "garch": garch, "har": har, "garch_omega": omega,
                             "garch_alpha": alpha, "garch_beta": beta, "window_days": len(moves),
                             "har_intercept": intercept, "har_day": day, "har_week": week, "har_month": month})
    parameters = pd.DataFrame(alternatives)
    return parameters.assign(ewma=risk.ewma), parameters


def readouts(schedule, risk, features, anchors):
    short = features["joint_full"].copy()
    short[:, SLOW] = 0
    features = {**features, "short": short}
    estimates, receipt = {}, []
    for name in ANCHORS:
        f, folds, _, shrinkage = forecast(schedule, risk.assign(ewma=anchors[name]), features, READOUTS)
        assert (folds.last_train_label < folds.first_signal_row).all()
        first = folds.drop_duplicates("year").set_index("year").first_signal_row
        assert (shrinkage.last_validation_label < shrinkage.year.map(first)).all()
        receipt.append(folds.assign(anchor=name))
        for arm, column in ARMS.items():
            estimates[(name, arm)] = f[column]
    return pd.DataFrame(estimates), pd.concat(receipt, ignore_index=True)


def holdings(schedule, base, predictions, replay):
    use = schedule.phase.isin(("development", "replay"))
    ids = schedule.signal_row[use].to_numpy()
    pad = base[ids, :4].sum(axis=1) * schedule.days_held[use].to_numpy()
    dev = schedule.phase[use].eq("development").to_numpy()

    def book(variance, goal):
        target = base.copy()
        target[ids, :4] *= risk_multiplier(goal, variance)[:, None]
        assert np.isfinite(target).all() and (target >= 0).all()
        assert (target.sum(axis=1) <= 1 + 1e-10).all()
        return target

    raw = predictions["ewma", "raw"][use].to_numpy()
    raw_goal = calibrate_goal(raw[dev], pad[dev], .75)
    anchor_book = book(raw, raw_goal)
    reference = {"dev_vol": replay(anchor_book, "development").net_return.std(ddof=1) * np.sqrt(PER_YEAR),
                 "replay_exposure": equity_gold(replay(anchor_book, "replay"))}
    targets = {("reference", "fixed60", "base"): base,
               ("reference", "ewma", "raw"): anchor_book}
    calibration = []
    for key in [(a, arm) for a in ANCHORS for arm in ARMS]:
        v = predictions[key][use].to_numpy()
        for lane, observed, phase in (("dev_vol", reference["dev_vol"], "development"),
                                       ("replay_exposure", reference["replay_exposure"], "replay")):
            def metric(goal):
                path = replay(book(v, goal), phase)
                if lane == "dev_vol":
                    return path.net_return.std(ddof=1) * np.sqrt(PER_YEAR)
                return equity_gold(path)

            goal = brentq(lambda g: metric(g) - observed, 0., np.sqrt(v.max()), xtol=1e-10)
            targets[(lane, *key)] = book(v, goal)
            fitted = metric(goal)
            assert abs(fitted - observed) < 2e-6
            calibration.append({"lane": lane, "anchor": key[0], "arm": key[1], "goal_daily_sd": goal,
                                "reference": observed, "achieved": fitted, "calibrated_on": phase})
    for target in targets.values():
        np.testing.assert_array_equal(target[:, 4], base[:, 4])
    return targets, pd.DataFrame(calibration), book, use, dev, pad


def equity_gold(path):
    return float(path[[f"w_{code}" for code in CODES[:4]]].sum(axis=1).mean())


def paired_scores(actual, prediction, schedule):
    used = schedule.phase.eq("replay") & schedule.label_in_phase
    actual = actual[used].to_numpy()
    columns = prediction.columns
    loss = pd.DataFrame({key: qlike(actual, prediction.loc[used, key].to_numpy()) for key in columns})
    indices = circular_blocks(np.random.default_rng(42), len(actual), 4)
    rows = []
    for anchor, arm in columns:
        loss_of_arm = loss[anchor, arm].to_numpy()
        base = (anchor, "base")
        base_loss = loss[base].to_numpy()
        delta = loss_of_arm - base_loss
        rows.append({"anchor": anchor, "arm": arm, "weeks": len(actual), "qlike": loss_of_arm.mean(),
                     "underestimated_twice_weeks": int((actual > 2 * prediction.loc[used, (anchor, arm)]).sum()),
                     **bootstrap_difference(delta.mean(), delta[indices].mean(axis=1), True)})
    return pd.DataFrame(rows)


def return_statistics(returns):
    stats = risk_stats(returns)
    sharpe = np.sqrt(PER_YEAR) * returns.mean(axis=-1) / returns.std(axis=-1, ddof=1)
    return np.stack((stats[..., 0], stats[..., 1], -stats[..., 2], stats[..., 3], sharpe), axis=-1)


def risk_intervals(accounts):
    rows = []
    n = len(accounts["dev_vol", "ewma", "base"])
    rng = np.random.default_rng(42)
    for block in (20, 10, 40):
        idx = circular_blocks(rng, n, block)
        for lane in ("dev_vol", "replay_exposure"):
            for anchor in ANCHORS:
                values = {arm: accounts[lane, anchor, arm] for arm in ARMS}
                point = {arm: return_statistics(arr) for arm, arr in values.items()}
                draws = {arm: return_statistics(arr[idx]) for arm, arr in values.items()}
                for arm, comparator in (("full", "base"), ("short", "base"), ("full", "static")):
                    delta = point[arm] - point[comparator]
                    delta_draws = draws[arm] - draws[comparator]
                    for i, metric in enumerate(RISK_METRICS):
                        primary = lane == "dev_vol" and arm == "full" and comparator == "base" and i in (1, 2, 4)
                        rows.append({"lane": lane, "anchor": anchor, "arm": arm, "comparator": comparator,
                                     "metric": metric, "block_days": block, "primary": primary,
                                     **bootstrap_difference(float(delta[i]), delta_draws[:, i], True)})
    intervals = pd.DataFrame(rows)
    for _, group in intervals.loc[intervals.primary].groupby("block_days"):
        intervals.loc[group.index, "p_holm"] = holm_adjust(group.p_raw)
    return intervals


def run(output):
    market, _, data_hashes = load_market()
    assert market.close.index[-1] == STUDY_CUTOFF
    schedule, risk, features, _, base, periods, _ = prepare(market)
    quotes, cash = load_cash(market.close.index)
    anchors, parameters = input_variances(market, schedule, risk, base)
    forecasts, folds = readouts(schedule, risk, features, anchors)
    forecasts["ewma", "raw"] = risk.ewma

    def account(book, phase, fee=5, cash_fee=2):
        return simulate_cash(market, book, periods[phase], fee, quotes, cash["announcements"], cash_fee)

    targets, calibration, make_book, active, dev, pad = holdings(schedule, base, forecasts, account)
    old, _, _ = fit_sleeve_forecasts(schedule, risk, base[schedule.signal_row], build_factors(market.close))
    price = old.loc[active, "full"].to_numpy()
    targets["reference", "price_tmave", "full"] = make_book(price, calibrate_goal(price[dev], pad[dev], .75))
    result, returns, bootstrap = [], {}, {}
    for key, target in targets.items():
        for fee, cash_fee in FEES:
            path = account(target, "replay", fee, cash_fee)
            assert path.index.equals(market.close.index[slice(*periods["replay"])]) and len(path) == 683
            cash_checks(path, quotes, cash["announcements"], cash_fee)
            metrics = performance_stats(path)
            result.append({"lane": key[0], "anchor": key[1], "arm": key[2], "one_way_bps": fee,
                           "cash_bps": cash_fee, **metrics, "average_equity_gold": equity_gold(path),
                           "average_511880": path.cash_etf_weight.mean()})
            if (fee, cash_fee) == FEES[0]:
                bootstrap[key] = path.net_return.to_numpy()
                returns["/".join(key)] = path.net_return

    output.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(ROOT / "results" / "20261122-133621" / "economics.csv")
    reference = history.query("phase == 'replay' and basket == 'original' and strategy == 'frozen_75' "
                              "and cash_mode == 'etf' and one_way_bps == 5").iloc[0]
    for name in ("cagr", "annual_vol", "max_drawdown"):
        reproduced = next(row[name] for row in result if row["anchor"] == "price_tmave" and row["one_way_bps"] == 5)
        np.testing.assert_allclose(reproduced, reference[name], atol=1e-11, rtol=0)
    metrics = pd.DataFrame(result)
    metrics.to_csv(output / "portfolio.csv", index=False, float_format="%.12g")
    pd.DataFrame(returns).to_csv(output / "daily_net_returns.csv", float_format="%.12g")
    risk_intervals(bootstrap).to_csv(output / "risk_intervals.csv", index=False, float_format="%.12g")
    paired_scores(risk.realized, forecasts, schedule).to_csv(output / "forecast.csv", index=False, float_format="%.12g")
    use = schedule.phase.isin(("development", "replay"))
    parameters.loc[use].to_csv(output / "anchor_fits.csv", index=False, float_format="%.12g")
    folds.to_csv(output / "readouts.csv", index=False, float_format="%.12g")
    calibration.to_csv(output / "risk_calibration.csv", index=False, float_format="%.12g")
    meta = {"input_hashes": data_hashes, "cash_source": cash, "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "protocol_sha256": sha256((DEFAULT_OUTPUT / "PROTOCOL.md").read_bytes()).hexdigest(),
            "ledger_checks": len(metrics), "ledger_rows": int(metrics.trading_days.sum()),
            "scoring_weeks": int((schedule.phase.eq("replay") & schedule.label_in_phase).sum())}
    (output / "verification.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metrics.loc[metrics.one_way_bps.eq(5), ["lane", "anchor", "arm", "cagr", "annual_vol",
                      "max_drawdown", "sharpe", "average_equity_gold"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output)
