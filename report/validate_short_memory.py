"""Replay, freeze, and score the registered two-model QLIKE comparison."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parent
ENGINE = REPORT.parent / "chronoetf"
EVIDENCE = REPORT / "evidence" / "forward_qlike"
sys.path.insert(0, str(ENGINE))

from backtest import BOOTSTRAP_REPS, BOOTSTRAP_SEED, CODES, Market, load_market
from drawdown_research import SLOW
from prepare_daily import ENDPOINT, PRICE_COLUMNS, load_history
from residual_policy import forecast, prepare
from risk import qlike
from strategy import bootstrap_difference, circular_blocks
from tmave import MIN_FRESH_SESSIONS, period_ranges


BOUNDARY = pd.Timestamp("2026-10-30")
LOCKED = pd.Timestamp("2026-11-29")
UPDATE = pd.Timestamp("2026-11-27")
MIN_PAIRS = 25
MODELS = ("short", "joint_static")
TICKERS = dict(zip(CODES, ("sh510300", "sh510500", "sz159915", "sh518880", "sh511010")))
ARCHIVES = {
    "short": ("20261121-235427", "short"),
    "joint_static": ("20261116-190622", "joint_static_paired"),
}
CODE_FILES = ("backtest.py", "drawdown_research.py", "prepare_daily.py", "residual_policy.py",
              "risk.py", "sleeves.py", "strategy.py", "tmave.py", "volatility_policy.py")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def inputs(market):
    if market.close.index[-1] != BOUNDARY:
        raise ValueError("Historical market ends on a different date from the registered boundary")
    suffix = f"{market.close.index[0]:%y%m%d}-{BOUNDARY:%y%m%d}"
    return {code: ENGINE / "data" / f"{code}_{suffix}.csv" for code in CODES}


def signatures(market):
    return {
        "market_sha256": {key: fingerprint(path) for key, path in inputs(market).items()},
        "engine_sha256": {name: fingerprint(ENGINE / name) for name in CODE_FILES},
        "runner_sha256": fingerprint(Path(__file__)),
        "protocol_sha256": fingerprint(EVIDENCE / "PROTOCOL.md"),
    }


def design_features(features):
    short = features["joint_full"].copy()
    short[:, SLOW] = 0
    return {"short": short, "joint_static": features["joint_static"]}


def apply_readout(ewma, features, params):
    calibrated = ewma * params["calibration"]
    standardized = np.clip((features - params["center"]) / params["scale"], -3, 3)
    design = np.column_stack((np.ones(len(features)), standardized))
    correction = design @ np.asarray(params["beta"]) - np.log(params["calibration"])
    return calibrated * np.exp(params["paired_gamma"] * np.clip(correction, -np.log(2), np.log(2)))


def freeze():
    path = EVIDENCE / "frozen.json"
    if path.exists():
        raise FileExistsError(f"Keep the existing parameter lock: {path}")
    market, _, _ = load_market()
    schedule, risk, features = prepare(market)[:3]
    features = design_features(features)
    predictions, folds, coefs, _ = forecast(schedule, risk, features, MODELS)
    replay = schedule.phase.eq("replay") & schedule.label_in_phase
    in_2026 = schedule.execution_date.dt.year.eq(2026)
    models = {}
    for name in MODELS:
        folder, method = ARCHIVES[name]
        archive = ENGINE / "results" / folder / "forecast_losses.csv"
        ref = pd.read_csv(archive, parse_dates=["signal_date"])
        ref = ref.loc[ref.phase.eq("replay") & ref.model.eq(method)]
        if "basket" in ref:
            ref = ref.loc[ref.basket.eq("original")]
        np.testing.assert_array_equal(schedule.signal_date[replay].to_numpy(), ref.signal_date.to_numpy())
        estimate = predictions[f"{name}_paired"]
        np.testing.assert_allclose(estimate[replay], ref.forecast, rtol=2e-9, atol=1e-14)
        np.testing.assert_allclose(risk.realized[replay], ref.realized, rtol=2e-9, atol=1e-14)
        replay_loss = qlike(risk.realized[replay].to_numpy(), estimate[replay].to_numpy())
        np.testing.assert_allclose(replay_loss, ref.qlike, rtol=2e-9, atol=2e-12)
        fold = folds.loc[folds.year.eq(2026) & folds.model.eq(name)].iloc[0]
        shape = coefs.loc[coefs.year.eq(2026) & coefs.model.eq(name)].sort_values("feature")
        static = {
            "calibration": float(fold.ewma_calibration),
            "paired_gamma": float(fold.paired_gamma),
            "beta": shape.beta.tolist(),
            "center": shape.center.iloc[1:].tolist(),
            "scale": shape.scale.iloc[1:].tolist(),
            "training_weeks": int(fold.training_weeks),
            "last_training_label": str(market.close.index[int(fold.last_train_label)].date()),
            "replay_weeks_verified": int(replay.sum()),
            "replay_mean_qlike": float(replay_loss.mean()),
            "archive_sha256": fingerprint(archive),
        }
        locked_estimate = apply_readout(risk.ewma[in_2026].to_numpy(), features[name][in_2026], static)
        np.testing.assert_allclose(locked_estimate, estimate[in_2026], rtol=1e-12, atol=1e-15)
        models[name] = static
    save_json(path, {"boundary": str(BOUNDARY.date()), "locked_on": str(LOCKED.date()),
                     **signatures(market), "models": models})
    print(json.dumps({name: {"replay_qlike": p["replay_mean_qlike"], "gamma": p["paired_gamma"],
                            "last_label": p["last_training_label"]} for name, p in models.items()}, indent=2))


def fetch():
    market, _, _ = load_market()
    verify_lock(market)
    start = date(2026, 10, 1)
    raw_folder = ENGINE / "results" / "forward-qlike-20261127"
    raw_folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(CODES)) as workers:
        jobs = {code: workers.submit(load_history, ticker, start, UPDATE.date()) for code, ticker in TICKERS.items()}
        for code, job in jobs.items():
            bars = job.result()
            frame = pd.DataFrame.from_dict(bars, orient="index", columns=(*PRICE_COLUMNS, "volume_lots"))
            frame.sort_index().rename_axis("date").to_csv(raw_folder / f"{code}.csv")
            print(code, len(frame), frame.index.min(), frame.index.max())


def verify_lock(market):
    locked = json.loads((EVIDENCE / "frozen.json").read_text(encoding="utf-8"))
    if any(locked[key] != value for key, value in signatures(market).items()):
        raise ValueError("Registered history, source, or protocol differs from the freeze")
    return locked["models"]


def extend_market(market, raw_folder):
    columns = list(PRICE_COLUMNS)
    received, checks = {}, {}
    for code, path in inputs(market).items():
        raw = raw_folder / f"{code}.csv"
        later = pd.read_csv(raw, index_col="date", parse_dates=True)
        old = pd.read_csv(path, index_col="date", parse_dates=True)
        overlap = old.index.intersection(later.index)
        if len(overlap) < 10:
            raise ValueError(f"{code}: only {len(overlap)} overlapping trading dates")
        ratios = (old.loc[overlap, columns] / later.loc[overlap, columns]).to_numpy()
        scale = 1.0 if np.max(np.abs(ratios - 1)) <= 1e-4 else float(np.median(ratios))
        max_error = float(np.max(np.abs(ratios / scale - 1)))
        if max_error > 1e-4:
            raise ValueError(f"{code}: hfq price basis changed non-proportionally (relative error {max_error:.6g})")
        new = later.loc[later.index > BOUNDARY].copy()
        new[columns] *= scale
        checks[code] = {"overlap_days": len(overlap), "price_multiplier": scale,
                        "maximum_relative_price_error": max_error, "source_sha256": fingerprint(raw)}
        received[code] = new
    expected = pd.bdate_range(BOUNDARY + pd.Timedelta(days=1), UPDATE)
    for code, new in received.items():
        if not new.index.equals(expected):
            raise ValueError(f"{code}: expected {len(expected)} trading dates, received {list(new.index.date)}")
    data = {field: pd.DataFrame({code: received[code][field] for code in CODES})
            for field in ("open", "close", "volume_lots")}
    updated = Market(pd.concat([market.opening, data["open"]]), pd.concat([market.close, data["close"]]),
                     pd.concat([market.volume, data["volume_lots"]]))
    return updated, checks


def score(market, params, raw_folder):
    updated, checks = extend_market(market, raw_folder)
    dates = updated.close.index
    start = dates.searchsorted(BOUNDARY, side="right")
    periods, _ = period_ranges(dates, str(LOCKED.date()))
    periods["new_holdout"] = (start, len(dates))
    schedule, risk, features = prepare(updated, str(LOCKED.date()), evaluation_periods=periods)[:3]
    chosen = schedule.phase.eq("new_holdout") & schedule.label_in_phase
    selected = schedule.loc[chosen, ["signal_date", "execution_date", "label_row"]].reset_index(drop=True)
    selected["label_date"] = dates[selected.pop("label_row").to_numpy()]
    assert selected.execution_date.gt(BOUNDARY).all()
    assert selected.label_date.le(UPDATE).all()
    selected["realized"] = risk.realized[chosen].to_numpy()
    features = design_features(features)
    for name in MODELS:
        predicted = apply_readout(risk.ewma[chosen].to_numpy(), features[name][chosen], params[name])
        if not np.isfinite(predicted).all() or not np.isfinite(selected.realized).all():
            raise ValueError("A mature pair is missing a valid forecast or label")
        selected[f"{name}_forecast"] = predicted
        selected[f"{name}_qlike"] = qlike(selected.realized.to_numpy(), predicted)
    delta = selected.short_qlike - selected.joint_static_qlike
    selected["paired_delta"] = delta
    selected["sample_type"] = np.where(selected.signal_date.gt(LOCKED), "post_lock_signal", "historical_holdout")
    return selected, checks, int(len(dates) - start)


def intervals(delta, sessions):
    if sessions < MIN_FRESH_SESSIONS or len(delta) < MIN_PAIRS:
        return []
    assert BOOTSTRAP_REPS == 2000 and BOOTSTRAP_SEED == 42
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return [{"block_weeks": block, **bootstrap_difference(float(delta.mean()),
              delta[circular_blocks(rng, len(delta), block)].mean(axis=1), with_pvalue=True)}
            for block in (4, 2, 8)]


def evaluate():
    market, _, _ = load_market()
    parameters = verify_lock(market)
    pairs, checks, sessions = score(market, parameters, ENGINE / "results" / "forward-qlike-20261127")
    delta = pairs.paired_delta.to_numpy()
    confidence = intervals(delta, sessions)
    result = {"update": str(UPDATE.date()), "source": ENDPOINT, "added_sessions": sessions,
              "mature_pairs": len(pairs), "post_lock_signal_pairs": int(pairs.sample_type.eq("post_lock_signal").sum()),
              "mean_qlike": {name: float(pairs[f"{name}_qlike"].mean()) if len(pairs) else None for name in MODELS},
              "mean_paired_delta": float(delta.mean()) if len(delta) else None,
              "interval_status": "available" if confidence else "insufficient_sample",
              "minimum_sessions": MIN_FRESH_SESSIONS, "minimum_pairs": MIN_PAIRS,
              "intervals": confidence, "price_checks": checks}
    pairs.to_csv(EVIDENCE / "new_weekly.csv", index=False)
    save_json(EVIDENCE / "result.json", result)
    print(pairs.to_string(index=False))
    print(json.dumps({key: value for key, value in result.items() if key != "price_checks"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fetch", "evaluate"))
    action = parser.parse_args().action
    {"freeze": freeze, "fetch": fetch, "evaluate": evaluate}[action]()
