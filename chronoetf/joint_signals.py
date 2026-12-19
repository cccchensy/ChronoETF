"""Causal trend, downside, drawdown and scenario signals for the joint-risk study."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack

from cash_anchor_study import garch_forecast
from residual_policy import fit_model, forecast
from risk import VAR_FLOOR


NAMES = ("trend", "quantile", "asym_har", "scenario", "adaptive")
ANCHORS = ("ewma", "garch_tmave")
HORIZONS = (10, 20)
SCENARIO_SCALES = np.array([.35, .50, .65, .80, 1.])
FREEZE_YEAR = 2026


def depth(moves):
    wealth = np.exp(np.cumsum(moves, axis=-1))
    return (1 - wealth / np.maximum.accumulate(np.maximum(wealth, 1), axis=-1)).max(axis=-1)


def variance_predictions(market, schedule, risk, base, features):
    changes = np.log(market.close.iloc[:, :4]).diff().to_numpy()
    garch = []
    for t in schedule.signal_row:
        weights = base[t, :4]
        mask = weights > 0
        moves = changes[max(1, t - 503):t + 1, mask] @ (weights[mask] / weights.sum())
        garch.append(garch_forecast(moves[np.isfinite(moves)] ** 2)[0])

    predictions = {}
    for name, variance in zip(ANCHORS, (risk.ewma.to_numpy(), np.array(garch))):
        history = schedule.execution_date.dt.year.le(FREEZE_YEAR)
        result, folds, coefficients, _ = forecast(schedule.loc[history], risk.loc[history].assign(ewma=variance[history]),
                                                   {k: v[history] for k, v in features.items()}, ("joint_full",))
        assert (folds.last_train_label < folds.first_signal_row).all()
        column = "calibrated" if name == "ewma" else "joint_full_paired"
        estimate = result[column].reindex(schedule.index).to_numpy()
        if (~history).any():
            param = folds.loc[folds.year.eq(FREEZE_YEAR)].iloc[0]
            value = variance[~history] * param.ewma_calibration
            if name == "garch_tmave":
                c = coefficients.loc[coefficients.year.eq(FREEZE_YEAR)].sort_values("feature")
                standard = np.clip((features["joint_full"][~history] - c.center.to_numpy()[1:])
                                   / c.scale.to_numpy()[1:], -3, 3)
                linear = np.column_stack((np.ones(len(standard)), standard)) @ c.beta.to_numpy()
                correction = np.clip(linear - np.log(param.ewma_calibration), -np.log(2), np.log(2))
                value *= np.exp(param.paired_gamma * correction)
            estimate[~history] = value
        predictions[name] = estimate
    return predictions


def signed_variance(returns, lookback):
    recent = returns[-lookback:]
    return (np.mean(np.minimum(recent, 0) ** 2), np.mean(np.maximum(recent, 0) ** 2))


def observations(market, schedule, base):
    closing = np.log(market.close).diff().to_numpy()
    opening = np.log(market.opening).diff().to_numpy()
    labels, predictors, scenarios = [], [], []
    for t in schedule.signal_row:
        group_features, group_labels = [], []
        for assets in (slice(0, 3), slice(3, 4)):
            weights = base[t, assets]
            weights = weights / weights.sum()
            recent = closing[t - 21:t + 1, assets] @ weights
            signed = np.array([signed_variance(recent, n) for n in (1, 5, 22)])
            trend = []
            for horizon in HORIZONS:
                values = recent[-horizon:]
                total = values.sum()
                downside = -total / max(np.linalg.norm(values), np.sqrt(VAR_FLOOR))
                trend.append(max(0., downside) if np.count_nonzero(values < 0) > horizon / 2 else 0.)
            group_features.append([*trend, *signed.flatten(), *signed.sum(axis=1)])
            future = opening[t + 2:t + 22, assets] @ weights
            path = [depth(future[:h]) if len(future) >= h else np.nan for h in HORIZONS]
            downside = (np.minimum(future[:5], 0) ** 2).mean() if len(future) >= 5 else np.nan
            group_labels.append([*path, downside])
        labels.append(group_labels)
        predictors.append(group_features)
        daily = closing[max(1, t - 503):t + 1]
        risky = daily[:, :4] @ base[t, :4]
        debt = daily[:, 4] * base[t, 4]
        paths = sliding_window_view(risky, 20)
        bonds = sliding_window_view(debt, 20)
        valid = np.isfinite(paths).all(axis=1) & np.isfinite(bonds).all(axis=1)
        if valid.sum() < 30:
            raise ValueError("Insufficient complete scenario paths")
        losses = depth(SCENARIO_SCALES[:, None, None] * paths[valid] + bonds[valid])
        k = int(np.ceil(losses.shape[1] * .10))
        scenarios.append(np.sort(losses, axis=1)[:, -k:].mean(axis=1))
    return np.array(predictors), np.array(labels), np.array(scenarios)


def quantile_fit(x, y, x_test):
    """Pinball loss with a small L1 penalty and an unpenalized intercept."""
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)

    def design(values):
        return np.column_stack((np.ones(len(values)), np.clip((values - center) / scale, -3., 3.)))

    matrix = csr_matrix(design(x))
    n, columns = matrix.shape
    penalty = np.r_[0., np.full(columns - 1, .001)]
    cost = np.r_[penalty, penalty, np.full(n, .90 / n), np.full(n, .10 / n)]
    identity = eye(n, format="csr")
    result = linprog(cost, A_eq=hstack([matrix, -matrix, identity, -identity], format="csr"),
                     b_eq=y, bounds=(0., None), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return np.maximum(design(x_test) @ (result.x[:columns] - result.x[columns:2 * columns]), 0.)


def tail_predictions(schedule, common_features, daily, labels):
    times = schedule.signal_row.to_numpy()
    years = np.minimum(schedule.execution_date.dt.year.to_numpy(), FREEZE_YEAR)
    quantiles = np.full((len(schedule), len(ANCHORS), 2, 2), np.nan)
    downside = np.full((len(schedule), 2, 2), np.nan)
    for year in np.unique(years[years >= 2018]):
        test = years == year
        first = times[test][0]
        for group in range(2):
            signed = daily[:, group, 2:8]
            total = daily[:, group, 8:]
            for kind, value in enumerate((total, signed)):
                y = labels[:, group, 2]
                x = np.log(np.maximum(value, VAR_FLOOR))
                train = (times + 6 < first) & np.isfinite(y) & np.isfinite(x).all(axis=1)
                level = max(y[train].mean(), VAR_FLOOR)
                log_var, *_ = fit_model(x, np.full(len(x), level), y, train, test)
                downside[test, kind, group] = level * np.exp(log_var)
            for j, horizon in enumerate(HORIZONS):
                y = labels[:, group, j]
                for a, key in enumerate(("joint_static", "joint_full")):
                    x = np.column_stack((common_features[key], daily[:, group, :2],
                                         np.log(np.maximum(signed, VAR_FLOOR))))
                    train = (times + horizon + 1 < first) & np.isfinite(y) & np.isfinite(x).all(axis=1)
                    quantiles[test, a, group, j] = quantile_fit(x[train], y[train], x[test])
    return quantiles, downside


def adaptive_upper(raw, observed, times, horizon):
    upper = raw.copy()
    residuals = []
    alpha, cursor = .10, 0
    for i, t in enumerate(times):
        while cursor < i and times[cursor] + horizon + 1 <= t:
            if np.isfinite(raw[cursor]) and np.isfinite(observed[cursor]):
                scale = max(raw[cursor], .002)
                residuals.append((observed[cursor] - raw[cursor]) / scale)
                if len(residuals) >= 20:
                    error = float(observed[cursor] > upper[cursor])
                    alpha = np.clip(alpha + .02 * (.10 - error), .025, .30)
            cursor += 1
        if np.isfinite(raw[i]) and len(residuals) >= 20:
            shift = np.quantile(residuals[-52:], 1 - alpha, method="higher")
            upper[i] = max(0., raw[i] + shift * max(raw[i], .002))
    return upper


def hysteresis(scores, low):
    active = np.zeros(scores.shape[1], dtype=bool)
    caps = np.ones_like(scores)
    for index, row in enumerate(scores):
        active = np.where(active, row > low, row >= 1.)
        caps[index, active] = .65
    return caps


def guard_limits(schedule, daily, labels, scenarios, quantiles, downside):
    dev = schedule.phase.eq("development").to_numpy()
    signals = schedule.signal_row.to_numpy()

    def grouped_caps(values):
        denom = np.maximum(np.quantile(values[dev], .80, axis=0), 1e-8)
        score = (values / denom).max(axis=2)
        return hysteresis(score, np.quantile(score[dev], .55, axis=0))

    tail_limit = np.quantile(scenarios[dev, -1], .80)
    caps_scenario = np.max(np.where(scenarios <= tail_limit, SCENARIO_SCALES, .35), axis=1)
    limits, monitoring = {}, {}
    trail = daily[:, :, :2].max(axis=2)
    trail_limit = np.maximum(np.quantile(trail[dev], .80, axis=0), 1e-8)
    trail_caps = hysteresis(trail / trail_limit, np.quantile(trail[dev], .55, axis=0) / trail_limit)
    for a, name in enumerate(ANCHORS):
        raw = quantiles[:, a]
        adjusted = raw.copy()
        for g in range(2):
            for h, horizon in enumerate(HORIZONS):
                adjusted[:, g, h] = adaptive_upper(raw[:, g, h], labels[:, g, h], signals, horizon)
        protective = {
            "trend": trail_caps,
            "quantile": grouped_caps(raw),
            "asym_har": grouped_caps(downside[:, 1, :, None]),
            "scenario": np.broadcast_to(caps_scenario[:, None], (len(dev), 2)),
            "adaptive": grouped_caps(adjusted),
        }
        for candidate, caps in protective.items():
            limits[(name, candidate)] = caps
        monitoring[name] = (raw, adjusted)
    return limits, monitoring
