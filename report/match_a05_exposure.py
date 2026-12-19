"""用已归档预测做回放期平均股金敞口配平。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from plot_risk_comparison import EVIDENCE, drawdown_depth, risk_comparison
from plot_a05_figures import MODELS, grid, plt, save
from backtest import BOOTSTRAP_SEED, CODES, PER_YEAR, load_market, simulate
from horizon import holm_adjust
from strategy import allocations, base_portfolio, bootstrap_difference, circular_blocks, performance_stats
from tmave import period_ranges
from volatility_policy import holding_schedule, risk_multiplier


ARCHIVE = EVIDENCE / "a05"
MODELS_TO_MATCH = ("ewma", "calibrated", "joint_full_paired", "a05_paired")
REPLAY = "replay"
FEE_BPS = 5
RISK_MEASURES = ("annual_vol", "max_drawdown_depth")


def equity_gold(path):
    return path[[f"w_{code}" for code in CODES[:4]]].sum(axis=1).mean()


def match_accounts(forecast_file):
    receipt = json.loads((ARCHIVE / "verification.json").read_text(encoding="utf-8"))
    protocol = json.loads((ARCHIVE / "protocol.json").read_text(encoding="utf-8"))
    assert sha256(forecast_file.read_bytes()).hexdigest() == receipt["files"]["weekly_forecasts.csv"]
    market, _, hashes = load_market()
    assert hashes == protocol["input_hashes"]
    periods, _ = period_ranges(market.close.index, "2026-11-16")
    schedule = holding_schedule(market.close.index, periods).query("phase == @REPLAY")
    forecasts = pd.read_csv(forecast_file, parse_dates=["signal_date", "execution_date"]).query("phase == @REPLAY")
    for col in ("signal_row", "signal_date", "execution_date"):
        np.testing.assert_array_equal(forecasts[col], schedule[col])
    signal_rows = schedule.signal_row.to_numpy()
    base = base_portfolio(market, allocations(market.close, signal_rows)["budget_60"])
    variance = forecasts[[f"forecast_{key}" for key in MODELS_TO_MATCH]].to_numpy().T
    assert np.isfinite(variance).all() and (variance > 0).all()

    def account(key, risk, goal):
        targets = base.copy()
        targets[signal_rows, :4] *= risk_multiplier(goal, risk)[:, None]
        return simulate(market, targets, key, *periods[REPLAY], FEE_BPS)

    calibration = pd.read_csv(ARCHIVE / "risk_calibration.csv").set_index("strategy")
    saved = pd.read_csv(ARCHIVE / "portfolio_metrics.csv").query(
        "phase == @REPLAY and year == 'all' and one_way_bps == @FEE_BPS").set_index("strategy")
    seed_goals = {key: calibration.at[f"matched_{key}_75", "goal_daily_sd"] for key in MODELS_TO_MATCH}
    previous = {key: account(key, risk, seed_goals[key]) for key, risk in zip(MODELS_TO_MATCH, variance)}
    fields = ["cagr", "annual_vol", "max_drawdown", "mean_equity_weight", "mean_gold_weight"]
    for key, path in previous.items():
        values = performance_stats(path)
        np.testing.assert_allclose([values[name] for name in fields],
                                   saved.loc[f"matched_{key}_75", fields].to_numpy(dtype=float), atol=1e-10, rtol=0)
        assert len(path) == 683 and path.index.equals(previous["ewma"].index)
        np.testing.assert_allclose(path[["target_511010"]], previous["ewma"][["target_511010"]], atol=1e-12, rtol=0)

    reference = equity_gold(previous["ewma"])
    matched, rows = {}, []
    for key, risk in zip(MODELS_TO_MATCH, variance):
        goal = seed_goals["ewma"] if key == "ewma" else brentq(
            lambda g: equity_gold(account(key, risk, g)) - reference, 0., np.sqrt(risk.max()), xtol=1e-14)
        path = previous[key] if key == "ewma" else account(key, risk, goal)
        average = equity_gold(path)
        assert abs(average - reference) < 1e-10
        assert path.index.equals(previous[key].index)
        matched[key] = path["net_return"]
        metrics = performance_stats(path)
        rows.append({"model": key, "prior_goal_daily_sd": seed_goals[key], "goal_daily_sd": goal,
                     "prior_average_equity_gold": equity_gold(previous[key]), "average_equity_gold": average,
                     "exposure_gap_pp": 100 * (average - reference), "observations": len(path),
                     **{k: metrics[k] for k in (*fields, "cdar95", "sharpe")}})
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(matched)


def paired_intervals(returns):
    def risks(daily):
        return (daily.std(axis=-1, ddof=1) * np.sqrt(PER_YEAR), drawdown_depth(daily))

    net = returns[list(MODELS_TO_MATCH)].to_numpy().T
    candidate = MODELS_TO_MATCH.index("joint_full_paired")
    point = risks(net)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = []
    for block in (10, 20, 40):
        boot = risks(net[:, circular_blocks(rng, len(returns), block)])
        rows = []
        for i, key in enumerate(MODELS_TO_MATCH):
            if i == candidate:
                continue
            for j, metric in enumerate(RISK_MEASURES):
                estimates = bootstrap_difference(100 * (point[j][i] - point[j][candidate]),
                                                 100 * (boot[j][i] - boot[j][candidate]), with_pvalue=True)
                rows.append({"candidate": "joint_full_paired", "benchmark": key, "metric": metric,
                             "block_days": block, "observations": len(returns), **estimates})
        for row, p in zip(rows, holm_adjust(np.array([x["p_raw"] for x in rows]))):
            result.append({**row, "p_holm": p})
    return pd.DataFrame(result)


def plot_deltas(tests):
    primary = tests.query("block_days == 20")
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.25), sharey=True)
    fig.subplots_adjust(wspace=.24)
    for ax, key, title in zip(axes, RISK_MEASURES, ("年化波动差", "最大回撤深度差")):
        t = primary[primary.metric.eq(key)]
        y = np.arange(len(t))
        x = t.difference.to_numpy()
        ax.axvline(0, color="#687787", linestyle="--", linewidth=1)
        ax.errorbar(x, y, xerr=[x - t.lower, t.upper - x], fmt="o", capsize=4, color="#0072b2")
        ax.set(title=title, yticks=y, yticklabels=[MODELS[k][0] for k in t.benchmark],
               xlabel="对照减完整 T-MAVE（百分点）")
        grid(ax, "x")
    axes[0].invert_yaxis()
    save(fig, "exposure_matched_deltas")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast_file", type=Path, help="QuantForge 原运行的 weekly_forecasts.csv")
    summary, returns = match_accounts(parser.parse_args().forecast_file)
    tests = paired_intervals(returns)
    summary.to_csv(EVIDENCE / "matched_exposure_summary.csv", float_format="%.12g")
    tests.to_csv(EVIDENCE / "matched_exposure_intervals.csv", index=False, float_format="%.12g")
    plt.rcParams.update({"font.family": ["SimSun", "DejaVu Serif"], "font.size": 11,
                         "text.color": "#263445", "axes.labelcolor": "#263445"})
    risk_comparison(summary, {k: MODELS[k][:2] for k in MODELS_TO_MATCH}, "a05_exposure_matched_risk.png", decimals=3)
    plot_deltas(tests)
    print(summary.to_string())
    print(tests.query("block_days == 20").to_string(index=False))
