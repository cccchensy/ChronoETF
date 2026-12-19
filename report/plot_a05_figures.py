"""从归档预测表和逐日账户生成投递版配图。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "evidence" / "a05"
MODELS = {
    "ewma": ("原始 EWMA", "#687787", ":"),
    "calibrated": ("校准 EWMA", "#d55e00", "-"),
    "joint_full_paired": ("完整 T-MAVE", "#0072b2", "-"),
    "short_paired": ("短记忆 T-MAVE", "#006b5d", "--"),
    "a05_paired": ("QF-RAM A05", "#6945a0", "-."),
}


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"a05_{name}.png", dpi=220, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)


def grid(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#e2e8ef", linewidth=.8)


def forecast_figures(scores):
    years = ["2024", "2025", "2026"]
    year_scores = scores.pivot(index="subset", columns="model", values="qlike").loc[years]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for key, (name, color, style) in MODELS.items():
        ax.plot(years, year_scores[key], marker="o", linestyle=style, color=color, label=name)
    ax.set(xticks=range(3), xticklabels=["2024 年（52 周）", "2025 年（52 周）", "2026 年（41 周）"],
           ylabel="QLIKE", ylim=(.32, 1.08))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=5, frameon=False)
    grid(ax)
    save(fig, "yearly_qlike")

    total = scores.loc[scores.subset.eq("all")].set_index("model").loc[list(MODELS)]
    labels = [name for name, _, _ in MODELS.values()]
    colors = [color for _, color, _ in MODELS.values()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.35), sharey=True)
    for ax, col, title in zip(axes, ["underestimate_twice", "overestimate_twice"],
                              ["实际方差超过预测两倍", "预测方差超过实际两倍"]):
        counts = (total[col] * total.weeks).round().astype(int)
        bars = ax.barh(labels, counts, height=.63, color=colors)
        ax.bar_label(bars, padding=4)
        ax.set(xlim=(0, 68), title=title, xlabel="周数")
        grid(ax, "x")
    axes[0].invert_yaxis()
    save(fig, "error_counts")


def memory_ablation():
    frame = pd.read_csv(ROOT / "evidence" / "cash_anchors" / "forecast.csv")
    data = frame.loc[frame.anchor.eq("ewma")].set_index("arm").loc[["base", "static", "full"]]
    labels = ["校准 EWMA", "同输入静态", "完整 T-MAVE"]
    colors = ["#687787", "#d55e00", "#0072b2"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharey=True)
    for ax, column, title, limit, number_format in (
        (axes[0], "qlike", "五日方差预测 QLIKE", .86, "%.4f"),
        (axes[1], "underestimated_twice_weeks", "实际方差超过预测两倍的周数", 24, "%d"),
    ):
        bars = ax.barh(labels, data[column], height=.56, color=colors)
        ax.bar_label(bars, fmt=number_format, padding=5)
        ax.set(xlim=(0, limit), title=title)
        grid(ax, "x")
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2)
    save(fig, "memory_ablation")


def intervals(rows, labels, xlabel, name):
    y = np.arange(len(rows))
    lo, hi, center = (rows[col].to_numpy() for col in ("lower", "upper", "difference"))
    fig, ax = plt.subplots(figsize=(10, 2.6 if len(rows) == 5 else 1.9))
    ax.axvline(0, color="#687787", linestyle="--", linewidth=1)
    ax.errorbar(center, y, xerr=[center - lo, hi - center], fmt="o", capsize=4, color="#0072b2")
    ax.set(yticks=y, yticklabels=labels, xlabel=xlabel, ylim=(len(y) - .5, -.5))
    grid(ax, "x")
    save(fig, name)


def account_figure(daily_file, scores):
    receipt = json.loads((ARCHIVE / "verification.json").read_text(encoding="utf-8"))
    with daily_file.open("rb") as source:
        assert sha256(source.read()).hexdigest() == receipt["files"]["daily_backtest_5bps.csv"]
    daily = pd.read_csv(daily_file, usecols=["date", "phase", "strategy", "net_return"], parse_dates=["date"])
    matched = [f"matched_{key}_75" for key in MODELS]
    daily = daily.loc[daily.phase.eq("replay") & daily.strategy.isin(matched)]
    returns = daily.pivot(index="date", columns="strategy", values="net_return").sort_index()[matched]
    assert len(returns) == 683 and returns.notna().all().all()
    nav = (1 + returns).cumprod()
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    np.testing.assert_allclose(nav.iloc[-1] - 1, scores.loc[matched, "total_return"], atol=1e-10)
    np.testing.assert_allclose(drawdown.min(), scores.loc[matched, "max_drawdown"], atol=1e-10)
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    fig.subplots_adjust(hspace=.18)
    for ax, data, unit in zip(axes, [nav - 1, drawdown], ["累计净收益", "回撤"]):
        last = data.index[-1]
        gap = (data.max().max() - data.min().min()) * .105
        ordered = data.iloc[-1].sort_values()
        label_y = []
        for value in ordered:
            label_y.append(max(value, label_y[-1] + gap) if label_y else value)
        center_shift = np.median(np.array(label_y) - ordered.to_numpy())
        levels = dict(zip(ordered.index, np.array(label_y) - center_shift))
        low = min(data.min().min(), min(levels.values()))
        high = max(data.max().max(), max(levels.values()))
        padding = .06 * (high - low)
        label_date = last + pd.Timedelta(days=28)
        for key, strategy in zip(MODELS, matched):
            name, color, style = MODELS[key]
            ax.plot(data.index, data[strategy], color=color, linestyle=style, linewidth=1.55)
            ax.annotate(name, xy=(last, data[strategy].iat[-1]), xytext=(label_date, levels[strategy]),
                        color=color, va="center", fontsize=10.2,
                        arrowprops={"arrowstyle": "-", "color": color, "linewidth": .8, "shrinkA": 2, "shrinkB": 0})
        ax.set(xlim=(data.index[0], last + pd.Timedelta(days=205)),
               ylim=(low - padding, high + padding), ylabel=unit)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        grid(ax)
    months = pd.to_datetime(["2024-01-02", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01"])
    axes[-1].set_xticks(months, labels=months.strftime("%Y-%m"))
    save(fig, "matched_nav_drawdown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily_file", type=Path, nargs="?")
    parser.add_argument("--memory-only", action="store_true")
    args = parser.parse_args()
    if not args.memory_only and args.daily_file is None:
        parser.error("daily_file is required for the full set of figures")
    plt.rcParams.update({"font.family": ["SimSun", "DejaVu Serif"], "font.size": 11,
                         "text.color": "#263445", "axes.labelcolor": "#263445"})
    memory_ablation()
    if args.memory_only:
        return
    scores = pd.read_csv(ARCHIVE / "forecast_scores.csv").query("phase == 'replay'")
    forecast_figures(scores)
    pred = pd.read_csv(ARCHIVE / "forecast_intervals.csv").query("phase == 'replay' and block_weeks == 4")
    intervals(pred, [f"{MODELS[r.candidate][0]} / {MODELS[r.baseline][0]}" for r in pred.itertuples()],
              "QLIKE 差（候选减对照，左侧表示候选损失较低）", "forecast_intervals")
    econ = pd.read_csv(ARCHIVE / "economic_intervals_5bps.csv").query(
        "phase == 'replay' and block == 20 and metric == 'cagr' and strategy == 'matched_a05_paired_75'")
    econ.loc[:, ["difference", "lower", "upper"]] *= 100
    intervals(econ, [MODELS[key.removeprefix("matched_").removesuffix("_75")][0] for key in econ.benchmark],
              "A05 净年化减对照（百分点）", "cagr_intervals")
    portfolio = pd.read_csv(ARCHIVE / "portfolio_metrics.csv").query(
        "phase == 'replay' and year == 'all' and one_way_bps == 5").set_index("strategy")
    account_figure(args.daily_file, portfolio)


if __name__ == "__main__":
    main()
