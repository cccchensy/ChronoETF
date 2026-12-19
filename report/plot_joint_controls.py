"""Plot the registered comparisons and the latest independent sample status."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd


REPORT = Path(__file__).resolve().parent
EVIDENCE = REPORT / "evidence" / "joint_controls"
NAMES = {"ewma": "校准 EWMA", "garch_tmave": "GARCH + T-MAVE"}
PANELS = (("annual_vol", "年化波动（百分点）", 100, -1),
          ("max_drawdown_depth", "最大回撤（百分点）", 100, -1),
          ("sharpe", "净夏普", 1, 1))
STYLE = {"font.family": ["SimSun", "DejaVu Serif"], "font.size": 11, "text.color": "#263445"}


def comparison(archive, relative=False, output=None):
    data = pd.read_csv(archive / "intervals.csv")
    result = json.loads((archive / "verification.json").read_text(encoding="utf-8"))
    stage = "forward" if result["forward_interval_ready"] else "history"
    focus = data.comparator.eq("vol") if relative else data.primary & data.block_days.eq(20)
    data = data.loc[focus & data.phase.eq(stage)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7), sharey=True)
    fig.subplots_adjust(left=.22, right=.98, top=.74, bottom=.27, wspace=.36)
    for ax, (metric, title, scale, favorable) in zip(axes, PANELS):
        if relative:
            title, scale = title.replace("（百分点）", ""), 1
        part = data.loc[data.metric.eq(metric)].set_index("anchor").reindex(NAMES)
        ax.axvline(0, color="#687787", linestyle="--", linewidth=1)
        for i, row in enumerate(part.itertuples()):
            if not np.isfinite(row.difference):
                continue
            point = row.difference * scale
            color = "#0072b2" if point * favorable > 0 else "#d55e00"
            ax.hlines(i, row.lower * scale, row.upper * scale, color=color, linewidth=1.4)
            ax.plot(point, i, "o", color=color)
        ax.set_title(title, pad=8)
        ax.set(yticks=range(2), yticklabels=list(NAMES.values()), ylim=(1.55, -.55))
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", color="#e2e8ef", linewidth=.8)
        ax.xaxis.set_major_locator(MaxNLocator(3 if relative else 4))
        if relative:
            ax.tick_params(axis="x", labelsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=.15)
    title = "独立前瞻" if stage == "forward" else "683 日历史回放"
    name, annotation, filename = (
        ("同敞口相对减仓减仅控波", "触发时将目标仓位乘以 0.80。横线为 20 日配对区间。",
         "joint_control_relative_intervals.png") if relative else
        ("同敞口双控减仅控波", "主候选为持续下跌保护。横线为 20 日配对的名义 95% 区间。",
         "joint_control_intervals.png")
    )
    fig.suptitle(f"{name}  |  {title}", y=.96, fontsize=14, color="#142d4e")
    fig.text(.22, .12, annotation,
             color="#526174", fontsize=10.5)
    note = (f"前瞻：{result['forward_sessions']} 个交易日，{result['forward_mature_weeks']} 个成熟五日预测周。"
            if result["forward_interval_ready"] else
            f"前瞻目前 {result['forward_sessions']} 日、{result['forward_mature_weeks']} 个成熟周，独立区间待积累。")
    fig.text(.22, .04, note, color="#526174", fontsize=10.5)
    fig.savefig(output or REPORT / "figures" / filename, dpi=220)
    plt.close(fig)


def holdout(archive, output=None, relative=False):
    result = json.loads((archive / "verification.json").read_text(encoding="utf-8"))
    phase = "forward" if result["forward_sessions"] else "november"
    source = "daily_returns.csv" if relative else "matched_daily_returns.csv"
    receipts = pd.read_csv(archive / source, index_col=0, parse_dates=True)
    added = "相对减仓" if relative else "双控"
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.72, bottom=.28, wspace=.20)
    for ax, (key, label) in zip(axes, NAMES.items()):
        columns = ([f"{phase}/{key}/{arm}" for arm in ("vol", "relative")] if relative else
                   [f"{phase}/matched/{key}/trend/{arm}" for arm in ("vol", "combined")])
        returns = [receipts[column].dropna() for column in columns]
        for series, line, color, style in zip(returns, ("仅控波", added), ("#687787", "#0072b2"), ("-", "--")):
            wealth = (1 + series).cumprod()
            drawdown = wealth / wealth.cummax().clip(lower=1) - 1
            ax.plot(drawdown.index, drawdown, color=color, linestyle=style, label=line, linewidth=1.6)
        ax.set_title(label, pad=5)
        ax.grid(axis="y", color="#e2e8ef")
        ax.spines[["right", "top"]].set_visible(False)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=4)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x", labelsize=10)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}") if relative else PercentFormatter(1.))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .08),
               ncol=2, frameon=False)
    label = "锁定后前瞻" if phase == "forward" else "11 月新增历史诊断"
    fig.suptitle(f"{label}  |  同敞口下的回撤路径", y=.96, fontsize=14, color="#142d4e")
    note = "回撤从窗口起点净值 1 计算。两条路径的窗口平均股金敞口一致。"
    if not relative:
        note = "回撤从窗口起点净值 1 计算。双控采用主候选持续下跌保护。"
    fig.text(.10, .05, note,
             color="#526174", fontsize=10)
    filename = "joint_control_relative_holdout.png" if relative else "joint_control_holdout.png"
    fig.savefig(output or REPORT / "figures" / filename, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=EVIDENCE)
    parser.add_argument("--relative-archive", type=Path)
    args = parser.parse_args()
    data = args.archive
    plt.rcParams.update(STYLE)
    comparison(data)
    holdout(data)
    relative = args.relative_archive
    if relative is None and data.resolve() == EVIDENCE:
        relative = EVIDENCE / "relative_cap"
    if relative is not None and (relative / "intervals.csv").is_file():
        comparison(relative, relative=True)
        holdout(relative, relative=True)
