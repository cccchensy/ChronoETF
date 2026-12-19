"""Plot the registered three-by-three risk comparisons for the 511880 study."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


REPORT = Path(__file__).resolve().parent
LABELS = {"ewma": "EWMA", "garch": "GARCH(1,1)", "har": "HAR（日线）"}
PANELS = (("annual_vol", "年化波动（百分点）", 100, -1),
          ("max_drawdown_depth", "最大回撤深度（百分点）", 100, -1),
          ("sharpe", "净夏普", 1, 1))


def main():
    intervals = pd.read_csv(REPORT / "evidence" / "cash_anchors" / "risk_intervals.csv")
    data = intervals.loc[intervals.primary & intervals.block_days.eq(20)]
    plt.rcParams.update({"font.family": ["SimSun", "DejaVu Serif"], "font.size": 11,
                         "text.color": "#263445", "axes.labelcolor": "#263445"})
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.85), sharey=True)
    fig.subplots_adjust(left=.17, right=.97, top=.76, bottom=.26, wspace=.34)
    fig.suptitle("接入完整 T-MAVE 后的净回测变化", y=.96, fontsize=13, color="#142d4e")
    for ax, (metric, title, scale, favorable) in zip(axes, PANELS):
        part = data.loc[data.metric.eq(metric)].set_index("anchor").loc[list(LABELS)]
        ax.axvline(0, color="#687787", linewidth=1, linestyle="--")
        ax.set_title(title, fontsize=11.5, pad=8)
        ax.grid(axis="x", color="#e2e8ef", linewidth=.8)
        ax.set_axisbelow(True)
        for i, row in enumerate(part.itertuples()):
            v = row.difference * scale
            color = "#0072b2" if v * favorable > 0 else "#d55e00"
            ax.hlines(i, row.lower * scale, row.upper * scale, color=color, linewidth=1.3)
            ax.plot(v, i, "o", color=color)
        ax.margins(x=.15)
        ax.set(yticks=range(3), yticklabels=list(LABELS.values()), ylim=(2.55, -.55))
        ax.tick_params(axis="y", length=0, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(.17, .11, "圆点为「完整 T-MAVE 减校准基线」，横线为 20 日配对的名义 95% 区间。",
             fontsize=10.3, color="#526174")
    fig.text(.17, .04, "蓝色表示该指标点估计改善。三组均以开发期实际波动匹配，闲置资金配置 511880。",
             fontsize=10.3, color="#526174")
    fig.savefig(REPORT / "figures" / "cash_anchor_intervals.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
