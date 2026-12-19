"""重绘冻结控仓和 A05 风险对照，复算冻结策略的回撤区间。"""

from pathlib import Path
import sys

from plot_a05_figures import MODELS, grid, plt, np, pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "chronoetf"))
from backtest import BOOTSTRAP_SEED
from horizon import holm_adjust
from strategy import bootstrap_difference, circular_blocks

FROZEN = ROOT.parent / "chronoetf" / "results" / "20261116-163605"
EVIDENCE = ROOT / "evidence"
FIGURES = ROOT / "figures"
REFERENCES = ("budget_60", "ewma_75", "matched_75")


def replay(table):
    return pd.read_csv(table).query("phase == 'replay' and year == 'all' and one_way_bps == 5").set_index("strategy")


def drawdown_depth(returns):
    nav = np.cumprod(1 + returns, axis=-1)
    peak = np.maximum.accumulate(np.maximum(nav, 1), axis=-1)
    return (1 - nav / peak).max(axis=-1)


def paired_drawdown(frozen):
    nav = pd.read_csv(FIGURES / "frozen_paths.csv").pivot(index="date", columns="strategy", values="nav").sort_index()
    keys = ["full_75", *REFERENCES]
    returns = (nav.div(nav.shift(fill_value=1)) - 1)[keys]
    assert len(returns) == 683 and returns.notna().all().all()
    daily = returns.to_numpy().T
    depths = drawdown_depth(daily)
    np.testing.assert_allclose(depths, -frozen.loc[keys, "max_drawdown"], atol=1e-10, rtol=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for block in (10, 20, 40):
        sample = circular_blocks(rng, len(returns), block)
        boot = drawdown_depth(daily[:, sample])
        estimates = [
            bootstrap_difference(100 * (depths[i] - depths[0]), 100 * (boot[i] - boot[0]), with_pvalue=True)
            for i in range(1, len(keys))
        ]
        adjusted = holm_adjust(np.array([row["p_raw"] for row in estimates]))
        for ref, summary, p in zip(REFERENCES, estimates, adjusted):
            rows.append({"candidate": "full_75", "benchmark": ref, "block_days": block, "observations": len(returns),
                         "reduction_pp": summary["difference"], "lower_pp": summary["lower"], "upper_pp": summary["upper"],
                         "p_raw": summary["p_raw"], "p_holm": p})
    pd.DataFrame(rows).to_csv(EVIDENCE / "frozen_drawdown_paired.csv", index=False, float_format="%.10g")


def risk_comparison(table, styles, filename, decimals=2):
    labels, colors = zip(*styles.values())
    comparison = table.loc[list(styles)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.45), sharey=True)
    fig.subplots_adjust(wspace=.22)
    for ax, key, title in zip(axes, ["annual_vol", "max_drawdown"], ["年化波动", "最大回撤深度"]):
        values = 100 * comparison[key].abs()
        bars = ax.barh(labels, values, color=colors, height=.65)
        ax.bar_label(bars, labels=[f"{value:.{decimals}f}%" for value in values], padding=4)
        ax.set(title=title, xlim=(0, values.max() * 1.28))
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
        grid(ax, "x")
    axes[0].invert_yaxis()
    fig.savefig(FIGURES / filename, dpi=220, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["SimSun", "DejaVu Serif"], "font.size": 11,
                         "text.color": "#263445", "axes.labelcolor": "#263445"})
    frozen = replay(FROZEN / "portfolio_metrics.csv")
    paired_drawdown(frozen)
    risk_comparison(frozen, {
        "budget_60": ("固定 60 日风险预算", "#687787"),
        "matched_75": ("回放敞口配平的静态策略", "#8496a9"),
        "ewma_75": ("原始 EWMA 控仓", "#d55e00"),
        "full_75": ("T-MAVE 冻结强控波", "#0072b2"),
    }, "frozen_risk_comparison.png")
    a05 = replay(EVIDENCE / "a05" / "portfolio_metrics.csv")
    risk_comparison(a05, {f"matched_{key}_75": (name, color) for key, (name, color, _) in MODELS.items()},
                    "a05_matched_risk.png")
