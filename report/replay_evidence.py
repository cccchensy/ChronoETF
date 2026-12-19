"""Publish only aggregate diagnostics. Reject mismatches between independent runs."""

import argparse
from pathlib import Path
import json
import hashlib
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evidence" / "replay"
CHART = ROOT / "figures"
BLUE, ORANGE, NAVY = "#1764AB", "#C95417", "#102E53"
plt.rcParams.update(
    {
        "font.sans-serif": [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#aabbcd",
        "font.size": 11,
    }
)


def write(name, fig):
    fig.savefig(CHART / name, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def forecast():
    f = pd.read_csv(
        ROOT.parent / "chronoetf/results/20261116-190622/weekly_forecasts.csv"
    )
    f = f.loc[(f.phase == "replay") & f.label_in_phase].reset_index(drop=True)
    assert len(f) == 145
    for key in ["calibrated", "joint_static_paired", "joint_full_paired"]:
        ratio = f.realized / f["forecast_" + key]
        f[key] = ratio - np.log(ratio) - 1
    f["gap"] = f.joint_full_paired - f.joint_static_paired
    rng = np.random.default_rng(42)
    idx = (rng.integers(len(f), size=(10000, 37, 1)) + np.arange(4)).reshape(10000, -1)[
        :, : len(f)
    ] % len(f)
    rows = []
    for key, mask in (
        [("all", np.ones(len(f), bool))]
        + [
            (k, f.regime.eq(k).values)
            for k in ["confirmed_under", "confirmed_over", "quiet", "mixed"]
        ]
        + [
            (str(y), f.execution_date.str.startswith(str(y)).values)
            for y in range(2024, 2027)
        ]
    ):
        selected = mask[idx]
        n = selected.sum(1)
        means = (f.gap.values[idx] * selected).sum(1)[n > 0] / n[n > 0]
        g = f.loc[mask]
        rows.append(
            [
                key,
                len(g),
                g.calibrated.mean(),
                g.joint_static_paired.mean(),
                g.joint_full_paired.mean(),
                g.gap.mean(),
                (g.gap < 0).sum(),
                *np.quantile(means, [0.025, 0.975]),
                len(means),
            ]
        )
    d = pd.DataFrame(
        rows,
        columns="subset weeks calibrated static full gap wins lower upper valid".split(),
    )
    d.to_csv(OUT / "memory.csv", index=False)
    d = d.iloc[1:5].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.0, 3.0))
    y = np.arange(4)
    ax.set_xlim(0, 1.22)
    ax.set_yticks(
        y,
        [
            f"{s}   {n} 周"
            for s, n in zip(["确认低估", "确认高估", "平静", "双向信号"], d.weeks)
        ],
    )
    ax.invert_yaxis()
    for offset, key, label, color in [
        (-0.18, "static", "同输入静态", ORANGE),
        (0.18, "full", "完整 T-MAVE", BLUE),
    ]:
        bars = ax.barh(y + offset, d[key], 0.31, color=color, label=label)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
    ax.legend(loc="lower right", frameon=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        "五日方差预测损失  |  QLIKE 越低越好",
        loc="left",
        fontsize=13,
        color=NAVY,
        pad=11,
    )
    write("memory_regimes.png", fig)


def charts():
    d = pd.read_csv(OUT / "state_summary.csv")
    fig, ax = plt.subplots(figsize=(10, 3.0))
    for i, row in d.iterrows():
        val = row.gap * 10000
        col = BLUE if val > 0 else ORANGE
        ax.hlines(i, row.lo * 10000, row.hi * 10000, lw=3, color=col)
        ax.scatter(val, i, c=col, edgecolor="white", s=95, zorder=3)
        ax.text(
            56, i, f"{val:+.2f} bp", va="center", ha="left", color=col, weight="bold"
        )
    ax.set_xlim(-24, 72)
    ax.set_ylim(3.5, -0.55)
    ax.set_xticks([-20, -10, 0, 10, 20, 30, 40, 50])
    ax.axvline(0, color="#8298ac", ls="--", lw=1)
    ax.set_yticks(
        range(4),
        [
            f"{s}   {n} 期"
            for s, n in zip(
                [
                    "低波动 · 方向弱",
                    "低波动 · 方向强",
                    "高波动 · 方向弱",
                    "高波动 · 方向强",
                ],
                d.weeks,
            )
        ],
    )
    ax.set_title(
        "每个持有期的平均净收益差  |  动态组合减滚动基准，单位 bp",
        loc="left",
        color=NAVY,
        pad=12,
        fontsize=12,
    )
    ax.tick_params(axis="y", length=0)
    write("strategy_regimes.png", fig)
    d = pd.read_csv(OUT / "risk.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.05), layout="constrained")
    keys = ["no_filter", "no_state", "no_adapt", "ewma_no_guard"]
    for ax, key, title in zip(
        axes, ["annual_vol", "mdd"], ["年化波动差", "最大回撤深度差"]
    ):
        sub = d[d.metric == key].set_index("control").loc[keys]
        ax.axvline(0, c="#8ea0b4", lw=1, ls="--")
        for i, row in enumerate(sub.itertuples()):
            color = BLUE if row.upper < 0 else ORANGE
            ax.hlines(i, row.lower * 10000, row.upper * 10000, color=color, lw=3)
            ax.scatter(row.gap * 10000, i, c=color, s=65, edgecolor="white", zorder=3)
        ax.set_yticks(range(4), ["月度筛选", "压力状态", "动态分配", "EWMA 相对减仓"])
        ax.set_ylim(3.5, -0.5)
        ax.set_title(title + "（bp）", color=NAVY, fontsize=13)
        ax.tick_params(axis="y", length=0)
    write("risk_modules.png", fig)


def publish(a, b, image):
    OUT.mkdir(exist_ok=True, parents=True)
    report = {}
    manifests = {}
    for system, folder in [("docker", a), ("native", b)]:
        info = json.loads((folder / "manifest.json").read_text())
        manifests[system] = info["artifacts"]
        for name, digest in info["artifacts"].items():
            body = (folder / name).read_bytes().replace(b"\r\n", b"\n")
            assert (
                hashlib.sha256(name.encode() + b"\0" + body + b"\0").hexdigest()
                == digest
            ), name
        frozen = {k: v for k, v in info.items() if k != "artifacts"}
        if report:
            assert report == frozen
        report = frozen
    report["docker_image"] = image
    report["compared"] = {}
    for name in "scores paired risk stress orders ledger decisions state_summary search null random years assets checks drift drop beta regimes".split():
        x, y = [pd.read_csv(p / (name + ".csv")) for p in [a, b]]
        pd.testing.assert_frame_equal(x, y, atol=1e-9, rtol=1e-12)
        delta = (x.select_dtypes("number") - y.select_dtypes("number")).abs()
        report["compared"][name] = dict(rows=len(x), max_delta=float(delta.max().max()))
        if name not in ["orders", "ledger", "decisions", "random", "regimes"]:
            shutil.copyfile(a / (name + ".csv"), OUT / (name + ".csv"))
    events = [
        json.loads(line) for line in (a / "events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["kind"] == "completed"
    report["simulation"] = [e for e in events if e["kind"] in ["random", "null"]]
    report["order_status"] = (
        pd.read_csv(a / "orders.csv").groupby("reason").size().to_dict()
    )
    report["artifacts"] = manifests
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    forecast()
    charts()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("docker", type=Path)
    cli.add_argument("native", type=Path)
    cli.add_argument("image")
    args = cli.parse_args()
    publish(args.docker, args.native, args.image)
