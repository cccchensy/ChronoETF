"""Draw the frozen holdout scores and retain a separate retrospective reference."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from validate_short_memory import ARCHIVES, ENGINE, EVIDENCE, REPORT, intervals, save_json


def historical_reference():
    losses = {}
    for key, (folder, name) in ARCHIVES.items():
        source = pd.read_csv(ENGINE / "results" / folder / "forecast_losses.csv")
        source = source.loc[source.phase.eq("replay") & source.model.eq(name)]
        if "basket" in source:
            source = source.loc[source.basket.eq("original")]
        losses[key] = source.set_index("signal_date").qlike
    pair = pd.DataFrame(losses)
    if len(pair) != 145 or not pair.notna().all().all():
        raise ValueError("Historical pair did not match all 145 archived replay weeks")
    delta = pair.short - pair.joint_static
    save_json(EVIDENCE / "historical_comparison.json",
              {"sample_type": "retrospective_replay", "pairs": len(pair),
               "mean_qlike": pair.mean().to_dict(), "short_lower_loss_pairs": int(delta.lt(0).sum()),
               "intervals": intervals(delta.to_numpy(), 683)})


def draw_holdout():
    scores = pd.read_csv(EVIDENCE / "new_weekly.csv", parse_dates=["execution_date", "label_date"])
    result = json.loads((EVIDENCE / "result.json").read_text(encoding="utf-8"))
    labels = [f"{start:%m-%d} 至 {end:%m-%d}" for start, end in zip(scores.execution_date, scores.label_date)]
    labels.append("三周均值")
    values = [*scores.paired_delta, result["mean_paired_delta"]]
    colors = [("#0072b2" if value < 0 else "#d55e00") for value in values[:-1]] + ["#142d4e"]
    plt.rcParams.update({"font.family": ["SimSun", "DejaVu Serif"], "font.size": 11,
                         "text.color": "#263445", "axes.labelcolor": "#263445"})
    fig, ax = plt.subplots(figsize=(10, 2.65))
    fig.subplots_adjust(left=.18, right=.97, top=.83, bottom=.29)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ef", linewidth=.8)
    ax.axvline(0, color="#687787", linewidth=1)
    bars = ax.barh(labels, values, height=.60, color=colors)
    ax.bar_label(bars, labels=[f"{value:+.4f}" for value in values], padding=5)
    ax.set(xlim=(-.18, .69), title="新增历史留出  |  周度 QLIKE 差", xlabel="短记忆 T-MAVE 减同输入静态模型")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.invert_yaxis()
    fig.text(.18, .05, "负值表示短记忆损失较低。共 20 个交易日、3 个成熟对，95% 区间待样本积累。",
             fontsize=10.5, color="#526174")
    fig.savefig(REPORT / "figures" / "short_forward_qlike.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    historical_reference()
    draw_holdout()
