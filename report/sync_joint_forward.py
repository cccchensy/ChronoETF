"""Update the two report sections from a verified dated forward batch."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
import pandas as pd

import plot_joint_controls as plots
from advance_joint_forward import LABELS, MEASURES, formatting, primary, relative, verify_receipts


REPORT = Path(__file__).resolve().parent
BEGIN = "<!-- joint-forward:begin -->"
END = "<!-- joint-forward:end -->"
FILES = ("ChronoETF.md", "ChronoETF_技术手册.md")
GAP = 2e-6


def read_batch(batch):
    receipt = json.loads((batch / "batch_receipt.json").read_text(encoding="utf-8"))
    for name, digest in receipt["files_sha256"].items():
        relative_path = Path(name)
        path = (batch / relative_path).resolve()
        if not path.is_relative_to(batch) or not path.is_file() or primary.hash_file(path) != digest:
            raise ValueError(f"批次文件未通过指纹核对：{name}")
    for required in ("primary/verification.json", "primary/portfolio.csv", "primary/matched_daily_returns.csv",
                     "primary/intervals.csv", "relative_cap/verification.json", "relative_cap/portfolio.csv",
                     "relative_cap/intervals.csv"):
        if required not in receipt["files_sha256"]:
            raise ValueError(f"批次回执缺少 {required}")
    locks = (receipt["primary_lock_sha256"], receipt["relative_lock_sha256"])
    result = verify_receipts(batch, receipt["as_of"], locks)
    registered_relative = json.loads((relative.OUTPUT / "forward_lock.json").read_text(encoding="utf-8"))
    if registered_relative["fingerprints"]["registered_forward_sha256"] != locks[0]:
        raise ValueError("补充臂与原四臂的锁定回执不一致")
    fields = ("forward_sessions", "forward_mature_weeks", "forward_interval_ready")
    if any(receipt[key] != result[key] for key in fields):
        raise ValueError("批次回执的样本计数与原四臂不一致")
    return result


def points(data, anchor, arm, is_relative):
    pair = data.loc[data.anchor.eq(anchor) & data.arm.isin((arm, "vol"))].set_index("arm")
    if len(pair) != 2 or not pair.index.is_unique:
        raise ValueError(f"{anchor} 的前瞻配对不唯一")
    if abs(pair.average_equity_gold.diff().iloc[1]) >= GAP:
        return ("配平不足",) * 3
    metrics = ("vol", "drawdown_depth", "sharpe") if is_relative else ("annual_vol", "max_drawdown", "sharpe")
    values = pair.loc[arm, list(metrics)].astype(float) - pair.loc["vol", list(metrics)].astype(float)
    scale = (100, 100 if is_relative else -100, 1)
    return tuple(f"{x * k:+.3f}" if np.isfinite(x) else "—" for x, k in zip(values, scale))


def table(batch, ready):
    rows = [
        "| 比较 | 方差路径 | Δ年化波动（百分点） | Δ最大回撤深度（百分点） | Δ净夏普 |",
        "|---|---|---:|---:|---:|",
    ]
    for label, folder, arm in (("持续下跌保护", "primary", "combined"), ("相对减仓", "relative_cap", "relative")):
        is_relative = folder == "relative_cap"
        directory = batch / folder
        if ready:
            data = pd.read_csv(directory / "intervals.csv").query("phase == 'forward' and comparator == 'vol'")
            if not is_relative:
                data = data.query("primary and block_days == 20")
        else:
            data = pd.read_csv(directory / "portfolio.csv").query(
                "phase == 'forward' and lane == 'matched' and basket_bps == 5")
            if not is_relative:
                data = data.query("candidate == 'trend'")
        for anchor, name in LABELS.items():
            stats = ([formatting(data, anchor, key, scale) for key, scale in MEASURES]
                     if ready else points(data, anchor, arm, is_relative))
            rows.append("| " + " | ".join((label, name, *stats)) + " |")
    return rows


def blocks(batch, result, report_dir):
    days = result["forward_sessions"]
    weeks = result["forward_mature_weeks"]
    ready = result["forward_interval_ready"]
    receipt_path = quote(Path(os.path.relpath(batch / "batch_receipt.json", report_dir)).as_posix())
    receipt_link = f"[批次回执]({receipt_path})"
    common = f"行情截至 **{result['as_of']}**。11 月 29 日锁定后累计 **{days} 个交易日、{weeks} 个成熟五日预测周**。"
    status = "已达到锁定样本门槛。" if ready else "独立配对区间待累计至少 126 个共同交易日和 25 个成熟周。"
    main = [common + status + f" [最新前瞻证据](ChronoETF_技术手册.md#s19-forward) · {receipt_link}"]
    manual = [common + status + f" {receipt_link}"]
    if days:
        manual.extend(["", "表中为同敞口双控减仅控波。"
                       + ("方括号为 20 日配对名义 95% 区间。" if ready else "目前只列描述性点估计。"),
                       "", *table(batch, ready), "",
                       "![正式前瞻的同敞口回撤路径](figures/joint_control_forward_drawdown.png)"])
        if ready:
            manual.extend(["", "![原四臂的正式前瞻配对区间](figures/joint_control_forward_intervals.png)",
                           "", "![相对减仓的正式前瞻配对区间](figures/joint_control_forward_relative.png)"])
    return main, manual


def replace_block(path, text, as_of):
    source = path.read_bytes().decode("utf-8")
    if source.count(BEGIN) != 1 or source.count(END) != 1:
        raise ValueError(f"{path.name} 缺少唯一的前瞻结果区域")
    before, _, rest = source.partition(BEGIN)
    prior, _, after = rest.partition(END)
    old = re.search(r"<!-- as-of: (\d{4}-\d{2}-\d{2}) -->", prior)
    if old and as_of < old[1]:
        raise ValueError(f"批次早于 {path.name} 已公开的报告日期")
    newline = "\r\n" if prior.startswith("\r\n") else "\n"
    content = newline.join(("", f"<!-- as-of: {as_of} -->", "", *text, "", ""))
    return (before + BEGIN + content + END + after).encode("utf-8")


def sync(batch, report_dir=REPORT):
    batch, report_dir = batch.resolve(), report_dir.resolve()
    result = read_batch(batch)
    destinations = [report_dir / name for name in FILES]
    replacements = [replace_block(path, text, result["as_of"])
                    for path, text in zip(destinations, blocks(batch, result, report_dir))]
    with TemporaryDirectory(prefix=".chronoetf-report-", dir=report_dir) as name:
        staging = Path(name)
        if result["forward_sessions"]:
            with plots.plt.rc_context(plots.STYLE):
                plots.holdout(batch / "primary", output=staging / "joint_control_forward_drawdown.png")
                if result["forward_interval_ready"]:
                    plots.comparison(batch / "primary", output=staging / "joint_control_forward_intervals.png")
                    plots.comparison(batch / "relative_cap", relative=True,
                                     output=staging / "joint_control_forward_relative.png")
        figures = report_dir / "figures"
        for image in staging.glob("*.png"):
            figures.mkdir(exist_ok=True)
            image.replace(figures / image.name)
        for path, data in zip(destinations, replacements):
            if data != path.read_bytes():
                ready = staging / path.name
                ready.write_bytes(data)
                ready.replace(path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    report = sync(args.batch)
    print(f"{report['as_of']}：{report['forward_sessions']} 个交易日，{report['forward_mature_weeks']} 个成熟周")
