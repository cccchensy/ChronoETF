"""Run and archive both locked risk evaluations for one closed trading date."""

import argparse
import json
import sys
from datetime import date, datetime, time
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd


REPORT = Path(__file__).resolve().parent
ENGINE = REPORT.parent / "chronoetf"
sys.path.insert(0, str(ENGINE))

from backtest import CODES, TZ_SHANGHAI, load_market
import joint_control_study as primary
import relative_cap_diagnostic as relative


EXCHANGE_SOURCES = (
    "https://www.sse.com.cn/disclosure/dealinstruc/closed/",
    "https://investor.szse.cn/English/services/trading/calendar/index.html",
)
LABELS = {"ewma": "校准 EWMA", "garch_tmave": "GARCH + T-MAVE"}
MEASURES = (("annual_vol", 100), ("max_drawdown_depth", 100), ("sharpe", 1))


def as_of_date(raw, now):
    value = date.fromisoformat(raw)
    if value <= primary.MARKET_CUTOFF.date():
        raise ValueError("截止日须在原行情截止日之后")
    if value > now.date() or (value == now.date() and now.time() < time(15)):
        raise ValueError("截止日须已结束当日场内交易")
    if value.weekday() >= 5:
        raise ValueError("截止日须为共同交易日")
    return value


def prepare_inputs(root, args, cutoff):
    sessions = root / "sessions.csv"
    if args.sessions:
        calendar = pd.read_csv(args.sessions, parse_dates=["date"])["date"]
        calendar = calendar[calendar.gt(primary.MARKET_CUTOFF) & calendar.le(pd.Timestamp(cutoff))]
        sources = []
    elif cutoff.year == 2026:
        dates = pd.bdate_range(primary.MARKET_CUTOFF + pd.Timedelta(days=1), cutoff)
        calendar = pd.Series(dates, name="date")
        sources = list(EXCHANGE_SOURCES)
    else:
        raise ValueError("请提供覆盖截止日的沪深共同交易日历 CSV")
    calendar.to_csv(sessions, index=False)

    announcements = None
    if args.announcements:
        announcements = root / "511880_announcements.json"
        copyfile(args.announcements, announcements)
        receipt = json.loads(announcements.read_text(encoding="utf-8"))
        if date.fromisoformat(receipt["verified_through"]) < cutoff:
            raise ValueError("511880 分红核对日期早于本批次截止日")
    elif cutoff.month == 12 or cutoff.year > 2026:
        raise ValueError("12 月起须提供覆盖截止日的 511880 分红核对凭证")

    market_dir = root / "market"
    market_dir.mkdir()
    symbols = (*CODES, "511880")
    if args.market_dir:
        for code in symbols:
            copyfile(args.market_dir / f"{code}.csv", market_dir / f"{code}.csv")
    elif cutoff <= primary.NOV_END.date():
        source = ENGINE / "results" / "forward-qlike-20261127"
        for code in CODES:
            copyfile(source / f"{code}.csv", market_dir / f"{code}.csv")
        copyfile(ENGINE / "cash_data" / "511880_201231-261127_raw.csv", market_dir / "511880.csv")
    else:
        primary.download_snapshot(market_dir, pd.Timestamp(cutoff))
    return sessions, announcements, market_dir, sources


def formatting(intervals, anchor, key, scale):
    sample = intervals.loc[intervals.anchor.eq(anchor) & intervals.metric.eq(key)]
    if sample.empty:
        return "未生成"
    row = sample.iloc[0]
    return f"{row.difference * scale:+.3f} [{row.lower * scale:+.3f}, {row.upper * scale:+.3f}]"


def write_summary(root, common):
    days, weeks = common["forward_sessions"], common["forward_mature_weeks"]
    report = [
        "# ChronoETF 正式前瞻批次",
        "",
        f"行情截至 {common['as_of']}。锁定后覆盖 **{days} 个共同交易日、{weeks} 个成熟五日预测周**。",
        "",
    ]
    if common["forward_interval_ready"]:
        report.extend([
            "表中为同敞口双控减仅控波及 20 日配对名义 95% 区间。相对减仓为补充对照。",
            "",
            "| 比较 | 方差路径 | 年化波动差（百分点） | 最大回撤差（百分点） | 净夏普差 |",
            "|---|---|---:|---:|---:|",
        ])
        for title, filename in (("主研究", root / "primary" / "intervals.csv"),
                                ("相对减仓", root / "relative_cap" / "intervals.csv")):
            frame = pd.read_csv(filename).query("phase == 'forward' and comparator == 'vol'")
            if title == "主研究":
                frame = frame.query("primary and block_days == 20")
            for anchor, name in LABELS.items():
                metrics = [formatting(frame, anchor, key, scale) for key, scale in MEASURES]
                report.append(f"| {title} | {name} | " + " | ".join(metrics) + " |")
    elif days:
        report.append(f"独立区间待积累。锁定门槛为 {primary.MIN_SESSIONS} 个共同交易日及 {primary.MIN_WEEKS} 个成熟周。")
    else:
        report.append("本批次截止于首个锁定后周信号成交之前。历次回放仍按其原样本属性归档。")
    report.extend([
        "", "[四臂回测](primary/portfolio.csv) · [主检验区间](primary/intervals.csv) · "
        "[相对减仓回测](relative_cap/portfolio.csv) · [补充区间](relative_cap/intervals.csv)", "",
    ])
    (root / "forward_summary.md").write_text("\n".join(report), encoding="utf-8")


def verify_receipts(root, cutoff, before):
    common = json.loads((root / "primary" / "verification.json").read_text(encoding="utf-8"))
    auxiliary = json.loads((root / "relative_cap" / "verification.json").read_text(encoding="utf-8"))
    if common["as_of"] != cutoff or auxiliary["as_of"] != cutoff:
        raise ValueError("两套结果的行情截止日须与本批次一致")
    for field in ("forward_sessions", "forward_mature_weeks", "forward_interval_ready"):
        if common[field] != auxiliary[field]:
            raise ValueError(f"两套结果的正式样本状态不一致：{field}")
    after = (primary.hash_file(primary.EVIDENCE / "forward_lock.json"),
             primary.hash_file(relative.OUTPUT / "forward_lock.json"))
    if before != after or common["forward_lock_sha256"] != before[0] or auxiliary["relative_lock_sha256"] != before[1]:
        raise ValueError("锁定指纹与两套研究归档不一致")
    if auxiliary["primary_archive_sha256"] != primary.hash_file(root / "primary" / "verification.json"):
        raise ValueError("相对减仓须使用本批次的四臂归档")
    observed = common["forward_sessions"] >= primary.MIN_SESSIONS and common["forward_mature_weeks"] >= primary.MIN_WEEKS
    if observed != common["forward_interval_ready"]:
        raise ValueError("正式样本状态与锁定门槛不一致")
    return common


def run(args):
    cutoff = as_of_date(args.as_of, datetime.now(TZ_SHANGHAI))
    market, _, hashes = load_market()
    primary_lock = primary.EVIDENCE / "forward_lock.json"
    relative_lock = relative.OUTPUT / "forward_lock.json"
    locked = json.loads(primary_lock.read_text(encoding="utf-8"))
    if locked["fingerprints"] != primary.lock_fingerprint(hashes):
        raise ValueError("正式研究的代码或底层行情与锁定记录不一致")
    before = (primary.hash_file(primary_lock), primary.hash_file(relative_lock))
    output = (args.output or ENGINE / "results" / "joint-forward" / cutoff.isoformat()).resolve()
    if output.exists():
        raise FileExistsError(f"本批次已有归档，请用不同输出目录重算：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".chronoetf-intake-", dir=output.parent) as temporary:
        root = Path(temporary) / "batch"
        root.mkdir()
        sessions, announcements, market_dir, sources = prepare_inputs(root, args, cutoff)
        settings = SimpleNamespace(as_of=cutoff.isoformat(), market_dir=market_dir, sessions=sessions,
                                   announcements=announcements, download=False, output=root / "primary")
        prices, _, cash = primary.update_market(market, settings)
        primary.cash_data(prices.close.index, cash, announcements)
        pd.testing.assert_index_equal(prices.close.index[prices.close.index > primary.MARKET_CUTOFF],
                                      pd.DatetimeIndex(pd.read_csv(sessions, parse_dates=["date"])["date"]),
                                      check_names=False)
        primary.run(settings)
        settings.archive = settings.output
        settings.output = root / "relative_cap"
        relative.run(settings)
        common = verify_receipts(root, cutoff.isoformat(), before)
        write_summary(root, common)
        files = {path.relative_to(root).as_posix(): primary.hash_file(path)
                 for path in sorted(root.rglob("*")) if path.is_file()}
        receipt = {
            "as_of": cutoff.isoformat(), "exchange_calendar_sources": sources,
            "forward_sessions": common["forward_sessions"], "forward_mature_weeks": common["forward_mature_weeks"],
            "forward_interval_ready": common["forward_interval_ready"], "primary_lock_sha256": before[0],
            "relative_lock_sha256": before[1], "files_sha256": files,
        }
        (root / "batch_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        root.rename(output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--announcements", type=Path)
    parser.add_argument("--market-dir", type=Path)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
