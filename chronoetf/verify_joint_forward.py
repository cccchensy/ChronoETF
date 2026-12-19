"""Rehearse the two forward-analysis runners with dated history in temporary archives."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import joint_control_study as study
import joint_signals as signals
import relative_cap_diagnostic as relative
from backtest import CODES, load_market


REHEARSAL_LOCK = pd.Timestamp("2025-12-14")
REHEARSAL_YEAR = 2025


def cash_distribution_in_window(archive, start, end):
    return any(start <= pd.Timestamp(event["ex"]) <= pd.Timestamp(event["paid"]) <= end
               for event in archive["cash"]["announcements"])


def verify_market_intake(folder, market, as_of):
    prices = study.ROOT / "results" / "forward-qlike-20261127"
    snapshot = folder / "snapshot"
    snapshot.mkdir()
    for code in CODES:
        copyfile(prices / f"{code}.csv", snapshot / f"{code}.csv")
    copyfile(study.ROOT / "cash_data" / "511880_201231-261127_raw.csv", snapshot / "511880.csv")

    usual = SimpleNamespace(as_of=as_of, market_dir=None, sessions=None)
    known, _, _ = study.update_market(market, usual)
    calendar = folder / "sessions.csv"
    new_dates = known.close.index[known.close.index > study.MARKET_CUTOFF]
    pd.Series(new_dates, name="date").to_csv(calendar, index=False)
    external = SimpleNamespace(as_of=as_of, market_dir=snapshot, sessions=calendar)
    with patch.object(study, "NOV_END", study.MARKET_CUTOFF):
        loaded, source, cash_file = study.update_market(market, external)
        for field in ("opening", "close", "volume"):
            pd.testing.assert_frame_equal(getattr(known, field), getattr(loaded, field))
        expected, _ = study.cash_data(known.close.index, None, None)
        joined, _ = study.cash_data(loaded.close.index, cash_file, None)
        pd.testing.assert_frame_equal(expected, joined, check_freq=False)
        pd.Series(new_dates.delete(2), name="date").to_csv(folder / "gap.csv", index=False)
        external.sessions = folder / "gap.csv"
        try:
            study.update_market(market, external)
        except ValueError as exc:
            if "Missing dates or invalid quote data" not in str(exc):
                raise
        else:
            raise AssertionError("The external archive accepted a missing exchange session")
    return {"observed_market_days": len(new_dates), "risky_symbols_verified": len(source),
            "cash_same_as_cached_archive": True, "calendar_gap_rejected": True}


def verify_runners(folder, as_of):
    registry = folder / "study"
    registry.mkdir()
    for filename in ("PROTOCOL.md", "RELATIVE_CAP_DIAGNOSTIC.md"):
        copyfile(study.EVIDENCE / filename, registry / filename)
    extra = registry / "relative_cap"
    args = SimpleNamespace(as_of=as_of, output=registry, market_dir=None, sessions=None,
                           announcements=None, download=False)
    relative_args = SimpleNamespace(**vars(args))
    relative_args.archive, relative_args.output = registry, extra

    # The original data and engine are reused. Only the rehearsal clock and output folder are isolated.
    with (patch.object(study, "LOCK", REHEARSAL_LOCK),
          patch.object(study, "EVIDENCE", registry),
          patch.object(signals, "FREEZE_YEAR", REHEARSAL_YEAR),
          patch.object(relative, "LOCK", REHEARSAL_LOCK),
          patch.object(relative, "EVIDENCE", registry),
          patch.object(relative, "OUTPUT", extra),
          patch.object(signals, "forecast", wraps=signals.forecast) as submissions,
          redirect_stdout(StringIO())):
        study.run(args)
        relative.run(relative_args)
        assert len(submissions.call_args_list) == 4
        for inputs in submissions.call_args_list:
            assert inputs.args[0].execution_date.dt.year.max() == REHEARSAL_YEAR

    primary = json.loads((registry / "verification.json").read_text(encoding="utf-8"))
    auxiliary = json.loads((extra / "verification.json").read_text(encoding="utf-8"))
    assert primary["forward_interval_ready"] and auxiliary["forward_interval_ready"]
    assert primary["forward_sessions"] == auxiliary["forward_sessions"] >= study.MIN_SESSIONS
    assert primary["forward_mature_weeks"] == auxiliary["forward_mature_weeks"] >= study.MIN_WEEKS
    section = primary["phases"]["forward"]
    start, end = pd.Timestamp(section["start"]), pd.Timestamp(section["end"])
    assert start > REHEARSAL_LOCK and cash_distribution_in_window(primary, start, end)
    primary_intervals = pd.read_csv(registry / "intervals.csv")
    required = primary_intervals.query("phase == 'forward' and primary")
    assert required.groupby("block_days").size().to_dict() == {10: 6, 20: 6, 40: 6}
    assert required[["difference", "lower", "upper", "p_holm"]].notna().all().all()
    assert len(pd.read_csv(extra / "intervals.csv").query("phase == 'forward'")) == 20
    main = pd.read_csv(registry / "portfolio.csv").query("phase == 'forward' and lane == 'matched' and basket_bps == 5")
    assert len(main) == 2 * len(signals.NAMES) * len(study.ARMS)
    match = main.groupby(["anchor", "candidate"]).average_equity_gold.agg(lambda v: v.max() - v.min())
    np.testing.assert_array_less(match.to_numpy(), 2e-6)
    daily = pd.read_csv(registry / "matched_daily_returns.csv", index_col=0, parse_dates=True)
    calibration = pd.read_csv(registry / "calibration.csv")
    paths = {tuple(name.split("/")): daily[name].dropna() for name in daily if name.startswith("history/")}
    for phase in ("history", "forward"):
        for name in daily.columns:
            if name.startswith(f"{phase}/"):
                assert len(daily[name].dropna()) == primary["phases"][phase]["sessions"]
    scenarios = {"history": daily["history/matched/ewma/trend/vol"].dropna().index,
                 "forward": daily["forward/matched/ewma/trend/vol"].dropna().index}
    below_gate = study.intervals(paths, calibration, scenarios, primary=False)
    assert below_gate.phase.eq("history").all()
    return {"rehearsal_start": str(start.date()), "rehearsal_end": str(end.date()),
            "historical_sessions_used": int(primary["forward_sessions"]),
            "historical_mature_weeks_used": int(primary["forward_mature_weeks"]),
            "forward_path_count": len(main), "primary_interval_count": len(required),
            "supplementary_interval_count": 20, "unmet_gate_suppressed_interval": True,
            "included_cash_dividend_cycle": True, "model_training_ended_by_year": REHEARSAL_YEAR}


def main():
    primary_lock = study.EVIDENCE / "forward_lock.json"
    relative_lock = relative.OUTPUT / "forward_lock.json"
    current = json.loads((study.EVIDENCE / "verification.json").read_text(encoding="utf-8"))
    original_fingerprints = {p.name: study.hash_file(p) for p in (primary_lock,)}
    original_fingerprints["relative"] = study.hash_file(relative_lock)
    market, _, hashes = load_market()
    registered = json.loads(primary_lock.read_text(encoding="utf-8"))
    assert registered["fingerprints"] == study.lock_fingerprint(hashes)
    as_of = str(study.NOV_END.date())
    with TemporaryDirectory(prefix="chronoetf-forward-rehearsal-") as dirname:
        folder = Path(dirname)
        data = verify_market_intake(folder, market, as_of)
        result = verify_runners(folder, as_of)
    assert study.hash_file(primary_lock) == original_fingerprints["forward_lock.json"]
    assert study.hash_file(relative_lock) == original_fingerprints["relative"]
    receipt = {"purpose": "historical_engineering_rehearsal", "counts_toward_independent_sample": False,
               "verified_with_archive_as_of": as_of, "official_forward_sessions": current["forward_sessions"],
               "official_mature_weeks": current["forward_mature_weeks"],
               "market_intake": data, "rehearsal": result,
               "study_lock_sha256": original_fingerprints["forward_lock.json"],
               "relative_lock_sha256": original_fingerprints["relative"]}
    path = study.EVIDENCE / "forward_rehearsal.json"
    path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
