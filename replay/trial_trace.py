"""Actual rolling candidates, outcomes and provenance. Missing legacy history stays missing."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(paths):
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.as_posix()):
        h.update(path.name.encode() + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def fingerprints():
    return dict(
        code_sha=sha(
            [*Path(".").glob("*.py"), Path("Dockerfile"), Path("requirements.txt")]
        ),
        data_sha=sha([Path("sources.json"), Path("disjoint_hash.json")]),
        config_sha=sha(
            [
                Path("protocol.json"),
                Path("archive/screen.csv"),
                Path("archive/screen2.csv"),
            ]
        ),
    )


def trace(m, out):
    fingerprints_cache = fingerprints()
    mat = []
    # Use realized validation paths from the selector, including its EWMA reference.
    for month, fold, key, l, h, r in m.validation_paths:
        mat.append(
            pd.DataFrame(dict(month=month, fold=fold, model=key, date=m.d[l:h], ret=r))
        )
    panel = pd.concat(mat).pivot(
        index=["month", "fold", "date"], columns="model", values="ret"
    )
    assert panel.shape[1] == 21 and not panel.isna().any().any()
    panel.to_csv(
        out / "validation_returns.csv.gz", compression={"method": "gzip", "mtime": 0}
    )
    rows = []
    for mo, group in m.validation.groupby("month"):
        month = pd.Period(mo)
        winner = m.picks.set_index("month").loc[mo, "pick"]
        assert (group.maturity < group.decision).all()
        values = group.assign(score=group.net - group.dd).pivot(
            index="model", columns="fold", values="score"
        )
        gaps = values - values.loc["ewma"]
        for key, folds in group.groupby("model"):
            gap = gaps.loc[key].mean()
            se = gaps.loc[key].std() / 2
            assert len(folds) == 4
            reason = (
                "selected"
                if winner == key
                else ("below_hurdle" if key != "ewma" and gap <= se else "lower_score")
            )
            rows.append(
                dict(
                    trial_id=mo + "/" + key,
                    parent_id="rolling/" + mo,
                    family_id=key.split("_")[0],
                    **fingerprints_cache,
                    params=key,
                    train_start=month - 24,
                    train_end=month - 1,
                    valid_from=month - 12,
                    valid_to=month - 1,
                    max_label=folds.maturity.max() if key == "ewma" else "price_only",
                    seed="deterministic",
                    started_utc=folds.started_utc.min(),
                    finished_utc=folds.finished_utc.max(),
                    score=values.loc[key].mean(),
                    gap=gap,
                    se=se,
                    reason=reason,
                    selected=key == winner,
                    chosen=mo + "/" + winner,
                )
            )
    frame = pd.DataFrame(rows)
    assert frame.selected.sum() == 36 and len(frame) == 756
    frame.to_csv(out / "selection_log.csv", index=False)


def audit(out, kind, **fields):
    with (out / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(
            json.dumps(
                dict(time=now(), kind=kind, **fields), ensure_ascii=False, default=str
            )
            + "\n"
        )


def finish(out):
    files = {
        p.name: sha([p])
        for p in sorted(out.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    (out / "manifest.json").write_text(
        json.dumps(dict(**fingerprints(), artifacts=files), indent=2)
    )
