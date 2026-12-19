"""Inventory local archives without inferring missing selection history."""

from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def main():
    rows = []
    for run, g in pd.read_csv(ROOT / "replay/archive/history.csv").groupby("archive"):
        folder = ROOT / "chronoetf/results" / run
        file = folder / "portfolio_metrics.csv"
        if not file.exists():
            raise FileNotFoundError(f"original local archive required: {run}")
        f = pd.read_csv(file)
        run_meta = folder / "manifest.json"
        if not run_meta.exists():
            run_meta = folder / "evidence.json"
        meta = (
            json.loads(run_meta.read_text(encoding="utf8")) if run_meta.exists() else {}
        )
        inputs = {k: v for k, v in meta.items() if k.startswith("input_hash")}
        for name in g.historical_configuration:
            sub = f.loc[f.strategy.eq(name)].copy()
            assert len(sub)
            rows.append(
                dict(
                    archive=run,
                    strategy=name,
                    result_rows=len(sub),
                    metrics_sha256=digest(file),
                    strategy_rows_sha256=hashlib.sha256(
                        sub.to_csv(
                            index=False, lineterminator="\n", float_format="%.12g"
                        ).encode()
                    ).hexdigest(),
                    metadata_sha256=digest(run_meta),
                    input_inventory=bool(inputs),
                    protocol_sha256=meta.get("protocol_sha256", ""),
                    parent_and_selection="unknown",
                )
            )
    result = pd.DataFrame(rows)
    print(len(result), result.archive.nunique(), result.input_inventory.sum())
    result.to_csv(ROOT / "report/evidence/replay/archive_index.csv", index=False)


if __name__ == "__main__":
    main()
