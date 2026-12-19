"""Run the archived two readouts through a verified 2026 batch without changing their fit."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import validate_short_memory as locked


def main(batch):
    receipt = json.loads((batch / "batch_receipt.json").read_text())
    end = pd.Timestamp(receipt["as_of"])
    if not locked.LOCKED < end <= pd.Timestamp("2026-12-31"):
        raise ValueError("readout applies to the remaining 2026 weeks only")
    for name, digest in receipt["files_sha256"].items():
        if (
            name.startswith("market/")
            and hashlib.sha256((batch / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError("changed market file")
    market, _, _ = locked.load_market()
    params = locked.verify_lock(market)
    # Only the evaluation horizon is extended. Keep original coefficients and dates.
    locked.UPDATE = end
    pairs, _, _ = locked.score(market, params, batch / "market")
    post = pairs[pairs.sample_type.eq("post_lock_signal")]
    assert len(post) == receipt["forward_mature_weeks"]
    print(post.to_string(index=False))
    post.to_csv(locked.EVIDENCE / f"locked_{end.date()}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    main(parser.parse_args().batch)
