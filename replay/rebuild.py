"""Download to the selected input directory and log hashes of original response bodies."""

import csv
import datetime
import hashlib
import io
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch
import transfer

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
log = root / "raw.tsv"
lock = threading.Lock()


def record(url, body):
    with lock, log.open("a", encoding="utf8", newline="") as f:
        csv.writer(f, delimiter="\t").writerow(
            [
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
                url,
                len(body),
                hashlib.sha256(body).hexdigest(),
            ]
        )


urlopen = fetch.src.urlopen


def openlog(url, **kw):
    with urlopen(url, **kw) as reply:
        body = reply.read()
    record(url, body)
    return io.BytesIO(body)


get = fetch.requests.get


def getlog(url, **kw):
    r = get(url, **kw)
    if r.ok:
        record(url, r.content)
    return r


fetch.src.urlopen = openlog
fetch.requests.get = getlog
fetch.folder = root
with fetch.ThreadPoolExecutor(2) as pool:
    list(pool.map(fetch.get, fetch.PRIMARY + fetch.TRANSFER))
transfer.download(root / "disjoint")
for folder, manifest in [
    (root, "sources.json"),
    (root / "disjoint", "disjoint_hash.json"),
]:
    actual = fetch.manifest(folder)
    expected = json.loads(Path(manifest).read_text())
    print(len(actual), [x for x in expected if actual.get(x) != expected[x]])
    if actual != expected:
        raise ValueError("Data fingerprints differ; stop and investigate.")
print("PASS 42 inputs")
