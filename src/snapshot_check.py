"""
Stale-snapshot check: compares each company's snapshot with its previous one.

A snapshot is
  identical      same job IDs and every field equal apart from scraped_date. The feed may have
                 returned cached or stale data, so the snapshot is not trusted: collect.py exits
                 non-zero and trends.py leaves it out (weeks, flows, survival curves).
  unchanged_set  same job IDs, but some record changed (for example a newer updated_at). The feed
                 was live and nothing opened or closed; it is kept and flagged for a human to read.
  ok             at least one job opened or closed.
  baseline       the company's first snapshot.

Writes docs/snapshot_checks.csv (one row per company and snapshot; no description text).

Run:  python src/snapshot_check.py      (rebuilds the table for every snapshot on disk)
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "snapshot_checks.csv"
IGNORE = {"scraped_date"}          # set by the collector on every run, so not evidence of fresh data


def _load(path):
    return {str(j["job_id"]): {k: v for k, v in j.items() if k not in IGNORE}
            for j in json.loads(path.read_text())}


def compare(prev, cur):
    """prev, cur: {job_id: record}. Returns (added, removed, changed_records, status)."""
    added, removed = len(cur.keys() - prev.keys()), len(prev.keys() - cur.keys())
    changed = sum(prev[i] != cur[i] for i in cur.keys() & prev.keys())
    if added or removed:
        status = "ok"
    elif changed:
        status = "unchanged_set"
    else:
        status = "identical"
    return added, removed, changed, status


def audit(companies=None):
    """One row per company and snapshot file, in date order."""
    rows = []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        if companies and d.name not in companies:
            continue
        prev = None
        for f in sorted(d.glob("*.json")):         # skips nvidia/details/*
            cur = _load(f)
            if prev is None:
                a, r, c, s = len(cur), 0, 0, "baseline"
            else:
                a, r, c, s = compare(prev, cur)
            rows.append(dict(company=d.name, snapshot_date=f.stem, jobs=len(cur), added=a, removed=r,
                             changed_records=c, status=s))
            if s != "identical":                    # an identical snapshot adds nothing; compare the next with the last good one
                prev = cur
    return pd.DataFrame(rows)


def stale_snapshots(table=None):
    """{company: set(snapshot_date)} of snapshots flagged identical."""
    t = audit() if table is None else table
    t = t[t.status == "identical"]
    return {c: set(g.snapshot_date) for c, g in t.groupby("company")}


def write(table=None):
    t = audit() if table is None else table
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    return t


if __name__ == "__main__":
    t = write()
    print(t.to_string(index=False))
    flagged = t[t.status.isin(["identical", "unchanged_set"])]
    if len(flagged):
        print("\nFlagged:\n" + flagged.to_string(index=False))
