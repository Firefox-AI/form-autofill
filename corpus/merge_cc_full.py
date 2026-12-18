"""Fold the 725 missing CommonCrawl forms into the commoncrawl shard.

The original CC ingest was gated on v1.0.0's form list, so the shard holds only
the 3,373 file-backed CC forms that `training-world-ja2.txt` happened to use.
The other 725 files in data/common_crawl are:

  * 165 -- the validation split (validation-weakmulti3hint.txt)
  * 560 -- CC forms that WERE in v0.3.4's training set and were dropped from
           v1.0.0 by the per-language cap

Without them the corpus reproduces v1.0.0 but not v0.3.4, and the held-out
validation split exists nowhere but the git repo.

LABEL SOURCE. For this pool `label_raw` is deliberately empty and
`label_adjusted` comes from column 2 of the reference training rows, NOT from
the HTML's `data-moz-autofill-type`. The attribute holds the raw weak label
("loginname"), which is not a field type; the authoritative label is the one
that was actually trained on, and for 390 forms the two disagree. Verified:
the 3,373 shipped records match reference column 2 exactly, 3373/3373.

Sources are tried in PRIORITY order, which deliberately prefers post-cleanup
files -- `training-ende-precleanup.txt` also covers 381 of these forms but
predates the label corrections, and 59 forms disagree between the two.

Usage:
  PYTHONPATH=. .venv/bin/python -m corpus.merge_cc_full \
      --full /tmp/ccfix/cc_full.parquet --shard corpus/data/commoncrawl.parquet \
      --out /tmp/ccfix/commoncrawl.new.parquet
"""
from __future__ import annotations

import argparse
import ast
import collections
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

PRIORITY = [
    "training-world-ja2.txt",           # v1.0.0 -- authoritative, latest corrections
    "training-weakmulti3hint.txt",      # v0.3.4 training, post-cleanup
    "training-endemulti.txt",
    "training-ende.txt",
    "validation-weakmulti3hint.txt",    # the held-out validation split
]
VAL_SOURCE = "validation-weakmulti3hint.txt"

_src = open(os.path.join(ROOT, "dotraining.py"), encoding="utf-8").read()
FT = ast.literal_eval(re.search(r"fieldTypesDict\s*=\s*(\{.*?\n\})", _src, re.S).group(1))
ID2LABEL = {v: k for k, v in FT.items()}


def _norm(label: str) -> str:
    """`other`/`--NONE--` are stored as "" -- emit a row, as a negative."""
    return "" if label in ("other", "--NONE--", None) else label


def ref_labels(path):
    d = collections.defaultdict(list)
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return d
    for line in open(full, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split(",", 3)
        if len(f) >= 3 and f[0].startswith("CC_"):
            try:
                d[f[0]].append(int(f[2]))
            except ValueError:
                pass
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", required=True, help="re-ingest of ALL of data/common_crawl")
    ap.add_argument("--shard", required=True, help="current commoncrawl.parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    table = pq.read_table(a.shard)
    schema = table.schema
    cur = table.to_pylist()
    full = {r["src_name"]: r for r in pq.read_table(a.full).to_pylist()}

    cur_file = {r["src_name"]: r for r in cur if r["row_style"] == "html_file"}
    cur_weak = [r for r in cur if r["row_style"] == "cc_weak"]
    print(f"current shard : {len(cur_file)} html_file + {len(cur_weak)} cc_weak")
    print(f"full re-ingest: {len(full)} html_file")

    srcs = {p: ref_labels(p) for p in PRIORITY}

    def relabel(rec):
        """Return rec with reference labels applied, or None if unrecoverable."""
        n, nf = rec["src_name"], len(rec["fields"])
        for p in PRIORITY:
            ids = srcs[p].get(n)
            if ids is not None and len(ids) == nf:
                out = dict(rec)
                out["fields"] = [dict(f, label_raw="",
                                      label_adjusted=_norm(ID2LABEL[i]))
                                 for f, i in zip(rec["fields"], ids)]
                return out, p
        return None, None

    # Drift gate: the 3,373 already-published records must come back identical
    # once the same transformation is applied. If not, this merge would change
    # data that is already in the published dataset.
    drift = []
    for n, old in cur_file.items():
        new, _ = relabel(full[n])
        if new is None:
            drift.append((n, "unrecoverable"))
        elif new["fields"] != old["fields"] or new["form_html"] != old["form_html"]:
            drift.append((n, "fields" if new["fields"] != old["fields"] else "form_html"))
    if drift:
        raise SystemExit(
            f"ABORT: {len(drift)} already-published record(s) would change, e.g. {drift[:5]}.\n"
            "  The shard would no longer match the published dataset.")
    print(f"drift gate    : {len(cur_file)}/{len(cur_file)} shipped records reproduce identically  OK")

    val = set(ref_labels(VAL_SOURCE))
    added, used, n_hold, failed = [], collections.Counter(), 0, []
    for n, rec in full.items():
        if n in cur_file:
            continue
        new, p = relabel(rec)
        if new is None:
            failed.append(n)
            continue
        if n in val:
            new["split_hint"] = "holdout"
            n_hold += 1
        used[p] += 1
        added.append(new)
    if failed:
        raise SystemExit(f"ABORT: {len(failed)} form(s) have no reference with a matching "
                         f"field count, e.g. {failed[:5]}")

    print(f"added         : {len(added)} forms")
    for p, c in used.most_common():
        print(f"                  {c:4d} labeled from {p}")
    print(f"holdout marked: {n_hold} validation forms (split_hint=holdout)")

    kept = [relabel(full[n])[0] for n in sorted(cur_file)]
    rows = kept + sorted(added, key=lambda r: r["src_name"]) + cur_weak
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), a.out, compression="zstd")
    print(f"\nwrote {a.out}: {len(rows)} forms "
          f"({len(rows) - len(cur_weak)} html_file + {len(cur_weak)} cc_weak)")


if __name__ == "__main__":
    main()
