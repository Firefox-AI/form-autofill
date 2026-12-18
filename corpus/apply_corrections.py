"""Fold post-hoc label corrections back into the canonical shards.

Several fixes (oof_tiebreak -> apply_oof_fixes.py, apply_corrections.py) were
made by editing the PROCESSED training-*.txt and were never propagated to the
source HTML's data-moz-autofill-type. A shard built from the source therefore
carries the pre-correction label and would silently revert a human tie-break.

This reads a reference training file, compares its label id -- column 2, which
is the only label dotraining reads -- against what the shard produces, and
writes the reference's label into the shard where they disagree.

Every override is written to a CSV so the same fixes can later be back-applied
to the source HTML (as data_tools/back_apply_de_fixes.py already did for the
German pool), after which this step becomes a no-op.

Usage:
  .venv/bin/python -m corpus.apply_corrections --reference training-world-ja2.txt \
      --shards corpus/data/*.parquet --report data/label_corrections_applied.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from corpus.materialize import rows_for                 # noqa: E402
from corpus.parity import FT                            # noqa: E402
from corpus.schema import SCHEMA                        # noqa: E402

ID2LABEL = {v: k for k, v in FT.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--report", default="data/label_corrections_applied.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    ref = collections.defaultdict(list)
    for line in open(a.reference, encoding="utf-8"):
        src, _name, lid, ml = line.rstrip("\n").split(",", 3)
        ref[src].append((int(lid), ml))

    shards = [s for pat in a.shards for s in sorted(glob.glob(pat))] or a.shards
    fixes, touched = [], 0
    for shard in shards:
        recs = pq.read_table(shard).to_pylist()
        changed = False
        for rec in recs:
            want = ref.get(rec["src_name"])
            if not want:
                continue
            got = list(rows_for(rec,
                                phonetic_detect=rec["pool"] == "mined_ja",
                                phonetic_other=rec["pool"] == "mined_ja"))
            if len(got) != len(want):
                continue                      # row-count drift is not a label fix
            # row i of the materialised output corresponds to the i-th field
            # that emits; walk them together.
            emitting = [f for f in rec["fields"] if f["label_adjusted"] is not None]
            for f, line, (want_id, want_ml) in zip(emitting, got, want):
                _s, _n, lid, ml = line.split(",", 3)
                if ml != want_ml or int(lid) == want_id:
                    continue
                old = ID2LABEL.get(int(lid), "?")
                new = ID2LABEL.get(want_id, "?")
                fixes.append({"src_name": rec["src_name"], "pool": rec["pool"],
                              "field_index": f["index"], "from": old, "to": new})
                f["label_adjusted"] = "" if new == "other" else new
                changed = True
                touched += 1
        if changed and not a.dry_run:
            pq.write_table(pa.Table.from_pylist(recs, schema=SCHEMA), shard,
                           compression="zstd", compression_level=9)
            print(f"  updated {shard}")

    by_pool = collections.Counter(f["pool"] for f in fixes)
    print(f"label corrections applied: {touched}  {dict(by_pool) or '{}'}")
    if fixes and not a.dry_run:
        os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
        with open(a.report, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["src_name", "pool", "field_index",
                                               "from", "to"])
            w.writeheader()
            w.writerows(fixes)
        print(f"wrote {a.report}")


if __name__ == "__main__":
    main()
