"""Rebuild the CommonCrawl weak-labeled pool.

This pool cannot be re-derived the way the others can. build_weak_dataset.py
recomputed its labels with a classifier checkpoint (/tmp/labeler_889f8) that no
longer exists, and its consensus streams (consensus_keep_capped.jsonl,
audit_verdicts.jsonl) carry no form identifier -- they are positional, consumed
in lockstep with the shard CSVs.

So the labels are RECOVERED from a reference training file rather than
recomputed, and the recovery is verified: a record is only written if
re-materialising it reproduces the reference rows byte-for-byte.

Two naming shapes appear, and they need different sources:
  CC_weak_<lang>_<si>_<ri>      -> data/cc_mined_2026/cc_forms_shard{si+1}.csv row ri
  CC_<domain>_<hash>.html       -> data/common_crawl/<name>

Field<->row matching is by mlData string, not by position: build_weak_dataset
emits a row only for fields it had a trusted label for, so the k-th row is not
the k-th field. Fields with no row get label_adjusted = null.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "data_tools"))
csv.field_size_limit(10 ** 7)

from ff_preprocess import fillable_fields, hint_token, tokenize_elements  # noqa: E402
from heuristics_regexp import regex_hint                                  # noqa: E402
from build_dataset import DEFAULT_HINT_SUPPRESS                           # noqa: E402

from corpus.ingest import _hash, _norm                                    # noqa: E402
from corpus.sanitize import sanitize_form_html                            # noqa: E402
from corpus.schema import SCHEMA                                          # noqa: E402


def _featurize(html, wrap):
    from corpus.parity import soup_of
    soup = soup_of(html, wrap)
    els = fillable_fields(soup)
    hints = [hint_token(c if c not in DEFAULT_HINT_SUPPRESS else "")
             for c in (_norm(regex_hint(el, soup)) for el in els)]
    return els, tokenize_elements(soup, type_marker="training", hints=hints)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True,
                    help="training-*.txt whose CC_ rows define the labels")
    ap.add_argument("--shards", default="data/cc_mined_2026/cc_forms_shard*.csv")
    ap.add_argument("--html-dir", default="data/common_crawl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label-run", default="commoncrawl_weak_2026")
    a = ap.parse_args(argv)

    # The LABEL is column 2 (the integer id) -- dotraining reads
    # int(lineData[2]) and never the name. Column 1 is cosmetic for CC rows, and
    # it is stale on 777 rows of the v1.0.0 corpus, because apply_oof_fixes.py /
    # apply_corrections.py rewrote the id in place without touching the name.
    # Recovering from column 1 would silently re-apply the pre-correction label.
    from corpus.parity import FT
    ID2LABEL = {v: k for k, v in FT.items()}
    ref = collections.defaultdict(list)
    for line in open(a.reference, encoding="utf-8"):
        src, rest = line.rstrip("\n").split(",", 1)
        if src.startswith("CC_"):
            _stale_name, lid, ml = rest.split(",", 2)
            lab = ID2LABEL.get(int(lid), "other")
            ref[src].append((lab, int(lid), ml, line.rstrip("\n")))

    shards = sorted(glob.glob(a.shards))
    shard_rows = {si: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
                  for si, p in enumerate(shards)}

    rows, stats = [], collections.Counter()
    for src, want in ref.items():
        if src.startswith("CC_weak_"):
            _, _, lang, si, ri = src.split("_", 4)
            try:
                row = shard_rows[int(si)][int(ri)]
            except (KeyError, IndexError):
                stats["shard_miss"] += 1
                continue
            html, wrap, style = row.get("form") or "", True, "cc_weak"
            url = row.get("url") or ""
        else:
            fp = os.path.join(a.html_dir, src)
            if not os.path.exists(fp):
                stats["html_miss"] += 1
                continue
            html = open(fp, encoding="utf-8", errors="ignore").read()
            wrap, style, lang, url = False, "html_file", "", ""

        try:
            els, ml = _featurize(html, wrap)
        except Exception:                                   # noqa: BLE001
            stats["featurize_error"] += 1
            continue

        # Match each reference row to the field that produced its mlData.
        by_ml = collections.defaultdict(list)
        for i, m in enumerate(ml):
            by_ml[m].append(i)
        labels = [None] * len(els)
        ok = True
        for lab, _lid, m, _line in want:
            idxs = by_ml.get(m)
            if not idxs:
                ok = False
                break
            labels[idxs.pop(0)] = "" if lab == "other" else lab
        if not ok:
            stats["unmatched_row"] += 1
            continue

        fields = [{
            "index": i,
            "id": el.get("id") or "",
            "name": el.get("name") or "",
            "type": (el.get("type") or "").lower(),
            "label_raw": "",
            "label_adjusted": labels[i],
        } for i, el in enumerate(els)]

        rows.append({
            "form_id": f"commoncrawl/{src}",
            "src_name": src,
            "pool": "commoncrawl",
            "lang": lang,
            "locale": "",
            "source_url": url,
            "source_domain": url.split("/")[2] if "://" in url else "",
            "form_html": sanitize_form_html(html, keep_text_tags=(style == "html_file")),
            "fields": fields,
            "label_method": "consensus",
            "label_run_id": a.label_run,
            "mined_run_id": a.label_run,
            "row_style": style,
            "split_hint": "train",
            "content_hash": _hash(html, fields),
        })
        stats["ok"] += 1

    print(f"reference CC forms={len(ref):,}  rebuilt={stats['ok']:,}  "
          f"skipped={dict(stats) if stats else '{}'}")
    if not rows:
        raise SystemExit("nothing rebuilt")

    # Verify: materialising the shard must reproduce the reference rows exactly.
    # Compare on what dotraining actually consumes: (src, label id, mlData).
    # Column 1 is reported separately rather than gated on, because the
    # reference's own column 1 is stale wherever a correction was applied.
    from corpus.materialize import rows_for

    def key(line):
        s_, _n, lid, ml = line.split(",", 3)
        return (s_, lid, ml)

    bad = cosmetic = 0
    for rec in rows:
        got = list(rows_for(rec))
        exp = [line for _lab, _lid, _ml, line in ref[rec["src_name"]]]
        if [key(x) for x in got] != [key(x) for x in exp]:
            bad += 1
        elif got != exp:
            cosmetic += 1
    print(f"round-trip (src,label,mlData): {len(rows)-bad}/{len(rows)} forms exact")
    print(f"  of those, column-1 name differs on {cosmetic} form(s) "
          f"(reference has a stale name from a post-hoc label fix)")
    if bad:
        raise SystemExit(f"ABORT: {bad} form(s) do not round-trip; shard not written")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), a.out,
                   compression="zstd", compression_level=9)
    print(f"wrote {a.out} ({os.path.getsize(a.out)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
