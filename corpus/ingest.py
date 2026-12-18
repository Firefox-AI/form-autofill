"""Read any source pool into the canonical Parquet shard.

Two readers, because the corpus grew two shapes:
  mined_jsonl : data/cc_*_2026/*labeled_terra.jsonl -- one JSON object per form,
                `form` holds the inner HTML, `fields[].label` the terra label.
  html_file   : data/{generated,common_crawl,training,testing,non_address}/*.html
                -- one file per form, labels on data-moz-autofill-type.

Both run through the same sanitiser and the same parity gate. A shard that
fails parity is not written: a corpus that featurises differently from the raw
data is worse than no corpus.

Usage:
  .venv/bin/python -m corpus.ingest --pool mined_pl \
      --from data/cc_polish_2026/labeled_terra.jsonl \
      --label-run mined_pl_2026_12 --out corpus/data/mined_pl.parquet
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "data_tools"))

from bs4 import BeautifulSoup                      # noqa: E402
from ff_preprocess import fillable_fields          # noqa: E402
from build_dataset import adjusted_field_name      # noqa: E402

from corpus.parity import FT, check_form, soup_of  # noqa: E402
from corpus.sanitize import sanitize_form_html     # noqa: E402
from corpus.schema import SCHEMA                   # noqa: E402

# Pool -> (source-name prefix used in training-*.txt, language, label method).
MINED_POOLS = {
    "mined_de": ("DE_", "de", "llm_terra"),
    "mined_pl": ("PL_", "pl", "llm_terra"),
    "mined_ja": ("JP_", "ja", "llm_terra"),
    "mined_en": ("EN_", "en", "llm_terra"),
    "mined_fr": ("FR_", "fr", "llm_terra"),
}


def _norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""


def _hash(html, fields):
    h = hashlib.sha256(html.encode())
    h.update(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:16]


# Full-page saves (html_file pools) put CSS/JS text where findNearbyText can
# reach it, so their <script>/<style> text must be preserved and only
# credential-shaped substrings redacted. The mined pools are form fragments
# where emptying those tags is both safe and verified, so they get the stronger
# treatment -- which matters, because they are the pools carrying the secrets.
def keep_text_tags_for(pool):
    return pool not in MINED_POOLS


def read_mined_jsonl(path, pool, lang_map=None):
    """Yield records from a terra-labeled JSONL pool."""
    prefix, lang, method = MINED_POOLS[pool]
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        html = rec["form"]
        soup = soup_of(html, wrap=True)
        els = fillable_fields(soup)
        # The alignment guard build_german_dataset.py applies. A form whose
        # field count disagrees with the labeller's never produced rows, so it
        # is not part of the corpus either.
        if len(els) != len(rec.get("fields", [])):
            yield None, "align"
            continue
        if any(f.get("label") is None for f in rec["fields"]):
            yield None, "unlabeled"
            continue
        fields = []
        for i, (el, fobj) in enumerate(zip(els, rec["fields"])):
            raw = fobj.get("label") or ""
            if raw == "__skip__":
                raw = ""
            fields.append({
                "index": i,
                "id": el.get("id") or "",
                "name": el.get("name") or "",
                "type": (el.get("type") or "").lower(),
                "label_raw": raw,
                "label_adjusted": _norm(raw),
            })
        url = rec.get("url") or ""
        yield {
            "form_id": f"{pool}/{rec['form_hash']}",
            "src_name": prefix + rec["form_hash"],
            "pool": pool, "lang": lang, "locale": "",
            "source_url": url,
            "source_domain": url.split("/")[2] if "://" in url else "",
            "form_html": sanitize_form_html(html, keep_text_tags=False),
            "fields": fields,
            "label_method": method,
            "row_style": "mined_jsonl",
        }, None


def read_html_dir(path, pool, lang_map=None):
    """Yield records from a directory of labeled .html files."""
    for fp in sorted(glob.glob(os.path.join(path, "*.html"))):
        fname = os.path.basename(fp)
        try:
            html = open(fp, encoding="utf-8", errors="ignore").read()
        except OSError:
            yield None, "unreadable"
            continue
        soup = BeautifulSoup(html, "html.parser")
        els = fillable_fields(soup)
        if not els:
            yield None, "nofields"       # build_dataset.py skips these too
            continue
        fields = []
        for i, el in enumerate(els):
            raw = el.get("data-moz-autofill-type") or ""
            fields.append({
                "index": i,
                "id": el.get("id") or "",
                "name": el.get("name") or "",
                "type": (el.get("type") or "").lower(),
                "label_raw": raw,
                "label_adjusted": _norm(raw),
            })
        locale = fname.split("_")[1] if fname.startswith("GEN_") else ""
        lang = (lang_map or {}).get(fname, "")
        if not lang:
            lang = locale.split("-")[0] if locale else ""
        yield {
            "form_id": f"{pool}/{fname}",
            "src_name": fname,
            "pool": pool, "lang": lang, "locale": locale,
            "source_url": "", "source_domain": "",
            "form_html": sanitize_form_html(html, keep_text_tags=True),
            "fields": fields,
            "label_method": "constructed" if pool == "generated" else (
                "consensus" if pool == "commoncrawl" else "hand"),
            "row_style": "html_file",
        }, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--from", dest="src", required=True, help="jsonl file or html dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label-run", default="")
    ap.add_argument("--mined-run", default="")
    ap.add_argument("--split", default="train", choices=["train", "test", "holdout"])
    ap.add_argument("--lang-map", default="data/cc_lang_map.json")
    ap.add_argument("--parity-sample", type=int, default=0,
                    help="0 = check EVERY form (the default and the safe choice); "
                         "N>0 checks the first N, for a quick dry run only.")
    a = ap.parse_args(argv)

    lang_map = {}
    if os.path.exists(a.lang_map):
        lang_map = json.load(open(a.lang_map, encoding="utf-8"))

    reader = read_mined_jsonl if a.pool in MINED_POOLS else read_html_dir
    wrap = a.pool in MINED_POOLS

    rows, skips, checked, failed = [], {}, 0, []
    for rec, skip in reader(a.src, a.pool, lang_map):
        if skip:
            skips[skip] = skips.get(skip, 0) + 1
            continue
        rec["label_run_id"] = a.label_run
        rec["mined_run_id"] = a.mined_run
        rec["split_hint"] = a.split
        rec["content_hash"] = _hash(rec["form_html"], rec["fields"])
        rows.append(rec)

    # Parity gate. Re-reads the ORIGINAL html, because the record now holds the
    # sanitised copy; check_form sanitises internally.
    originals = _originals(a.src, a.pool)
    todo = rows if a.parity_sample == 0 else rows[:a.parity_sample]
    for rec in todo:
        raw = originals.get(rec["src_name"])
        if raw is None:
            continue
        checked += 1
        ok, why = check_form(raw, wrap=wrap,
                             keep_text_tags=keep_text_tags_for(a.pool))
        if not ok:
            failed.append((rec["form_id"], why))

    print(f"pool={a.pool} forms={len(rows)} skipped={skips or '{}'}")
    print(f"parity: {checked - len(failed)}/{checked} identical")
    if failed:
        for fid, why in failed[:5]:
            print(f"  FAIL {fid}: {why}")
        raise SystemExit(f"ABORT: {len(failed)} form(s) failed the parity gate; shard not written")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), a.out,
                   compression="zstd", compression_level=9)
    print(f"wrote {a.out} ({os.path.getsize(a.out)/1e6:.2f} MB)")


def _originals(src, pool):
    """src_name -> raw html, for the parity gate."""
    out = {}
    if pool in MINED_POOLS:
        prefix = MINED_POOLS[pool][0]
        for line in open(src, encoding="utf-8"):
            r = json.loads(line)
            out[prefix + r["form_hash"]] = r["form"]
    else:
        for fp in glob.glob(os.path.join(src, "*.html")):
            try:
                out[os.path.basename(fp)] = open(fp, encoding="utf-8", errors="ignore").read()
            except OSError:
                pass
    return out


if __name__ == "__main__":
    main()
