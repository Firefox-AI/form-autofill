"""Canonical shards -> the training-*.txt rows dotraining.py consumes.

Reproduces the two existing emitters exactly, selected per record by row_style:

  mined_jsonl (build_german_dataset.py)
      soup   = <html><body>{form}</body></html>
      col 1  = field's name or id, commas replaced by spaces
      label  = terra label -> adjusted_field_name -> id, "" -> other

  html_file (build_dataset.py)
      soup   = the file as-is, NO wrapper
      col 1  = the ADJUSTED LABEL NAME, or "--NONE--"
      label  = data-moz-autofill-type -> adjusted_field_name -> id

Both share the regex-hint construction, including DEFAULT_HINT_SUPPRESS.
"""
from __future__ import annotations

import argparse, collections
import os
import sys

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "data_tools"))

from ff_preprocess import fillable_fields, hint_token, tokenize_elements  # noqa: E402
from heuristics_regexp import regex_hint                                  # noqa: E402
from build_dataset import DEFAULT_HINT_SUPPRESS, adjusted_field_name      # noqa: E402

from corpus.parity import FT, soup_of                                     # noqa: E402

PHONETIC = {"phonetic-given-name", "phonetic-family-name", "phonetic-name"}
# Labels that, on a field the furigana detector fires for, mean "a READING of
# this value". Firefox has no slot for a reading, so filling it writes kanji
# into a kana box -- a wrong fill, not a missed one.
PHONETIC_OVERRIDE = {"name", "given-name", "family-name", "additional-name",
                     "organization"}
OTHER_ID = FT.get("other", 1)


def _norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""


def rows_for(rec, hint=True, phonetic_detect=False, phonetic_other=False):
    """Yield the training-txt lines for one canonical record."""
    wrap = rec["row_style"] == "mined_jsonl"
    soup = soup_of(rec["form_html"], wrap=wrap)
    els = fillable_fields(soup)
    if len(els) != len(rec["fields"]):
        return                       # shard is stale w.r.t. the featurizer
    hints = None
    if hint:
        hints = []
        for el in els:
            cls = _norm(regex_hint(el, soup))
            hints.append(hint_token("" if cls in DEFAULT_HINT_SUPPRESS else cls))
    ml = tokenize_elements(soup, type_marker="training", hints=hints)

    gate = None
    if phonetic_detect:
        from japanese_gates import is_phonetic_field
        from ff_preprocess import get_label_strings
        gate = (is_phonetic_field, get_label_strings)

    for i, f in enumerate(rec["fields"]):
        # null label_adjusted = the consensus labeller had nothing trusted here,
        # so build_weak_dataset.py emitted no row. The field still contributed
        # neighbour context above, which is why it is in the record at all.
        if f["label_adjusted"] is None:
            continue
        raw = f["label_raw"] or ""
        if phonetic_other and raw in PHONETIC:
            m = "other"
        elif (gate and raw in PHONETIC_OVERRIDE
              and gate[0](els[i], soup, gate[1])):
            m = "other"
        else:
            m = _norm(raw) or "other"

        if rec["row_style"] == "mined_jsonl":
            col1 = (f["name"] or f["id"] or "").replace(",", " ")
            yield f"{rec['src_name']},{col1},{FT[m]},{ml[i]}"
        elif rec["row_style"] == "cc_weak":
            # Weak labels are already adjusted; there is no raw taxonomy here.
            # build_weak_dataset only ever emitted a row for a real class, so an
            # empty label here would mean the record is malformed, not negative.
            adj = f["label_adjusted"]
            name, lid = (adj, FT[adj]) if adj else ("--NONE--", OTHER_ID)
            yield f"{rec['src_name']},{name},{lid},{ml[i]}"
        else:
            # label_adjusted is ALWAYS set for html_file records (ingest writes
            # _norm(data-moz-autofill-type), possibly ""). Do NOT fall back to
            # label_raw here: "" is a deliberate negative, and a correction that
            # demoted a field to `other` would be silently reverted to whatever
            # the stale source attribute still says.
            adj = f["label_adjusted"]
            name, lid = (adj, FT[adj]) if adj else ("--NONE--", OTHER_ID)
            yield f"{rec['src_name']},{name},{lid},{ml[i]}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-hint", action="store_true")
    ap.add_argument("--phonetic-detect", action="store_true")
    ap.add_argument("--phonetic-other", action="store_true")
    ap.add_argument("--only-forms",
                    help="file of form_id ('<pool>/<hash>') or src_name values, one per line. "
                         "Prefer form_id: src_name is NOT unique across pools.")
    a = ap.parse_args(argv)

    keep = None
    if a.only_forms:
        keep = {l.strip() for l in open(a.only_forms, encoding="utf-8") if l.strip()}

    # src_name is the column-0 value in training-*.txt and is NOT a unique key:
    # six basenames (ar.html, jp.html, mx.html, nl.html, pl.html,
    # QA_BE_nl.vidaxl.be.html) exist as DIFFERENT files in both data/training
    # (pool `qa`) and data/testing (pool `qa_test`). Materializing both shards
    # at once silently emitted the union -- pulling test forms into a training
    # set. form_id ("<pool>/<hash>") is unique; select on it and refuse to
    # proceed when a src_name the caller asked for is ambiguous.
    selected = []
    by_src = collections.defaultdict(set)
    for shard in a.shards:
        for rec in pq.read_table(shard).to_pylist():
            if keep is not None and not (rec["form_id"] in keep or rec["src_name"] in keep):
                continue
            selected.append(rec)
            by_src[rec["src_name"]].add(rec["form_id"])

    ambiguous = {k: sorted(v) for k, v in by_src.items() if len(v) > 1}
    if ambiguous:
        lines = "\n".join(f"    {k}  ->  {', '.join(v)}" for k, v in sorted(ambiguous.items()))
        raise SystemExit(
            f"ABORT: {len(ambiguous)} src_name value(s) are ambiguous across the shards given.\n"
            f"{lines}\n"
            "  These are different files that share a basename. Emitting them would mix pools\n"
            "  (typically leaking data/testing into a training set). Either drop the conflicting\n"
            "  shard -- a training build must not include qa_test -- or list form_id values\n"
            "  ('<pool>/<hash>') in --only-forms instead of bare src_name.")

    n = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for rec in selected:
            for line in rows_for(rec, hint=not a.no_hint,
                                 phonetic_detect=a.phonetic_detect,
                                 phonetic_other=a.phonetic_other):
                out.write(line + "\n")
                n += 1
    print(f"wrote {a.out}: {n:,} rows  ({len(selected):,} forms)")


if __name__ == "__main__":
    main()
