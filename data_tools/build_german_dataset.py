"""Turn terra-labeled CC forms (labeled_terra.jsonl) into dotraining rows.

Mirrors build_weak_dataset's mlData generation (ff_preprocess.tokenize_elements with
selective regex-hint tokens, type_marker='training') so the German rows match the
English -wm3en format exactly, but keys each field on its gpt-5.6-terra label.
Form filename = <PREFIX><hash> so classify_locale tags the language and k-folds group
by form. __skip__/unmappable -> 'other' (negatives).

Defaults are the German corpus (backward compatible). For another language pass all three:
  .venv/bin/python -I data_tools/build_german_dataset.py \
      --inp data/cc_polish_2026/labeled_terra.jsonl --out training-pl.txt --prefix PL_
"""
import sys, os, json, csv, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
csv.field_size_limit(10 ** 7)
from bs4 import BeautifulSoup
from collections import Counter
from ff_preprocess import fillable_fields, tokenize_elements, hint_token
from heuristics_regexp import regex_hint
from build_dataset import load_field_types, adjusted_field_name, DEFAULT_HINT_SUPPRESS

FT = load_field_types(os.path.join(os.path.dirname(__file__), "..", "dotraining.py"))
def norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="data/cc_german_2026/labeled_terra.jsonl")
ap.add_argument("--out", default="training-de.txt")
ap.add_argument("--prefix", default="DE_", help="source-name prefix; drives classify_locale")
ap.add_argument("--phonetic-detect", action="store_true",
                help="Also DETECT furigana fields with japanese_gates.is_phonetic_field and "
                     "force them to 'other' when the labeler called them a name/org field. "
                     "REQUIRED for Japanese: gpt-5.6-terra does NOT emit phonetic-* at all -- "
                     "it maps フリガナ/セイ/メイ straight onto name/given-name/family-name "
                     "(measured 316 of 332 furigana fields), so --phonetic-other alone is a no-op.")
ap.add_argument("--phonetic-other", action="store_true",
                help="Force phonetic-given-name/-family-name/-name to 'other' instead of "
                     "letting build_dataset.NOMINAL_MAP collapse them to given-name/"
                     "family-name. REQUIRED for Japanese: Firefox has no storage slot for "
                     "a name reading (AddressRecord = name/given-name/additional-name/"
                     "family-name), so training furigana fields as name fields makes Firefox "
                     "fill KANJI into a KANA field -- a wrong fill, not a missed one.")
args = ap.parse_args()
PHONETIC = {"phonetic-given-name", "phonetic-family-name", "phonetic-name"}
# Labels that, on a field the furigana detector fires for, mean "a READING of this
# value" -- Firefox has no slot for a reading, so filling it writes kanji into a kana
# box. Gate false positives on email/tel/postal are left alone by construction.
PHONETIC_OVERRIDE = {"name", "given-name", "family-name", "additional-name", "organization"}
if args.phonetic_detect:
    from japanese_gates import is_phonetic_field
    from ff_preprocess import get_label_strings as _gls
INP, OUT = args.inp, args.out
emitted = 0; forms = 0; skipped_align = 0; skipped_unlabeled = 0; phonetic_forced = 0; dist = Counter()
with open(OUT, "w", encoding="utf-8") as out:
    for line in open(INP, encoding="utf-8"):
        rec = json.loads(line)
        soup = BeautifulSoup(f"<html><body>{rec['form']}</body></html>", "html.parser")
        fields = fillable_fields(soup)
        if len(fields) != len(rec["fields"]):   # tokenizer alignment guard
            skipped_align += 1
            continue
        # A budget-capped labeling run leaves label=None on fields it never reached.
        # Those are NOT negatives -- mapping them to 'other' would silently poison the
        # dataset -- so drop the whole form and report it.
        if any(f.get("label") is None for f in rec["fields"]):
            skipped_unlabeled += 1
            continue
        forms += 1
        regex_labels = [norm(regex_hint(el, soup)) for el in fields]
        hints = [hint_token(r if (r and r not in DEFAULT_HINT_SUPPRESS) else "")
                 for r in regex_labels]
        ml_out = tokenize_elements(soup, type_marker="training", hints=hints)
        src = args.prefix + rec["form_hash"]
        for i, fobj in enumerate(rec["fields"]):
            lab = fobj.get("label") or "other"
            if lab == "__skip__":
                lab = "other"
            if args.phonetic_other and lab in PHONETIC:
                m = "other"
                phonetic_forced += 1
            elif (args.phonetic_detect and lab in PHONETIC_OVERRIDE
                  and is_phonetic_field(fields[i], soup, _gls)):
                m = "other"
                phonetic_forced += 1
            else:
                m = norm(lab) or "other"
            fieldname = (fobj.get("name") or fobj.get("id") or "").replace(",", " ")
            out.write(f"{src},{fieldname},{FT[m]},{ml_out[i]}\n")
            emitted += 1; dist[m] += 1
print(f"forms used {forms} (align-skipped {skipped_align}, unlabeled-skipped {skipped_unlabeled}) -> {emitted} rows -> {OUT}")
print(f"phonetic-* forced to other: {phonetic_forced}")
print("label dist (top):", dict(dist.most_common(15)))
