"""Audit the mined Japanese corpus: real postal-address forms vs forms that only
tripped a loose keyword. Also counts FURIGANA fields, which drive the
phonetic-* -> 'other' decision in the build step.

Japanese gotcha: katakana アドレス means email/URL (メールアドレス); only kanji 住所
is a postal address. See japanese_gates.py.

Usage: .venv/bin/python -I data_tools/audit_japanese_forms.py [in.csv] [--write-strong out.csv]
"""
import sys, os, csv, re, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
csv.field_size_limit(10 ** 7)
from bs4 import BeautifulSoup
from ff_preprocess import fillable_fields, get_label_strings
from japanese_gates import FIELD_ADDR, FIELD_PHONETIC, DECOY, field_ctx

INP = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") \
      else "data/cc_japanese_2026/japanese_address_forms.csv"
WRITE = sys.argv[sys.argv.index("--write-strong") + 1] if "--write-strong" in sys.argv else ""

# Unambiguous postal evidence (a bare 住所 can still be a shop-locator field, but
# 郵便番号/都道府県/市区町村/番地 together with it make a real address form).
STRONG = re.compile(r"(郵便番号|〒|都道府県|市区町村|市区郡|番地|丁目|建物名|"
                    r"yubin|\bzip\b|\bpref\b|postal)", re.I)

if not os.path.exists(INP):
    print(f"{INP}: not present yet"); raise SystemExit(0)
rows = list(csv.DictReader(open(INP, encoding="utf-8")))
tier = collections.Counter(); per_tier_fields = collections.Counter()
strong_rows = []; furigana_forms = 0; furigana_fields = 0; addr_field_forms = 0
for r in rows:
    soup = BeautifulSoup(r["form"], "html.parser")
    ctxs = [field_ctx(el, soup, get_label_strings) for el in fillable_fields(soup)]
    blob = " ".join(ctxs)
    nf = sum(1 for c in ctxs if FIELD_PHONETIC.search(c) and not DECOY.search(c))
    if nf: furigana_forms += 1; furigana_fields += nf
    if any(FIELD_ADDR.search(c) and not DECOY.search(c) for c in ctxs): addr_field_forms += 1
    if STRONG.search(blob):
        t = "strong"; strong_rows.append(r)
    elif DECOY.search(blob):
        t = "decoy"
    else:
        t = "weak"
    tier[t] += 1; per_tier_fields[t] += int(r.get("num_fields") or 0)

n = len(rows)
print(f"{INP}: {n} forms")
for t in ("strong", "weak", "decoy"):
    c = tier[t]
    print(f"  {t:7} {c:5} ({100*c/max(n,1):4.1f}%)  fields {per_tier_fields[t]}")
print(f"  address-field density: {addr_field_forms}/{n} ({100*addr_field_forms/max(n,1):.1f}%)")
print(f"  FURIGANA: {furigana_forms} forms ({100*furigana_forms/max(n,1):.1f}%), "
      f"{furigana_fields} fields  -> these become 'other' (Firefox cannot fill a name reading)")
print("  tlds:", dict(collections.Counter(r.get("tld","") for r in rows).most_common(5)))
if WRITE and strong_rows:
    with open(WRITE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        w.writerows(strong_rows)
    print(f"wrote {len(strong_rows)} strong-address forms -> {WRITE}")
