"""Audit the mined Polish corpus: how many forms hold a REAL postal address vs
forms that only tripped the loose 'adres' keyword (Polish 'adres' also means
website address -- WordPress comment forms say 'Adres strony internetowej').

Tiers each form and writes a STRONG-only subset for labeling if asked.
Usage: .venv/bin/python -I data_tools/audit_polish_forms.py [in.csv] [--write-strong out.csv]
"""
import sys, os, csv, re, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
csv.field_size_limit(10 ** 7)
from bs4 import BeautifulSoup
from ff_preprocess import fillable_fields, get_label_strings

INP = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") \
      else "data/cc_polish_2026/polish_forms.csv"
WRITE = sys.argv[sys.argv.index("--write-strong") + 1] if "--write-strong" in sys.argv else ""

# Unambiguous postal-address evidence (no bare 'adres', no bare 'miasto').
STRONG = re.compile(r"(kod\s*poczt|kod[-_]poczt|\bulica\b|\bul\.|nr\s*domu|numer\s*domu|"
                    r"nr\s*lokalu|miejscowo|wojew[oó]dztw|adres\s*(dostaw|zamieszkan|"
                    r"korespondenc|wysy[łl]k|rozliczenio)|kod\s*zip)", re.I)
# Decoys: 'adres' used for email/website, typical of comment/login/newsletter forms.
DECOY = re.compile(r"(adres\s*(e-?mail|strony|www|url)|strony\s*internetowej|"
                   r"\bwitryna\b|\bkomentarz\b|\bhas[łl]o\b)", re.I)
_SEP = re.compile(r"[_\d]+")

rows = list(csv.DictReader(open(INP, encoding="utf-8")))
tier = collections.Counter(); per_tier_fields = collections.Counter(); strong_rows = []
for r in rows:
    soup = BeautifulSoup(r["form"], "html.parser")
    ctx = []
    for el in fillable_fields(soup):
        ctx.append(" ".join(get_label_strings(el, soup)) + " " + (el.get("name") or "") +
                   " " + (el.get("id") or "") + " " + (el.get("placeholder") or ""))
    blob = _SEP.sub(" ", " ".join(ctx))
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
doms = collections.Counter(r.get("tld", "") for r in rows)
print("  tlds:", dict(doms.most_common(5)))
if WRITE and strong_rows:
    with open(WRITE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        w.writerows(strong_rows)
    print(f"wrote {len(strong_rows)} strong-address forms -> {WRITE}")
