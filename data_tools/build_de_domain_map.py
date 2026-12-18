"""Build de_domain_map.json: DE_<form_hash> -> registrable domain, from the terra
JSONL urls. Used by dotraining.group_key when group_by_domain is set, so German
forms fold/subsample BY DOMAIN (no same-domain near-duplicate leakage into val).
Only German forms that HAVE a recoverable domain are included; others fall back to
form-level grouping (absent from the map).
"""
import sys, os, re, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Minimal multi-label public-suffix set so eTLD+1 is right for the common cases
# in this data (mostly .de; a few .co.uk/.co.at style).
MULTI = {"co.uk", "org.uk", "co.at", "or.at", "com.au", "co.nz", "co.jp", "com.br"}
def registrable(host):
    host = (host or "").lower().strip().rstrip(".")
    if not host or host.replace(".", "").isdigit():
        return host or None
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    last2 = ".".join(parts[-2:]); last3 = ".".join(parts[-3:])
    return last3 if last2 in MULTI else last2

INP = "data/cc_german_2026/labeled_terra.jsonl"
out = {}
n = 0; nodom = 0
for line in open(INP, encoding="utf-8"):
    r = json.loads(line); n += 1
    h = r.get("form_hash", "")
    if not h:
        continue
    url = r.get("url", "") or ""
    m = re.search(r"https?://([^/]+)", url)
    host = m.group(1) if m else (r.get("tld", "") or "")
    dom = registrable(host)
    if dom:
        out["DE_" + h] = dom
    else:
        nodom += 1
json.dump(out, open("de_domain_map.json", "w"), indent=0)
from collections import Counter
dist = Counter(out.values())
multi = sum(1 for d, c in dist.items() if c > 1)
print(f"{n} forms -> {len(out)} mapped ({nodom} without domain), {len(dist)} distinct domains, "
      f"{multi} domains with >1 form")
print("top domains:", dist.most_common(6))
