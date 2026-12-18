"""Carve a domain-grouped Japanese held-out set from training-ja.txt.

Needed because the 20k per-language cap never bound on Japanese (6,423 rows), so
every mined JP form landed in training and the only clean JP eval was 82 rows / 4
forms. Splits by REGISTRABLE domain (jp_domain.registrable) so a hosting platform
cannot straddle the split -- a per-host split would put hyke.shop-pro.jp in train
and keyster.shop-pro.jp in test, which is template leakage, not generalization.

Writes training-ja-tr.txt (train) + testing-ja.txt (held out, ~20% of forms).
"""
import sys, os, json, collections, hashlib
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from jp_domain import registrable

# form_hash -> url, so we can map JP_<hash> rows back to a domain
url={}
for line in open("data/cc_japanese_2026/labeled_terra.jsonl",encoding="utf-8"):
    r=json.loads(line); url["JP_"+r["form_hash"]]=r.get("url","")

rows=collections.defaultdict(list)
for line in open("training-ja.txt",encoding="utf-8"):
    rows[line.split(",",1)[0]].append(line)
dom={s: (registrable(url[s]) if url.get(s) else "unknown:"+s) for s in rows}
bydom=collections.defaultdict(list)
for s,d in dom.items(): bydom[d].append(s)

# deterministic 20% of DOMAINS (not forms) -> held out
held={d for d in bydom if int(hashlib.md5(f"ja2026:{d}".encode()).hexdigest(),16)%100 < 20}
tr=[s for s,d in dom.items() if d not in held]
te=[s for s,d in dom.items() if d in held]
with open("training-ja-tr.txt","w",encoding="utf-8") as f:
    for s in sorted(tr):
        for l in rows[s]: f.write(l)
with open("testing-ja.txt","w",encoding="utf-8") as f:
    for s in sorted(te):
        for l in rows[s]: f.write(l)
nr=lambda ss: sum(len(rows[s]) for s in ss)
print(f"train  {nr(tr):6d} rows / {len(tr):4d} forms / {len({dom[s] for s in tr}):4d} domains")
print(f"HELD   {nr(te):6d} rows / {len(te):4d} forms / {len({dom[s] for s in te}):4d} domains")
assert not ({dom[s] for s in tr} & {dom[s] for s in te}), "domain leak!"
print("no domain shared between splits")
