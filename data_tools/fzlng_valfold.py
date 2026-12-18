"""Reconstruct fzlng's (v0.3.5) exact validation fold and carve the slice that is
clean for BOTH fzlng and the -world models.

fzlng: num_folds=20, fold_index=0, fold_seed=20261106, group_by_domain=False
  -> val fold = forms in training-ende.txt where md5("20261106:<src>") % 20 == 0.

Clean-for-both = that fold, German only, minus any form AND any DOMAIN that
appears in training-world.txt.
"""
import sys, os, hashlib, json, collections
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from dotraining import classify_locale

fold_of=lambda src: int(hashlib.md5(f"20261106:{src}".encode()).hexdigest(),16)%20
dom=json.load(open("de_domain_map.json",encoding="utf-8"))

ende=collections.defaultdict(list)
for line in open("training-ende.txt",encoding="utf-8"):
    ende[line.split(",",1)[0]].append(line)

val=[s for s in ende if fold_of(s)==0]
val_rows=sum(len(ende[s]) for s in val)
print(f"fzlng val fold: {val_rows} rows / {len(val)} forms (of {sum(len(v) for v in ende.values())} rows / {len(ende)} forms)")

de=[s for s in val if classify_locale(s)[1] in ("de","at")]
de_rows=sum(len(ende[s]) for s in de)
print(f"  German slice: {de_rows} rows / {len(de)} forms")

# world-model training footprint
w_forms=set(); w_doms=set()
for line in open("training-world.txt",encoding="utf-8"):
    s=line.split(",",1)[0]; w_forms.add(s)
    if s in dom: w_doms.add(dom[s])
clean=[s for s in de if s not in w_forms and dom.get(s) not in w_doms]
clean_rows=sum(len(ende[s]) for s in clean)
print(f"  minus world-trained FORMS+DOMAINS -> CLEAN FOR BOTH: {clean_rows} rows / {len(clean)} forms")
by_form_only=[s for s in de if s not in w_forms]
print(f"  (form-level exclusion only: {sum(len(ende[s]) for s in by_form_only)} rows / {len(by_form_only)} forms)")

# domain leakage WITHIN fzlng's own split (group_by_domain=False)
tr=[s for s in ende if fold_of(s)!=0]
tr_doms={dom[s] for s in tr if s in dom}
shared=[s for s in de if dom.get(s) in tr_doms]
print(f"\nfzlng val-fold German forms whose DOMAIN is also in fzlng's TRAINING fold: "
      f"{len(shared)}/{len(de)} ({100*len(shared)/len(de) if de else 0:.1f}%)")

for name,subset in (("fzlng-valfold-de-full", de), ("fzlng-valfold-de-clean", clean)):
    with open(f"{name}.txt","w",encoding="utf-8") as f:
        for s in sorted(subset):
            for l in ende[s]: f.write(l)
    print(f"wrote {name}.txt")
