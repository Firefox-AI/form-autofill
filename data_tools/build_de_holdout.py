"""Build a DOMAIN-DISJOINT German held-out set from the terra-mined German corpus.

training-world.txt capped German at 20k rows, so ~46% of the 5,930 terra German forms
were never trained on. This keeps the forms whose DOMAIN appears nowhere in
training-world.txt, so there is no template leakage from a shared domain.

CONTAMINATION (unavoidable, state it when reporting):
  world models / tlt5d v0.3.4  -> CLEAN (never saw these forms)
  fzlng v0.3.5 / ncrm9         -> saw 100% of the German corpus in training; their
                                  scores here are INFLATED and are an upper bound.

Writes testing-de-holdout.txt. Usage: .venv/bin/python -I data_tools/build_de_holdout.py
"""
import sys, os, json, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))
from bs4 import BeautifulSoup
from ff_preprocess import fillable_fields, tokenize_elements, hint_token
from heuristics_regexp import regex_hint
from build_dataset import load_field_types, adjusted_field_name, DEFAULT_HINT_SUPPRESS
from dotraining import fieldTypesDict
FT = load_field_types("dotraining.py")
def norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""

dom = json.load(open("de_domain_map.json", encoding="utf-8"))
train_srcs = set(l.split(",",1)[0] for l in open("training-world.txt", encoding="utf-8"))
train_domains = {dom[s] for s in train_srcs if s in dom}
print(f"training-world German domains: {len(train_domains)}", file=sys.stderr)

kept=skip_dom=skip_align=0; rows=0; doms=set()
out=open("testing-de-holdout.txt","w",encoding="utf-8")
for line in open("data/cc_german_2026/labeled_terra.jsonl", encoding="utf-8"):
    rec=json.loads(line); src="DE_"+rec["form_hash"]
    d=dom.get(src)
    if not d or d in train_domains or src in train_srcs:
        skip_dom+=1; continue
    if any(f.get("label") is None for f in rec["fields"]): continue
    soup=BeautifulSoup(f"<html><body>{rec['form']}</body></html>","html.parser")
    fields=fillable_fields(soup)
    if len(fields)!=len(rec["fields"]): skip_align+=1; continue
    if not fields: continue
    rhs=[norm(regex_hint(el,soup)) for el in fields]
    hints=[hint_token(r if (r and r not in DEFAULT_HINT_SUPPRESS) else "") for r in rhs]
    ml=tokenize_elements(soup,type_marker="training",hints=hints)
    kept+=1; doms.add(d)
    for i,fobj in enumerate(rec["fields"]):
        lab=fobj.get("label") or "other"
        if lab=="__skip__": lab="other"
        g=norm(lab) or "other"
        fn=(fobj.get("name") or fobj.get("id") or "").replace(","," ")
        out.write(f"{src},{fn},{fieldTypesDict[g]},{ml[i]}\n"); rows+=1
out.close()
print(f"German holdout: {rows} rows / {kept} forms / {len(doms)} domains "
      f"(excluded {skip_dom} for domain overlap, {skip_align} align) -> testing-de-holdout.txt")
