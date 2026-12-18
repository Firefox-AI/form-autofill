"""Tokenizer coverage per language: ship candidate's 12,960-token vocab vs tlt5d's.

Measures UNK rate (fraction of tokens that are [UNK]) and fertility (tokens per
row) on the real test text for each locale. A tail language that lost coverage
shows up as elevated UNK or inflated fertility.
"""
import sys, os, collections
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from transformers import AutoTokenizer
from dotraining import classify_locale, strip_type_marker, reformat_context, Config
TOKS={}
cands=[("SHIP 13k","output-models/autofill-tiny-all-world13a4Ltop2-fold0of20"),
       ("3L 16.8k","output-models/autofill-tiny-all-worldtiny3Ltop2-fold0of20"),
       ("40k",     "output-models/autofill-tiny-all-worldlocal4L-fold0of20")]
for n,p in cands:
    if os.path.isdir(p):
        try: TOKS[n]=AutoTokenizer.from_pretrained(p)
        except Exception as e: print(f"skip {n}: {e}", file=sys.stderr)
# tlt5d's base tokenizer
for n,p in (("tlt5d 18.5k","rolf-mozilla/minilm-pruned-notest-relabel"),):
    try: TOKS[n]=AutoTokenizer.from_pretrained(p)
    except Exception as e: print(f"skip {n}: {e}", file=sys.stderr)
print("tokenizers:", {n:len(t) for n,t in TOKS.items()})

cfg=Config(contextFormat="triple")
by=collections.defaultdict(list)
for line in open("testing-world.txt",encoding="utf-8"):
    q=line.rstrip("\n").split(",")
    if len(q)<4: continue
    by[classify_locale(q[0])[1]].append(reformat_context(strip_type_marker(",".join(q[3:]),cfg),"triple"))

names=list(TOKS)
print(f"\n{'locale':8} {'rows':>5} " + " ".join(f"{n+' unk%/fert':>22}" for n in names))
print("-"*(15+23*len(names)))
rowsout=[]
for lang,txts in sorted(by.items(), key=lambda kv:-len(kv[1])):
    if len(txts)<30: continue
    cells=[]
    for n in names:
        t=TOKS[n]; unk=t.unk_token_id; tot=0; nu=0
        for s in txts[:400]:
            ids=t(s,truncation=True,max_length=512)["input_ids"]
            tot+=len(ids); nu+=sum(1 for i in ids if i==unk)
        cells.append((100*nu/tot, tot/min(len(txts),400)))
    rowsout.append((lang,len(txts),cells))
    print(f"{lang:8} {len(txts):5d} " + " ".join(f"{u:12.2f}% /{f:6.1f}" for u,f in cells))
