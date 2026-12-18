"""Build the held-out English eval set from terra labels, then score 4 models.

Reads english_labeled_terra.jsonl (terra ground truth), joins english_all.csv by
form_hash for split(train/heldout)+kind(address/name), builds mlData the SAME way as
build_german_dataset (tokenize_elements + selective hints, terra label -> supported
taxonomy, __skip__->other). Scores on the HELD-OUT split, sliced by form-kind
(address/name) and by field-type (address-core vs name fields). acc/close/macroF1.

Also writes training-enboost.txt (train split) for later training use.
Usage: .venv/bin/python data_tools/english_held_eval.py
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import csv, torch, torch.nn.functional as F
csv.field_size_limit(10 ** 7)
from bs4 import BeautifulSoup
from metaflow import Run, namespace
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from dotraining import (Config, strip_type_marker, reformat_context, fieldTypesDict,
                        fieldTypesReversedDict, _triple_classify, select_device, fieldNamesCloseDict)
from ff_preprocess import fillable_fields, tokenize_elements, hint_token
from heuristics_regexp import regex_hint
from build_dataset import load_field_types, adjusted_field_name, DEFAULT_HINT_SUPPRESS
namespace("production:autofillflow-0-egrc")
FT = load_field_types(os.path.join(os.path.dirname(__file__), "..", "dotraining.py"))
def norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""
NAME={"name","given-name","family-name","additional-name"}
ADDR={"street-address","address-line1","address-line2","address-line3","address-housenumber",
      "address-level1","address-level2","address-level3","postal-code","country","country-name"}
import re as _re
_HINT=_re.compile(r"^(?:aa|bb)?\*\*hint")
def strip_hints(ml): return " ".join(t for t in ml.split(" ") if not _HINT.match(t))
MODELS=[("q2bqn EN-bb (base)","q2bqn"),("cvzk5 EN-bb +boost HINT","cvzk5"),("jdw6f EN-bb +boost NOHINT","jdw6f"),
        ("9vvnk EN-hyb +boost HINT","9vvnk"),("p6vn4 EN-hyb +boost NOHINT","p6vn4"),
        ("ncrm9 EN-DE hyb (base)","ncrm9"),("s4r2m EN-DE hyb +boost","s4r2m"),
        ("fzlng EN-DE 4L v0.3.5","fzlng"),("tlt5d multiling v0.3.4","tlt5d")]

# --- build rows from labeled jsonl ---
meta={}
for r in csv.DictReader(open("data/cc_english_2026/english_all.csv",encoding="utf-8")):
    meta[r["form_hash"]]=(r["split"],r["kind"],r["domain"])
held=[]; boost=0; skipalign=0
bf=open("training-enboost.txt","w",encoding="utf-8")
for line in open("data/cc_english_2026/english_labeled_terra.jsonl",encoding="utf-8"):
    rec=json.loads(line); h=rec["form_hash"]
    if h not in meta: continue
    split,kind,dom=meta[h]
    soup=BeautifulSoup(f"<html><body>{rec['form']}</body></html>","html.parser")
    fields=fillable_fields(soup)
    if len(fields)!=len(rec["fields"]): skipalign+=1; continue
    rhs=[norm(regex_hint(el,soup)) for el in fields]
    hints=[hint_token(r if (r and r not in DEFAULT_HINT_SUPPRESS) else "") for r in rhs]
    ml=tokenize_elements(soup,type_marker="training",hints=hints)
    src=f"EN_{dom}_{h}"
    for i,fobj in enumerate(rec["fields"]):
        lab=fobj.get("label") or "other"
        if lab=="__skip__": lab="other"
        g=norm(lab) or "other"
        if split=="heldout":
            held.append((kind,g,ml[i]))
        else:
            bf.write(f"{src},,{fieldTypesDict[g]},{ml[i]}\n"); boost+=1
bf.close()
print(f"held-out fields {len(held)} | train-boost rows {boost} | align-skipped {skipalign}",file=sys.stderr,flush=True)

# --- score models ---
def pull_cfg(rid):
    d=Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g=lambda k,dv=None: getattr(d,k,dv)
    cfg=Config(modelName=g("model_name"),contextFormat=g("context_format","bb"),dataVariant=g("data_variant","-ende"),
        encoderLayers=g("encoder_layers",0),headInteractions=g("head_interactions",False),headProjDim=g("head_proj_dim",0),
        headConcatCurrent=g("head_concat_current",True),headFullCurrent=g("head_full_current",False),numHeads=g("num_heads",1),
        windowSize=g("window_size",3),windowFusion=g("window_fusion","attention"),pooling=g("pooling","cls"),modelSuffix=f"enh-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir,exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName=cfg.saveModelDir; return cfg
def classify(cfg,texts):
    if cfg.contextFormat=="triple": return [x["label"] for x in _triple_classify(texts,cfg)]
    dev=select_device();tok=AutoTokenizer.from_pretrained(cfg.modelName)
    m=AutoModelForSequenceClassification.from_pretrained(cfg.saveModelDir).to(dev).eval()
    i2l={int(k):v for k,v in m.config.id2label.items()};out=[]
    for i in range(0,len(texts),64):
        t=tok(texts[i:i+64],truncation=True,max_length=512,padding=True,return_tensors="pt").to(dev)
        with torch.no_grad(): idx=F.softmax(m(**t).logits,-1).argmax(-1).tolist()
        out+=[i2l.get(j,f"cls{j}") for j in idx]
    return out
is_close=lambda g,p: g==p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def stats(pl):
    n=len(pl)
    if not n: return (None,None,None,0)
    corr=sum(g==p for g,p in pl);clo=sum(is_close(g,p) for g,p in pl);fs=[]
    for c in set(g for g,_ in pl):
        tp=sum(1 for g,p in pl if g==c and p==c);fp=sum(1 for g,p in pl if g!=c and p==c);fn=sum(1 for g,p in pl if g==c and p!=c)
        pr=tp/(tp+fp) if tp+fp else 0;rc=tp/(tp+fn) if tp+fn else 0;fs.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return (corr/n,clo/n,sum(fs)/len(fs) if fs else 0,n)

f=lambda x:f"{x*100:.1f}" if x is not None else "-"
print(f"\nENGLISH HELD-OUT (terra-labeled, domain-grouped) — acc/close/macroF1")
print(f"{'model':30} | {'all':>18} | {'addr-forms':>18} | {'name-forms':>18} | {'ADDR flds':>12} | {'NAME flds':>12}")
print("-"*120)
for label,rid in MODELS:
    cfg=pull_cfg(rid)
    nh = cfg.dataVariant.endswith("nh")   # no-hint model -> feed hint-stripped mlData
    texts=[reformat_context(strip_type_marker(strip_hints(ml) if nh else ml,cfg),cfg.contextFormat) for _,_,ml in held]
    with contextlib.redirect_stdout(sys.stderr): preds=classify(cfg,texts)
    allp=[(g,p) for (k,g,_),p in zip(held,preds)]
    af=[(g,p) for (k,g,_),p in zip(held,preds) if k=="address"]
    nf=[(g,p) for (k,g,_),p in zip(held,preds) if k=="name"]
    adfld=[(g,p) for (k,g,_),p in zip(held,preds) if g in ADDR]
    nmfld=[(g,p) for (k,g,_),p in zip(held,preds) if g in NAME]
    def cell(s): a,c,fl,n=stats(s); return f"{f(a)}/{f(c)}/{f(fl)}" if n else "-"
    def acc(s): a,_,_,n=stats(s); return f"{f(a)}(n{n})"
    print(f"{label:30} | {cell(allp):>18} | {cell(af):>18} | {cell(nf):>18} | {acc(adfld):>12} | {acc(nmfld):>12}")
print(f"\n(held-out n fields: all {len(held)}, addr-forms {sum(1 for k,_,_ in held if k=='address')}, "
      f"name-forms {sum(1 for k,_,_ in held if k=='name')}, ADDR flds {sum(1 for _,g,_ in held if g in ADDR)}, "
      f"NAME flds {sum(1 for _,g,_ in held if g in NAME)})")
