"""German-win-aligned offline test for the English candidates.

The v0.3.5 German correction drop concentrated in the NAME FAMILY (given/family/name)
and the street-address<->address-line1 split. This measures exactly those on the EN
slice of the standard test (testing-ende), per model:
  * name-family confusion matrix (gold given/family/name/additional -> pred)
  * street-address vs address-line1 cross-confusion
No-hint models get test hints stripped first.
"""
import sys, os, io, zipfile, contextlib, json, re as _re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device)
namespace("production:autofillflow-0-egrc")
_HINT=_re.compile(r"^(?:aa|bb)?\*\*hint")
def strip_hints(ml): return " ".join(t for t in ml.split(" ") if not _HINT.match(t))
FORCE_TEST="testing-ende.txt"
MODELS=[("q2bqn EN-bb base","q2bqn"),("cvzk5 EN-bb +boost HINT","cvzk5"),("jdw6f EN-bb +boost NOHINT","jdw6f"),
        ("9vvnk EN-hyb +boost HINT","9vvnk"),("p6vn4 EN-hyb +boost NOHINT","p6vn4"),
        ("ncrm9 EN-DE base (ref)","ncrm9"),("tlt5d multiling v0.3.4 (ref)","tlt5d")]
NAMEFAM=["given-name","family-name","name","additional-name"]
lm=json.load(open("data/cc_lang_map.json")); en_cc={k for k,v in lm.items() if v=="en"}
is_en=lambda s: bool(classify_locale(s)[2]) or (s.startswith("CC_") and s in en_cc)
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
def pull_cfg(rid):
    d=Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g=lambda k,dv=None: getattr(d,k,dv)
    cfg=Config(modelName=g("model_name"),contextFormat=g("context_format","bb"),dataVariant=g("data_variant","-ende"),
        encoderLayers=g("encoder_layers",0),headInteractions=g("head_interactions",False),headProjDim=g("head_proj_dim",0),
        headConcatCurrent=g("head_concat_current",True),headFullCurrent=g("head_full_current",False),numHeads=g("num_heads",1),
        windowSize=g("window_size",3),windowFusion=g("window_fusion","attention"),pooling=g("pooling","cls"),modelSuffix=f"nf-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir,exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName=cfg.saveModelDir; return cfg

raw=[]
for line in open(dataset_path(FORCE_TEST),encoding="utf-8"):
    p=line.rstrip("\n").split(",",ignoreLineCount+1)
    if len(p)<ignoreLineCount+2 or not is_en(p[0]): continue
    raw.append((fieldTypesReversedDict[int(p[ignoreLineCount])],p[ignoreLineCount+1]))
from collections import Counter
goldc=Counter(g for g,_ in raw)
print("EN gold counts:", {k:goldc[k] for k in NAMEFAM+['street-address','address-line1'] if goldc[k]}, file=sys.stderr)

preds_by={}
for label,rid in MODELS:
    cfg=pull_cfg(rid); nh=cfg.dataVariant.endswith("nh")
    texts=[reformat_context(strip_type_marker(strip_hints(ml) if nh else ml,cfg),cfg.contextFormat) for _,ml in raw]
    with contextlib.redirect_stdout(sys.stderr): preds_by[label]=classify(cfg,texts)
    print(f"[{rid}] done",file=sys.stderr,flush=True)

def acc(label,golds):
    gs=set(golds);P=preds_by[label];pl=[(g,pr) for (g,_),pr in zip(raw,P) if g in gs]
    return (sum(g==p for g,p in pl),len(pl))

print("\n=== NAME FAMILY (EN slice) — per-gold-type accuracy + dominant wrong pred ===")
hdr="model".ljust(26)+" | "+" | ".join(f"{f.split('-')[0][:5]}" for f in NAMEFAM)+" |  within-fam miss"
print(hdr); print("-"*len(hdr))
for label,rid in MODELS:
    P=preds_by[label]; cells=[]; wf=0; wftot=0
    for f in NAMEFAM:
        c,n=acc(label,[f]); cells.append(f"{(100*c/n if n else 0):4.0f}({n})" if n else "  -  ")
    # within-family misroute: gold in namefam but pred is a DIFFERENT namefam type
    for (g,_),pr in zip(raw,P):
        if g in NAMEFAM and g!=pr:
            wftot+=1
            if pr in NAMEFAM: wf+=1
    print(f"{label:26} | "+" | ".join(f"{c:>8}" for c in cells)+f" | {wf}/{wftot} wrong→still-name")

print("\n=== street-address <-> address-line1 cross-confusion (EN slice) ===")
print(f"{'model':26} | {'st→st':>7} {'st→l1':>7} {'st→oth':>7} | {'l1→l1':>7} {'l1→st':>7} {'l1→oth':>7}")
print("-"*80)
for label,rid in MODELS:
    P=preds_by[label]; d=Counter()
    for (g,_),pr in zip(raw,P):
        if g=="street-address": d["st_"+("st" if pr=="street-address" else "l1" if pr=="address-line1" else "oth")]+=1
        if g=="address-line1":  d["l1_"+("l1" if pr=="address-line1" else "st" if pr=="street-address" else "oth")]+=1
    print(f"{label:26} | {d['st_st']:>7} {d['st_l1']:>7} {d['st_oth']:>7} | {d['l1_l1']:>7} {d['l1_st']:>7} {d['l1_oth']:>7}")
nst=goldc['street-address']; nl1=goldc['address-line1']
print(f"\n(EN gold: street-address n={nst}, address-line1 n={nl1})")
