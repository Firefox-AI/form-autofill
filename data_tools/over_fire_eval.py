"""Precision-first ranking of the English candidates, mirroring the lever that won
v0.3.5 in Germany (fewer over-detections / corrections, not raw accuracy).

On the EN slice of the standard test (testing-ende), per model:
  * OVER-FIRE rate = of fields whose gold == 'other', fraction the model wrongly
    assigns a fillable (non-'other') type  -> offline analog of "corrections".
  * FILL acc/close = of fields whose gold != 'other', how often it fills correctly
    (the floor: don't regress real fills while cutting over-fire).
No-hint models get the test's hint tokens stripped first.
"""
import sys, os, io, zipfile, contextlib, json, re as _re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, fieldNamesCloseDict, select_device)
namespace("production:autofillflow-0-egrc")
_HINT=_re.compile(r"^(?:aa|bb)?\*\*hint")
def strip_hints(ml): return " ".join(t for t in ml.split(" ") if not _HINT.match(t))
FORCE_TEST="testing-ende.txt"
MODELS=[("q2bqn EN-bb base","q2bqn"),("cvzk5 EN-bb +boost HINT","cvzk5"),("jdw6f EN-bb +boost NOHINT","jdw6f"),
        ("9vvnk EN-hyb +boost HINT","9vvnk"),("p6vn4 EN-hyb +boost NOHINT","p6vn4"),
        ("ncrm9 EN-DE base (ref)","ncrm9"),("fzlng EN-DE v0.3.5 (ref)","fzlng"),("tlt5d multiling v0.3.4 (ref)","tlt5d")]
lm=json.load(open("data/cc_lang_map.json")); en_cc={k for k,v in lm.items() if v=="en"}
is_en=lambda s: bool(classify_locale(s)[2]) or (s.startswith("CC_") and s in en_cc)
is_close=lambda g,p: g==p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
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
        windowSize=g("window_size",3),windowFusion=g("window_fusion","attention"),pooling=g("pooling","cls"),modelSuffix=f"of-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir,exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName=cfg.saveModelDir; return cfg

# read EN-slice rows once (raw mlData; strip per-model)
raw=[]
for line in open(dataset_path(FORCE_TEST),encoding="utf-8"):
    p=line.rstrip("\n").split(",",ignoreLineCount+1)
    if len(p)<ignoreLineCount+2: continue
    if not is_en(p[0]): continue
    raw.append((fieldTypesReversedDict[int(p[ignoreLineCount])],p[ignoreLineCount+1]))
n_other=sum(1 for g,_ in raw if g=="other"); n_fill=sum(1 for g,_ in raw if g!="other")
print(f"EN slice: {len(raw)} fields ({n_other} gold=other, {n_fill} gold=fillable)",file=sys.stderr,flush=True)

res={}
for label,rid in MODELS:
    cfg=pull_cfg(rid); nh=cfg.dataVariant.endswith("nh")
    texts=[reformat_context(strip_type_marker(strip_hints(ml) if nh else ml,cfg),cfg.contextFormat) for _,ml in raw]
    with contextlib.redirect_stdout(sys.stderr): preds=classify(cfg,texts)
    of=sum(1 for (g,_),pr in zip(raw,preds) if g=="other" and pr!="other")
    fc=sum(1 for (g,_),pr in zip(raw,preds) if g!="other" and g==pr)
    fcl=sum(1 for (g,_),pr in zip(raw,preds) if g!="other" and is_close(g,pr))
    res[label]=(of/n_other, fc/n_fill, fcl/n_fill)
    print(f"[{rid}] done",file=sys.stderr,flush=True)

print("\nEN OVER-FIRE / FILL ranking (standard test EN slice) — lower over-fire = fewer corrections")
print(f"{'model':28} | {'over-fire%':>10} | {'fill-acc%':>10} | {'fill-close%':>11}")
print("-"*70)
for label,rid in sorted(MODELS,key=lambda m:res[m[0]][0]):
    o,a,c=res[label]; print(f"{label:28} | {o*100:>9.1f} | {a*100:>9.1f} | {c*100:>10.1f}")
print(f"\n(EN gold=other n={n_other}, gold=fillable n={n_fill})")
