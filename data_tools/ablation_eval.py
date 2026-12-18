"""Ablation comparison on the test set: baseline fzlng + (a)+data (b)+layer (c)both,
vs shipped tlt5d. Metrics: accuracy / close-accuracy / macro-F1 per EN/DE/other.
All models eval on the identical 4979-form test set (testing-*.txt are copies)."""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, fieldNamesCloseDict, select_device)
namespace("production:autofillflow-0-egrc")

def classify(cfg, texts):
    """Return predicted label strings; triple via _triple_classify, bb via a manual
    text-classification pass (the HF pipeline KeyErrors on the 1..66 label gap)."""
    if cfg.contextFormat == "triple":
        return [x["label"] for x in _triple_classify(texts, cfg)]
    dev = select_device()
    tok = AutoTokenizer.from_pretrained(cfg.modelName)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.saveModelDir).to(dev).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    out = []
    for i in range(0, len(texts), 64):
        t = tok(texts[i:i+64], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            idx = F.softmax(model(**t).logits, dim=-1).argmax(dim=-1).tolist()
        out += [id2label.get(j, f"cls{j}") for j in idx]
    return out

import re as _re
_HINT=_re.compile(r"^(?:aa|bb)?\*\*hint")
def strip_hints(ml): return " ".join(t for t in ml.split(" ") if not _HINT.match(t))
FORCE_TEST = "testing-ende.txt"   # same multilingual test for every model
MODELS = [("q2bqn EN-bb base","q2bqn"), ("cvzk5 EN-bb +boost HINT","cvzk5"), ("jdw6f EN-bb +boost NOHINT","jdw6f"),
          ("9vvnk EN-hyb +boost HINT","9vvnk"), ("p6vn4 EN-hyb +boost NOHINT","p6vn4"),
          ("ncrm9 EN-DE base","ncrm9"), ("s4r2m EN-DE +boost","s4r2m"),
          ("fzlng EN-DE v0.3.5","fzlng"), ("tlt5d multiling v0.3.4","tlt5d")]
lm = json.load(open("data/cc_lang_map.json")); en_cc={k for k,v in lm.items() if v=="en"}
is_en=lambda s: bool(classify_locale(s)[2]) or (s.startswith("CC_") and s in en_cc)
# German = Germany + Austria (Austrian = German-language; classify_locale[1]=='at')
is_de=lambda s: classify_locale(s)[1] in ("de","at") or s.startswith("DE_")
sl_of=lambda s:"en" if is_en(s) else ("de" if is_de(s) else "other")
is_close=lambda g,p: g==p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def metrics(pl):
    n=len(pl)
    if not n: return (None,None,None,0)
    corr=sum(g==p for g,p in pl); clo=sum(is_close(g,p) for g,p in pl); f1s=[]
    for c in set(g for g,_ in pl):
        tp=sum(1 for g,p in pl if g==c and p==c); fp=sum(1 for g,p in pl if g!=c and p==c); fn=sum(1 for g,p in pl if g==c and p!=c)
        pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0
        f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return (corr/n, clo/n, sum(f1s)/len(f1s) if f1s else 0, n)
def pull_cfg(rid):
    d=Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g=lambda k,dv=None: getattr(d,k,dv)
    cfg=Config(modelName=g("model_name"),contextFormat=g("context_format","bb"),dataVariant=g("data_variant","-ende"),
        encoderLayers=g("encoder_layers",0),headInteractions=g("head_interactions",False),headProjDim=g("head_proj_dim",0),
        headConcatCurrent=g("head_concat_current",True),headFullCurrent=g("head_full_current",False),numHeads=g("num_heads",1),
        windowSize=g("window_size",3),windowFusion=g("window_fusion","attention"),pooling=g("pooling","cls"),modelSuffix=f"abl-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir,exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName=cfg.saveModelDir; return cfg

res={}
for label,rid in MODELS:
    cfg=pull_cfg(rid)
    nh = cfg.dataVariant.endswith("nh")   # no-hint model -> strip hint tokens from the (hinted) test
    rows=[]
    for line in open(dataset_path(FORCE_TEST),encoding="utf-8"):
        p=line.rstrip("\n").split(",",ignoreLineCount+1)
        if len(p)<ignoreLineCount+2: continue
        ml=strip_hints(p[ignoreLineCount+1]) if nh else p[ignoreLineCount+1]
        rows.append((p[0],fieldTypesReversedDict[int(p[ignoreLineCount])],
                     reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat)))
    with contextlib.redirect_stdout(sys.stderr):
        preds=classify(cfg, [r[2] for r in rows])
    pairs={s:[] for s in ("en","de","other")}
    for (src,g,_),pr in zip(rows,preds): pairs[sl_of(src)].append((g,pr))
    res[label]={s:metrics(pairs[s]) for s in ("en","de","other")}
    print(f"[{rid}] {label} done",file=sys.stderr,flush=True)

f=lambda x:f"{x*100:.1f}" if x is not None else "-"
print("\nABLATION (test set) — acc / close / macroF1 per slice")
print(f"{'model':26} | {'EN a/c/f1':>20} | {'DE a/c/f1':>20} | {'OTHER a/c/f1':>20}")
print("-"*96)
for label,rid in MODELS:
    r=res[label]
    def cell(s): a,c,fl,n=r[s]; return f"{f(a)}/{f(c)}/{f(fl)}"
    print(f"{label:26} | {cell('en'):>20} | {cell('de'):>20} | {cell('other'):>20}")
n=res[MODELS[0][0]]
print(f"\n(n: EN {n['en'][3]}  DE {n['de'][3]}  OTHER {n['other'][3]})")
