"""Split the German slice into Germany-only vs Austria-only to check whether the
DE macro-F1 is driven by the (hand-curated QA) Austrian forms. acc / macroF1."""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device)
namespace("production:autofillflow-0-egrc")
MODELS=[("baseline fzlng evenly4L","fzlng"),("(c) +multi top-2 5L","ncrm9"),("(e) +multi bottom-2 5L","mqbrx"),
        ("(f) +multi bottom-2 4L","b68s2"),("(g) ende bottom-2 4L","pvhj4"),("shipped tlt5d","tlt5d")]
def de_only(s): return classify_locale(s)[1]=="de" or s.startswith("DE_")
def at_only(s): return classify_locale(s)[1]=="at"
def macro_f1(pl):
    f1s=[]
    for c in set(g for g,_ in pl):
        tp=sum(1 for g,p in pl if g==c and p==c); fp=sum(1 for g,p in pl if g!=c and p==c); fn=sum(1 for g,p in pl if g==c and p!=c)
        pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0
        f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return sum(f1s)/len(f1s) if f1s else 0
def acc(pl): return sum(g==p for g,p in pl)/len(pl) if pl else 0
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
def classify(cfg,texts):
    if cfg.contextFormat=="triple": return [x["label"] for x in _triple_classify(texts,cfg)]
    dev=select_device(); tok=AutoTokenizer.from_pretrained(cfg.modelName)
    m=AutoModelForSequenceClassification.from_pretrained(cfg.saveModelDir).to(dev).eval()
    i2l={int(k):v for k,v in m.config.id2label.items()}; out=[]
    for i in range(0,len(texts),64):
        t=tok(texts[i:i+64],truncation=True,max_length=512,padding=True,return_tensors="pt").to(dev)
        with torch.no_grad(): idx=F.softmax(m(**t).logits,dim=-1).argmax(-1).tolist()
        out+=[i2l.get(j,f"cls{j}") for j in idx]
    return out
print(f"{'model':18} | {'DE-only acc/F1 (n116)':>22} | {'AT-only acc/F1 (n193)':>22}")
print("-"*70)
for label,rid in MODELS:
    cfg=pull_cfg(rid); rows=[]
    for line in open(dataset_path("testing"+cfg.dataVariant+".txt"),encoding="utf-8"):
        p=line.rstrip("\n").split(",",ignoreLineCount+1)
        if len(p)<ignoreLineCount+2: continue
        rows.append((p[0],fieldTypesReversedDict[int(p[ignoreLineCount])],reformat_context(strip_type_marker(p[ignoreLineCount+1],cfg),cfg.contextFormat)))
    with contextlib.redirect_stdout(sys.stderr): preds=classify(cfg,[r[2] for r in rows])
    de=[(g,pr) for (s,g,_),pr in zip(rows,preds) if de_only(s)]
    at=[(g,pr) for (s,g,_),pr in zip(rows,preds) if at_only(s)]
    print(f"{label:18} | {acc(de)*100:5.1f}/{macro_f1(de)*100:5.1f}            | {acc(at)*100:5.1f}/{macro_f1(at)*100:5.1f}")
