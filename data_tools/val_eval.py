"""Validation-fold eval (bigger German sample than the 116-row test slice).

Each run is evaluated on ITS OWN held-out validation fold (fold_of(src)==fold_index),
sliced EN / DE+AT / other -> acc + macroF1, with the German val n shown. (e)'s folds
0-3 are non-overlapping 5% slices -> pooled = ~20% of German training with held-out
preds (low-noise). Cross-config runs share fold_index=0 + foldSeed so their fold-0
val-German is directly comparable.

NOTE: val is in-distribution (training-pool slice, ~30% same-domain overlap) so it is
OPTIMISTIC vs test; the bias is constant across configs/folds -> valid for comparison.
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F
from statistics import mean, pstdev
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, fieldNamesCloseDict, select_device, fold_of)
namespace("production:autofillflow-0-egrc")

E_FOLDS = [("(e) f0","mqbrx"),("(e) f2","rb6cs"),("(e) f3","jzzzl")]   # f1 8l7qm: pod deleted
XCFG = [("fzlng evenly4L","fzlng"),("(a) multi-evenly4L","cbwlr"),("(c) multi-top2-5L","ncrm9"),
        ("(f) multi-bottom2-4L","b68s2"),("(g) ende-bottom2-4L","pvhj4")]
is_en=lambda s: bool(classify_locale(s)[2]) or s.startswith("CC_") and s in EN_CC
is_de=lambda s: classify_locale(s)[1] in ("de","at") or s.startswith("DE_")
lm=json.load(open("data/cc_lang_map.json")); EN_CC={k for k,v in lm.items() if v=="en"}
sl=lambda s:"en" if is_en(s) else ("de" if is_de(s) else "other")
is_close=lambda g,p: g==p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def f1(pl):
    fs=[]
    for c in set(g for g,_ in pl):
        tp=sum(1 for g,p in pl if g==c and p==c);fp=sum(1 for g,p in pl if g!=c and p==c);fn=sum(1 for g,p in pl if g==c and p!=c)
        pr=tp/(tp+fp) if tp+fp else 0;rc=tp/(tp+fn) if tp+fn else 0;fs.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return sum(fs)/len(fs) if fs else 0
acc=lambda pl: sum(g==p for g,p in pl)/len(pl) if pl else 0
def pull_cfg(rid):
    d=Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g=lambda k,dv=None: getattr(d,k,dv)
    cfg=Config(modelName=g("model_name"),contextFormat=g("context_format","bb"),dataVariant=g("data_variant","-ende"),
        encoderLayers=g("encoder_layers",0),headInteractions=g("head_interactions",False),headProjDim=g("head_proj_dim",0),
        headConcatCurrent=g("head_concat_current",True),headFullCurrent=g("head_full_current",False),numHeads=g("num_heads",1),
        windowSize=g("window_size",3),windowFusion=g("window_fusion","attention"),pooling=g("pooling","cls"),
        numFolds=g("num_folds",0),foldIndex=g("fold_index",0),foldSeed=g("fold_seed",20261106),modelSuffix=f"val-{rid}")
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
def val_pairs(rid):
    cfg=pull_cfg(rid); rows=[]
    for line in open(dataset_path("training"+cfg.dataVariant+".txt"),encoding="utf-8"):
        p=line.rstrip("\n").split(",",ignoreLineCount+1)
        if len(p)<ignoreLineCount+2 or fold_of(p[0],cfg)!=cfg.foldIndex: continue
        rows.append((p[0],fieldTypesReversedDict[int(p[ignoreLineCount])],reformat_context(strip_type_marker(p[ignoreLineCount+1],cfg),cfg.contextFormat)))
    with contextlib.redirect_stdout(sys.stderr): preds=classify(cfg,[r[2] for r in rows])
    by={"en":[],"de":[],"other":[]}
    for (s,g,_),pr in zip(rows,preds): by[sl(s)].append((g,pr))
    return by

print("VALIDATION-FOLD eval (held-out 5% per run) — DE=de+at. acc / macroF1 (n)")
print(f"{'run':22} | {'DE val acc/F1 (n)':>24} | {'EN val acc/F1 (n)':>22}")
print("-"*76)
de_f1s=[]; pooled_de=[]
for label,rid in E_FOLDS:
    by=val_pairs(rid); de=by["de"]; en=by["en"]; de_f1s.append(f1(de)); pooled_de+=de
    print(f"{label:22} | {acc(de)*100:5.1f}/{f1(de)*100:5.1f} (n{len(de)})      | {acc(en)*100:5.1f}/{f1(en)*100:5.1f} (n{len(en)})")
print(f"(e) DE val F1 per-fold {[round(x*100,1) for x in de_f1s]}  mean {mean(de_f1s)*100:.1f} sd {pstdev(de_f1s)*100:.2f}")
print(f"{'(e) POOLED folds0-3':22} | DE acc/F1 {acc(pooled_de)*100:.1f}/{f1(pooled_de)*100:.1f} (n{len(pooled_de)})   <- big low-noise German sample")
print("\n-- cross-config, fold-0 val (same val forms) --")
for label,rid in XCFG:
    by=val_pairs(rid); de=by["de"]; en=by["en"]
    print(f"{label:22} | {acc(de)*100:5.1f}/{f1(de)*100:5.1f} (n{len(de)})      | {acc(en)*100:5.1f}/{f1(en)*100:5.1f} (n{len(en)})")
