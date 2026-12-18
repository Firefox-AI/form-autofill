"""HP sweep comparison for the GE hybrid: 5 configs on their 5% val + the test set.
Reports EN / DE / all overall accuracy so we can see whether lr7e-5/b32 is optimal.
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, fold_of)
namespace("production:autofillflow-0-egrc")

RUNS = [("lr7e-5 b32 (ship)","nfxqd"), ("lr5e-5 b32","fzlng"), ("lr1e-4 b32","2jgfz"),
        ("lr7e-5 b16","v8sj6"), ("lr1e-4 b64","2lfkf")]
lm = json.load(open("data/cc_lang_map.json")); en_cc = {k for k,v in lm.items() if v=="en"}
is_en = lambda s: bool(classify_locale(s)[2]) or (s.startswith("CC_") and s in en_cc)
is_de = lambda s: classify_locale(s)[1] in ("de", "at") or s.startswith("DE_")

def pull_cfg(rid):
    d = Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format","bb"),
        dataVariant=g("data_variant","-ende"), encoderLayers=g("encoder_layers",0),
        headInteractions=g("head_interactions",False), headProjDim=g("head_proj_dim",0),
        headConcatCurrent=g("head_concat_current",True), headFullCurrent=g("head_full_current",False),
        numHeads=g("num_heads",1), windowSize=g("window_size",3),
        windowFusion=g("window_fusion","attention"), pooling=g("pooling","cls"),
        closeLabelEps=g("close_label_eps",0.0),
        numFolds=g("num_folds",0), foldIndex=g("fold_index",0), foldSeed=g("fold_seed",20261106),
        modelSuffix=f"hp-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

def rows(path, cfg, val_only):
    out=[]
    for line in open(dataset_path(path), encoding="utf-8"):
        p=line.rstrip("\n").split(",", ignoreLineCount+1)
        if len(p)<ignoreLineCount+2: continue
        if val_only and fold_of(p[0],cfg)!=cfg.foldIndex: continue
        out.append((p[0], fieldTypesReversedDict[int(p[ignoreLineCount])],
                    reformat_context(strip_type_marker(p[ignoreLineCount+1],cfg), cfg.contextFormat)))
    return out

def accs(triples, preds):
    m={"all":[0,0],"en":[0,0],"de":[0,0]}
    for (src,g,_),p in zip(triples,preds):
        ok=int(g==p); m["all"][0]+=ok; m["all"][1]+=1
        if is_en(src): m["en"][0]+=ok; m["en"][1]+=1
        if is_de(src): m["de"][0]+=ok; m["de"][1]+=1
    return {k:(c/n if n else None,n) for k,(c,n) in m.items()}

res={}
for label,rid in RUNS:
    cfg=pull_cfg(rid)
    val=rows("training"+cfg.dataVariant+".txt",cfg,True); te=rows("testing"+cfg.dataVariant+".txt",cfg,False)
    with contextlib.redirect_stdout(sys.stderr):
        vp=[x["label"] for x in _triple_classify([t[2] for t in val],cfg)]
        tp=[x["label"] for x in _triple_classify([t[2] for t in te],cfg)]
    res[label]={"val":accs(val,vp),"test":accs(te,tp),"rid":rid}
    print(f"[{rid}] {label} done", file=sys.stderr, flush=True)

def f(cell): return f"{cell[0]*100:.1f}" if cell[0] is not None else "-"
print("\nHP SWEEP — GE hybrid (5% val + test). acc %")
print(f"{'config':20} | {'val EN':>7} {'val DE':>7} {'val all':>8} | {'test EN':>8} {'test DE':>7} {'test all':>9}")
print("-"*78)
for label,rid in RUNS:
    r=res[label]
    print(f"{label:20} | {f(r['val']['en']):>7} {f(r['val']['de']):>7} {f(r['val']['all']):>8} | "
          f"{f(r['test']['en']):>8} {f(r['test']['de']):>7} {f(r['test']['all']):>9}")
n=res[RUNS[0][0]]
print(f"\n(n: val EN {n['val']['en'][1]} DE {n['val']['de'][1]} all {n['val']['all'][1]} | "
      f"test EN {n['test']['en'][1]} DE {n['test']['de'][1]} all {n['test']['all'][1]})")
