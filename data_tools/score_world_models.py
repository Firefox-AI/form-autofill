"""Score the local -world models (and reference models) on Polish + German held-out.

Slices:
  PL   testing-pl.txt           (domain-grouped Polish held-out, 0 leakage)
  DE   testing-ende.txt de+at   (the German markets)
  EN   testing-ende.txt en
  ALL  testing-ende.txt whole
Forms present in training-world.txt are EXCLUDED from the ende slices (5 leaked forms).

Local models are loaded from output-models/ by their modelSuffix; reference models are
pulled from Metaflow by run id.
Usage: .venv/bin/python -I data_tools/score_world_models.py
"""
import sys, os, io, zipfile, contextlib, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))
import torch, torch.nn.functional as F
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, classify_locale,
                        _triple_classify, fieldNamesCloseDict)
from build_dataset import load_field_types
namespace(None)
FT = load_field_types("dotraining.py"); inv = {v: k for k, v in FT.items()}
ADDR = {"street-address","address-line1","address-line2","address-line3","address-housenumber",
        "address-level1","address-level2","address-level3","postal-code","country","country-name"}

leak = set(l.split(",",1)[0] for l in open("training-world.txt",encoding="utf-8"))

def load(path, drop_leak):
    out=[]
    for line in open(path,encoding="utf-8"):
        p=line.rstrip("\n").split(",")
        if len(p)<4: continue
        src=p[0]
        if drop_leak and src in leak: continue
        g=inv.get(int(p[2]))
        if g is None: continue
        out.append((src,g,",".join(p[3:])))
    return out

pl   = load("testing-pl.txt", False)
ende = load("testing-ende.txt", True)
de   = [r for r in ende if classify_locale(r[0])[1] in ("de","at")]
en   = [r for r in ende if classify_locale(r[0])[1]=="en"]
print(f"PL {len(pl)} | ende {len(ende)} (DE {len(de)}, EN {len(en)})", file=sys.stderr)

is_close=lambda g,p: g==p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def stats(pairs):
    n=len(pairs)
    if not n: return (None,None,None,0)
    corr=sum(g==p for g,p in pairs); clo=sum(is_close(g,p) for g,p in pairs); fs=[]
    for c in set(g for g,_ in pairs):
        tp=sum(1 for g,p in pairs if g==c and p==c)
        fp=sum(1 for g,p in pairs if g!=c and p==c)
        fn=sum(1 for g,p in pairs if g==c and p!=c)
        pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0
        fs.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return (corr/n, clo/n, sum(fs)/len(fs) if fs else 0, n)

def cfg_local(suffix, layers, keep_top):
    return Config(modelName=f"output-models/autofill-tiny-all{suffix}-fold0of20",
                  dataVariant="-world", contextFormat="triple", headInteractions=True,
                  encoderLayers=layers, keepTopLayers=keep_top, windowSize=3,
                  windowFusion="attention", pooling="cls", numFolds=20, foldIndex=0,
                  modelSuffix=suffix)

def cfg_remote(rid):
    d=Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g=lambda k,dv=None: getattr(d,k,dv)
    c=Config(modelName=g("model_name"), contextFormat=g("context_format","bb"),
        dataVariant=g("data_variant","-ende"), encoderLayers=g("encoder_layers",0),
        keepTopLayers=g("keep_top_layers",0), headInteractions=g("head_interactions",False),
        headProjDim=g("head_proj_dim",0), numHeads=g("num_heads",1), windowSize=g("window_size",3),
        windowFusion=g("window_fusion","attention"), pooling=g("pooling","cls"),
        modelSuffix=f"sw-{rid}")
    if not os.path.isdir(c.saveModelDir):
        os.makedirs(c.saveModelDir,exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(c.saveModelDir)
    c.modelName=c.saveModelDir
    return c

def predict(cfg, rows):
    texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
    with contextlib.redirect_stdout(sys.stderr):
        return [x["label"] for x in _triple_classify(texts,cfg)]

MODELS=[("world 4L top2 [0,9,10,11]  LOCAL", lambda: cfg_local("-worldlocal4L",4,2)),
        ("world 4L EVEN [0,4,7,11]   LOCAL", lambda: cfg_local("-worldlocal4Leven",4,0)),
        ("world 4L top2 SMALL 27k vocab   ", lambda: cfg_local("-worldsmall4Ltop2",4,2)),
        ("world 3L top2 TINY 16,875 =12.7MB", lambda: cfg_local("-worldtiny3Ltop2",3,2)),
        ("world 4L top2 13k vocab   =13.0MB", lambda: cfg_local("-world13a4Ltop2",4,2)),
        ("world 5L top2 [0,4,9,10,11] LOCAL", lambda: cfg_local("-worldlocal5L",5,2)),
        ("ncrm9  5L top2 +multi (ref)",       lambda: cfg_remote("ncrm9")),
        ("tlt5d  v0.3.4 shipped (ref)",       lambda: cfg_remote("tlt5d")),
        ("fzlng  v0.3.5 shipped de (ref)",    lambda: cfg_remote("fzlng"))]

f=lambda x: f"{x*100:.1f}" if x is not None else "-"
print(f"\n{'model':36} | {'PL all':>16} | {'PL ADDR':>11} | {'DE (n'+str(len(de))+')':>16} | {'EN (n'+str(len(en))+')':>12} | {'ende all':>12}")
print("-"*122)
for label, mk in MODELS:
    try:
        cfg=mk()
        pp=predict(cfg,pl); ee=predict(cfg,ende)
        pl_all=stats([(g,p) for (_,g,_),p in zip(pl,pp)])
        pl_ad =stats([(g,p) for (_,g,_),p in zip(pl,pp) if g in ADDR])
        idx={id(r):p for r,p in zip(ende,ee)}
        de_s=stats([(r[1],idx[id(r)]) for r in de])
        en_s=stats([(r[1],idx[id(r)]) for r in en])
        al_s=stats([(g,p) for (_,g,_),p in zip(ende,ee)])
        print(f"{label:36} | {f(pl_all[0])}/{f(pl_all[1])}/{f(pl_all[2])} | {f(pl_ad[0]):>11} | "
              f"{f(de_s[0])}/{f(de_s[1])}/{f(de_s[2])} | {f(en_s[0]):>12} | {f(al_s[0]):>12}", flush=True)
    except Exception as e:
        print(f"{label:36} | FAILED {repr(e)[:60]}", flush=True)
print("\n(acc/close/macroF1 where three numbers shown; ende slices exclude 5 leaked forms)")
