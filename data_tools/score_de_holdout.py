"""Score world models + shipped references on the domain-disjoint German holdout.

testing-de-holdout.txt = 16,113 fields / 2,479 forms / 2,279 domains, terra-labeled,
no domain shared with training-world.txt.

CONTAMINATION: fzlng (v0.3.5) and ncrm9 trained on 100% of the terra German corpus,
so their numbers here are an UPPER BOUND, not a fair comparison. tlt5d (v0.3.4) and
all -world* locals never saw these forms.
"""
import sys, os, io, zipfile, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))
import torch
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context,
                        _triple_classify, fieldNamesCloseDict)
from build_dataset import load_field_types
namespace(None)
FT = load_field_types("dotraining.py"); inv = {v: k for k, v in FT.items()}
ADDR = {"street-address","address-line1","address-line2","address-line3","address-housenumber",
        "address-level1","address-level2","address-level3","postal-code","country","country-name"}
NAME = {"name","given-name","family-name","additional-name","name-prefix","name-suffix"}

rows=[]
for line in open("testing-de-holdout.txt",encoding="utf-8"):
    p=line.rstrip("\n").split(",")
    if len(p)<4: continue
    g=inv.get(int(p[2]))
    if g is None: continue
    rows.append((p[0],g,",".join(p[3:])))
print(f"DE holdout rows {len(rows)} forms {len(set(r[0] for r in rows))}", file=sys.stderr)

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

MODELS=[("world 4L top2 13k vocab =13.0MB *SHIP", lambda: cfg_local("-world13a4Ltop2",4,2)),
        ("world 3L top2 16,875    =12.7MB",       lambda: cfg_local("-worldtiny3Ltop2",3,2)),
        ("world 4L top2 27k vocab =18.4MB",       lambda: cfg_local("-worldsmall4Ltop2",4,2)),
        ("world 4L top2 40k vocab =23.7MB",       lambda: cfg_local("-worldlocal4L",4,2)),
        ("world 4L EVEN 40k vocab",               lambda: cfg_local("-worldlocal4Leven",4,0)),
        ("world 5L top2 40k vocab",               lambda: cfg_local("-worldlocal5L",5,2)),
        ("tlt5d v0.3.4 shipped multi (CLEAN ref)",lambda: cfg_remote("tlt5d")),
        ("fzlng v0.3.5 shipped de  (CONTAM 100%)",lambda: cfg_remote("fzlng")),
        ("ncrm9 5L top2 +multi     (CONTAM 100%)",lambda: cfg_remote("ncrm9"))]

f=lambda x: f"{x*100:.1f}" if x is not None else "-"
print(f"\nGERMAN HELD-OUT, domain-disjoint from training-world (n={len(rows)} fields, "
      f"{len(set(r[0] for r in rows))} forms) — acc/close/macroF1")
print(f"{'model':40} | {'all':>18} | {'ADDR flds':>10} | {'NAME flds':>10}")
print("-"*92)
for label, mk in MODELS:
    try:
        cfg=mk()
        texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
        with contextlib.redirect_stdout(sys.stderr):
            preds=[x["label"] for x in _triple_classify(texts,cfg)]
        al=stats([(g,p) for (_,g,_),p in zip(rows,preds)])
        ad=stats([(g,p) for (_,g,_),p in zip(rows,preds) if g in ADDR])
        nm=stats([(g,p) for (_,g,_),p in zip(rows,preds) if g in NAME])
        print(f"{label:40} | {f(al[0])}/{f(al[1])}/{f(al[2])} | "
              f"{f(ad[0])}(n{ad[3]}) | {f(nm[0])}(n{nm[3]})", flush=True)
    except Exception as e:
        print(f"{label:40} | FAILED {repr(e)[:60]}", flush=True)
