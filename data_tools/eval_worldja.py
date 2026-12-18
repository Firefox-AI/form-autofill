"""Full regression suite: new Japanese-aware model vs the previous ship candidate
and the shipped v0.3.4, across every held-out slice we have.

JP CAVEAT: all 755 mined Japanese forms went into training (the 20k cap never bound
on jp's 6,423 rows), so the only CLEAN Japanese is testing-world's 82 rows / 4 forms.
Thin -- reported with that caveat, not as a verdict.
"""
import sys, os, io, zipfile, contextlib, collections, math, random
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, _triple_classify,
                        classify_locale, fieldNamesCloseDict, ENGLISH_LOCALES)
from build_dataset import load_field_types
namespace(None)
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
EN={l.lower() for l in ENGLISH_LOCALES}|{"en"}; DEF={"de","at","ch"}
ADDR={"street-address","address-line1","address-line2","address-line3","address-housenumber",
      "address-level1","address-level2","address-level3","postal-code","country","country-name"}
leak=set(l.split(",",1)[0] for l in open("training-world-ja2.txt",encoding="utf-8"))

def load(p, drop=False, keep=None):
    out=[]
    for line in open(p,encoding="utf-8"):
        q=line.rstrip("\n").split(",")
        if len(q)<4: continue
        if drop and q[0] in leak: continue
        lg=classify_locale(q[0])[1]
        if keep and not keep(lg): continue
        g=inv.get(int(q[2]))
        if g: out.append((q[0],g,",".join(q[3:])))
    return out

SETS={
 "DE holdout (16k, domain-disjoint)": load("testing-de-holdout.txt"),
 "PL held-out":                        load("testing-pl.txt"),
 "TAIL (world, non en/de/pl)":         load("testing-world.txt",True,lambda l:l not in EN|DEF|{"pl"}),
 "TAIL-GOLD (1092 forms)":             load("testing-tailgold-hint.txt"),
 "EN (world)":                         load("testing-world.txt",True,lambda l:l in EN),
 "JP HOLDOUT (951, 101 forms, 62 dom)": load("testing-ja.txt"),
 "JP (world, tiny, 3 forms)":          load("testing-world.txt",True,lambda l:l in ("jp","ja")),
}
for k,v in SETS.items(): print(f"{k}: {len(v)} rows / {len(set(r[0] for r in v))} forms", file=sys.stderr)

def cfg_local(suffix,layers,keep_top,variant="-world"):
    return Config(modelName=f"output-models/autofill-tiny-all{suffix}-fold0of20",
        dataVariant=variant,contextFormat="triple",headInteractions=True,encoderLayers=layers,
        keepTopLayers=keep_top,windowSize=3,windowFusion="attention",pooling="cls",
        numFolds=20,foldIndex=0,modelSuffix=suffix)
def cfg_remote(rid):
    d=Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data; g=lambda k,dv=None:getattr(d,k,dv)
    c=Config(modelName=g("model_name"),contextFormat=g("context_format","bb"),dataVariant=g("data_variant","-ende"),
        encoderLayers=g("encoder_layers",0),keepTopLayers=g("keep_top_layers",0),
        headInteractions=g("head_interactions",False),headProjDim=g("head_proj_dim",0),numHeads=g("num_heads",1),
        windowSize=g("window_size",3),windowFusion=g("window_fusion","attention"),pooling=g("pooling","cls"),modelSuffix=f"sw-{rid}")
    if not os.path.isdir(c.saveModelDir):
        os.makedirs(c.saveModelDir,exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(c.saveModelDir)
    c.modelName=c.saveModelDir
    return c
MODELS=[("NEW ja-holdout 4L/14.6k",      lambda: cfg_local("-worldja2-4Ltop2",4,2,"-world-ja2")),
        ("OLD ship 4L/13.0k",            lambda: cfg_local("-world13a4Ltop2",4,2)),
        ("tlt5d v0.3.4 shipped",         lambda: cfg_remote("tlt5d"))]
OK={}
for n,mk in MODELS:
    cfg=mk(); OK[n]={}
    for sn,rows in SETS.items():
        texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
        with contextlib.redirect_stdout(sys.stderr):
            pr=[x["label"] for x in _triple_classify(texts,cfg)]
        OK[n][sn]=[p==g for (_,g,_),p in zip(rows,pr)]
    print(f"[{n}] done", file=sys.stderr, flush=True)

names=[n for n,_ in MODELS]
rng=random.Random(20261207)
print(f"\n{'slice':36} " + "".join(f"{n[:22]:>24}" for n in names))
print("-"*(36+24*len(names)))
for sn,rows in SETS.items():
    cells=[f"{100*sum(OK[n][sn])/len(rows):.1f}%" for n in names]
    print(f"{sn:36} " + "".join(f"{c:>24}" for c in cells))
print("\nform-clustered bootstrap, NEW minus OLD (95% CI):")
for sn,rows in SETS.items():
    byform=collections.defaultdict(list)
    for i,(s,_,_) in enumerate(rows): byform[s].append(i)
    forms=list(byform); d=[]
    for _ in range(2000):
        idx=[i for f in (rng.choice(forms) for _ in forms) for i in byform[f]]
        d.append(100*(sum(OK[names[0]][sn][i] for i in idx)-sum(OK[names[1]][sn][i] for i in idx))/len(idx))
    d.sort(); lo,hi=d[50],d[1949]
    base=100*(sum(OK[names[0]][sn])-sum(OK[names[1]][sn]))/len(rows)
    tag="WIN" if lo>0 else ("REGRESSION" if hi<0 else "ns")
    print(f"  {sn:36} {base:+6.1f}pp  [{lo:+5.1f},{hi:+5.1f}]  {tag}")
