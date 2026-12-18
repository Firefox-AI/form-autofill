"""Is the tail regression real? Rows are clustered within forms, so a row-level
SE badly overstates precision. Cluster-bootstrap by FORM on:
  TAIL slice of testing-world.txt (non en/de/pl locales)  -- 287 forms total
  testing-tailgold-hint.txt (1,092 forms, 0 leakage)
"""
import sys, os, io, zipfile, contextlib, collections, random
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from metaflow import Run, namespace
from dotraining import Config, strip_type_marker, reformat_context, _triple_classify, classify_locale, ENGLISH_LOCALES
from build_dataset import load_field_types
namespace(None)
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
EN={l.lower() for l in ENGLISH_LOCALES}|{"en"}; DEF={"de","at","ch"}
leak=set(l.split(",",1)[0] for l in open("training-world.txt",encoding="utf-8"))

def load(p,drop,tail_only):
    out=[]
    for line in open(p,encoding="utf-8"):
        q=line.rstrip("\n").split(",")
        if len(q)<4 or (drop and q[0] in leak): continue
        if tail_only and classify_locale(q[0])[1] in EN|DEF|{"pl"}: continue
        g=inv.get(int(q[2]))
        if g: out.append((q[0],g,",".join(q[3:])))
    return out
SETS={"TAIL (testing-world, non en/de/pl)":load("testing-world.txt",True,True),
      "TAIL-GOLD (independent, 1092 forms)":load("testing-tailgold-hint.txt",False,False)}
for k,v in SETS.items(): print(f"{k}: {len(v)} rows / {len(set(r[0] for r in v))} forms", file=sys.stderr)

def cfg_local(s,l,k): return Config(modelName=f"output-models/autofill-tiny-all{s}-fold0of20",
    dataVariant="-world",contextFormat="triple",headInteractions=True,encoderLayers=l,keepTopLayers=k,
    windowSize=3,windowFusion="attention",pooling="cls",numFolds=20,foldIndex=0,modelSuffix=s)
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
MODELS=[("SHIP 4L/13k",lambda:cfg_local("-world13a4Ltop2",4,2)),
        ("4L/40k",lambda:cfg_local("-worldlocal4L",4,2)),
        ("tlt5d v0.3.4",lambda:cfg_remote("tlt5d"))]
OK={}
for n,mk in MODELS:
    cfg=mk(); OK[n]={}
    for sn,rows in SETS.items():
        texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
        with contextlib.redirect_stdout(sys.stderr):
            pr=[x["label"] for x in _triple_classify(texts,cfg)]
        OK[n][sn]=[p==g for (_,g,_),p in zip(rows,pr)]
    print(f"[{n}] done", file=sys.stderr, flush=True)

rng=random.Random(20261206)
for sn,rows in SETS.items():
    byform=collections.defaultdict(list)
    for i,(s,_,_) in enumerate(rows): byform[s].append(i)
    forms=list(byform)
    print(f"\n=== {sn} — {len(rows)} rows / {len(forms)} forms ===")
    base={n:100*sum(OK[n][sn])/len(rows) for n,_ in MODELS}
    for n,_ in MODELS: print(f"   {n:14} {base[n]:.1f}%")
    for a,b in (("SHIP 4L/13k","tlt5d v0.3.4"),("4L/40k","tlt5d v0.3.4"),("SHIP 4L/13k","4L/40k")):
        diffs=[]
        for _ in range(2000):
            idx=[i for f in (rng.choice(forms) for _ in forms) for i in byform[f]]
            na=sum(OK[a][sn][i] for i in idx); nb=sum(OK[b][sn][i] for i in idx)
            diffs.append(100*(na-nb)/len(idx))
        diffs.sort(); lo,hi=diffs[50],diffs[1949]
        d=base[a]-base[b]
        sig="significant" if (lo>0 or hi<0) else "NOT significant"
        print(f"   {a} - {b}: {d:+.1f}pp  95% CI [{lo:+.1f},{hi:+.1f}]  {sig}")
