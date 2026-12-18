"""Head-to-head on fzlng's (v0.3.5) own validation fold.

  FULL   fzlng-valfold-de-full.txt  (2029 rows) — fzlng-clean; world models saw part of it
  CLEAN  fzlng-valfold-de-clean.txt ( 932 rows) — clean for BOTH (no form, no domain
                                                  shared with training-world.txt)
"""
import sys, os, io, zipfile, contextlib, math
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, _triple_classify,
                        fieldNamesCloseDict)
from build_dataset import load_field_types
namespace(None)
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
ADDR={"street-address","address-line1","address-line2","address-line3","address-housenumber",
      "address-level1","address-level2","address-level3","postal-code","country","country-name"}

def load(p):
    out=[]
    for line in open(p,encoding="utf-8"):
        q=line.rstrip("\n").split(",")
        if len(q)<4: continue
        g=inv.get(int(q[2]))
        if g: out.append((q[0],g,",".join(q[3:])))
    return out
SETS=[("FULL  de val fold (world partly saw)","fzlng-valfold-de-full.txt"),
      ("CLEAN for BOTH                      ","fzlng-valfold-de-clean.txt")]
DATA={n:load(p) for n,p in SETS}
for n,_ in SETS: print(f"{n.strip()}: {len(DATA[n])} rows", file=sys.stderr)

is_close=lambda g,p: g==p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def stats(pairs):
    n=len(pairs)
    if not n: return None
    corr=sum(g==p for g,p in pairs); clo=sum(is_close(g,p) for g,p in pairs)
    a=corr/n; se=math.sqrt(a*(1-a)/n)
    ad=[(g,p) for g,p in pairs if g in ADDR]
    adacc=sum(g==p for g,p in ad)/len(ad) if ad else None
    return (a,clo/n,se,adacc,len(ad),n)

def cfg_local(s,l,k): return Config(modelName=f"output-models/autofill-tiny-all{s}-fold0of20",
    dataVariant="-world",contextFormat="triple",headInteractions=True,encoderLayers=l,
    keepTopLayers=k,windowSize=3,windowFusion="attention",pooling="cls",numFolds=20,foldIndex=0,modelSuffix=s)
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

MODELS=[("world 4L/13k =13.0MB *SHIP", lambda: cfg_local("-world13a4Ltop2",4,2)),
        ("world 3L/16.8k =12.7MB",     lambda: cfg_local("-worldtiny3Ltop2",3,2)),
        ("world 4L/40k =23.7MB",       lambda: cfg_local("-worldlocal4L",4,2)),
        ("fzlng v0.3.5 (THIS IS ITS OWN VAL FOLD)", lambda: cfg_remote("fzlng")),
        ("tlt5d v0.3.4 shipped multi", lambda: cfg_remote("tlt5d")),
        ("ncrm9 5L top2 +multi",       lambda: cfg_remote("ncrm9"))]

hdr=f"{'model':42}"
for n,_ in SETS: hdr+=f" | {n.strip()[:30]:>30}"
print("\nfzlng v0.3.5 VALIDATION-FOLD head-to-head (German) — acc±SE / close / ADDR acc")
print(hdr); print("-"*len(hdr))
for label,mk in MODELS:
    try:
        cfg=mk(); cells=[]
        for n,_ in SETS:
            rows=DATA[n]
            texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
            with contextlib.redirect_stdout(sys.stderr):
                pr=[x["label"] for x in _triple_classify(texts,cfg)]
            a,c,se,ad,nad,nn=stats([(g,p) for (_,g,_),p in zip(rows,pr)])
            cells.append(f"{a*100:.1f}±{se*100:.1f}/{c*100:.1f}/{ad*100:.1f}" if ad is not None else f"{a*100:.1f}±{se*100:.1f}/{c*100:.1f}/-")
        print(f"{label:42} | " + " | ".join(f"{x:>30}" for x in cells), flush=True)
    except Exception as e:
        print(f"{label:42} | FAILED {repr(e)[:70]}", flush=True)
print(f"\nADDR n: full={sum(1 for _,g,_ in DATA[SETS[0][0]] if g in ADDR)}, clean={sum(1 for _,g,_ in DATA[SETS[1][0]] if g in ADDR)}")
