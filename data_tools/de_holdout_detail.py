"""Per-class detail on the German holdout for the ship candidate vs shipped v0.3.4.

Accuracy on this set is inflated by 'other' (43.9% of fields), so report
non-other accuracy and the per-class F1 table too.
"""
import sys, os, io, zipfile, contextlib, collections
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from metaflow import Run, namespace
from dotraining import Config, strip_type_marker, reformat_context, _triple_classify
from build_dataset import load_field_types
namespace(None)
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
rows=[]
for line in open("testing-de-holdout.txt",encoding="utf-8"):
    p=line.rstrip("\n").split(",")
    if len(p)<4: continue
    g=inv.get(int(p[2]))
    if g: rows.append((p[0],g,",".join(p[3:])))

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

P={}
for name,mk in [("SHIP 4L/13k",lambda:cfg_local("-world13a4Ltop2",4,2)),
                ("3L/16.8k",   lambda:cfg_local("-worldtiny3Ltop2",3,2)),
                ("tlt5d v0.3.4",lambda:cfg_remote("tlt5d"))]:
    cfg=mk(); texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
    with contextlib.redirect_stdout(sys.stderr):
        P[name]=[x["label"] for x in _triple_classify(texts,cfg)]
    print(f"[{name}] predicted", file=sys.stderr, flush=True)

gold=[g for _,g,_ in rows]
print(f"\n{'model':14} | {'all acc':>8} | {'NON-other acc':>14} | {'other recall':>12} | {'other precision':>15}")
print("-"*74)
for n,pr in P.items():
    a=sum(g==p for g,p in zip(gold,pr))/len(gold)
    no=[(g,p) for g,p in zip(gold,pr) if g!="other"]
    nacc=sum(g==p for g,p in no)/len(no)
    orc=sum(1 for g,p in zip(gold,pr) if g=="other" and p=="other")/sum(1 for g in gold if g=="other")
    opp=sum(1 for p in pr if p=="other")
    opr=sum(1 for g,p in zip(gold,pr) if g=="other" and p=="other")/opp if opp else 0
    print(f"{n:14} | {a*100:7.1f}% | {nacc*100:13.1f}% | {orc*100:11.1f}% | {opr*100:14.1f}%")

cnt=collections.Counter(gold)
print(f"\nper-class recall (n>=40)   {'  '.join(f'{k:>13}' for k in P)}")
for c,n in cnt.most_common():
    if n<40: continue
    line=f"{c:24} n={n:<5}"
    for k,pr in P.items():
        r=sum(1 for g,p in zip(gold,pr) if g==c and p==c)/n
        line+=f"{r*100:13.1f}%  "
    print(line)
