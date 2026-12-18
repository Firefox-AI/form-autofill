"""Paired McNemar: ship candidate vs fzlng on the clean-for-both German slice,
and on the 'double-clean' subset that is ALSO domain-disjoint from fzlng's own
training fold (fzlng used group_by_domain=False, so 31% of its val-fold German
forms share a domain with its training data)."""
import sys, os, io, zipfile, contextlib, hashlib, json, math
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from metaflow import Run, namespace
from dotraining import Config, strip_type_marker, reformat_context, _triple_classify, classify_locale
from build_dataset import load_field_types
namespace(None)
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
dom=json.load(open("de_domain_map.json",encoding="utf-8"))
fold_of=lambda s: int(hashlib.md5(f"20261106:{s}".encode()).hexdigest(),16)%20

# fzlng's TRAINING-fold domains (folds 1..19 of training-ende)
fz_tr_doms={dom[s] for s in {l.split(",",1)[0] for l in open("training-ende.txt",encoding="utf-8")}
            if fold_of(s)!=0 and s in dom}

rows=[]
for line in open("fzlng-valfold-de-clean.txt",encoding="utf-8"):
    q=line.rstrip("\n").split(",")
    if len(q)<4: continue
    g=inv.get(int(q[2]))
    if g: rows.append((q[0],g,",".join(q[3:])))
dbl=[i for i,(s,_,_) in enumerate(rows) if dom.get(s) not in fz_tr_doms]
print(f"clean-for-both: {len(rows)} rows; double-clean (also not an fzlng training domain): "
      f"{len(dbl)} rows / {len({rows[i][0] for i in dbl})} forms", file=sys.stderr)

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

P={}
for n,mk in (("SHIP",lambda:cfg_local("-world13a4Ltop2",4,2)),("fzlng",lambda:cfg_remote("fzlng"))):
    cfg=mk(); texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
    with contextlib.redirect_stdout(sys.stderr):
        P[n]=[x["label"] for x in _triple_classify(texts,cfg)]

def mcnemar(idx,tag):
    b=sum(1 for i in idx if P["SHIP"][i]==rows[i][1] and P["fzlng"][i]!=rows[i][1])
    c=sum(1 for i in idx if P["SHIP"][i]!=rows[i][1] and P["fzlng"][i]==rows[i][1])
    n=len(idx)
    a1=sum(1 for i in idx if P["SHIP"][i]==rows[i][1])/n
    a2=sum(1 for i in idx if P["fzlng"][i]==rows[i][1])/n
    chi=(abs(b-c)-1)**2/(b+c) if b+c else 0
    p=math.erfc(math.sqrt(chi/2)) if b+c else 1.0
    se=math.sqrt(b+c)/n
    print(f"\n{tag}  n={n}")
    print(f"  SHIP {a1*100:.1f}%   fzlng {a2*100:.1f}%   gap {(a2-a1)*100:+.1f}pp  (paired SE {se*100:.1f}pp)")
    print(f"  discordant: SHIP-only-right={b}  fzlng-only-right={c}   McNemar chi2={chi:.2f}  p={p:.3f}"
          f"   -> {'SIGNIFICANT' if p<0.05 else 'NOT significant'}")
mcnemar(range(len(rows)), "CLEAN FOR BOTH (world forms+domains removed)")
mcnemar(dbl, "DOUBLE-CLEAN (also no fzlng training domain)")
