"""Per-language regression check: worldwide ship candidate vs shipped v0.3.4 (tlt5d).

The worldwide model's vocab was pruned to 12,960 tokens using top-N lists for
en/de/pl ONLY (plus corpus count>=2). The risk is that tail languages (es/it/fr/
ru/gr/jp/ar/...) lost tokenizer coverage and regressed versus tlt5d's 18.5k
multilingual vocab. This checks that directly.

Sets: testing-world.txt (41 locales; 158 leaked rows excluded)
      testing-tailgold-hint.txt (1,375 rows, 0 leakage, independent gold)
"""
import sys, os, io, zipfile, contextlib, collections, math
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, _triple_classify,
                        classify_locale, fieldNamesCloseDict, ENGLISH_LOCALES)
from build_dataset import load_field_types
namespace(None)
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
EN={l.lower() for l in ENGLISH_LOCALES}|{"en"}
DEF={"de","at","ch"}

leak=set(l.split(",",1)[0] for l in open("training-world.txt",encoding="utf-8"))
def load(p, drop):
    out=[]
    for line in open(p,encoding="utf-8"):
        q=line.rstrip("\n").split(",")
        if len(q)<4: continue
        if drop and q[0] in leak: continue
        g=inv.get(int(q[2]))
        if g: out.append((q[0],g,",".join(q[3:])))
    return out
W=load("testing-world.txt",True); T=load("testing-tailgold-hint.txt",False)
print(f"world {len(W)} rows (leak-filtered) | tailgold {len(T)} rows", file=sys.stderr)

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
        ("3L/16.8k",   lambda:cfg_local("-worldtiny3Ltop2",3,2)),
        ("4L/40k",     lambda:cfg_local("-worldlocal4L",4,2)),
        ("tlt5d v0.3.4",lambda:cfg_remote("tlt5d"))]
P={}
for n,mk in MODELS:
    cfg=mk()
    P[n]={}
    for tag,rows in (("W",W),("T",T)):
        texts=[reformat_context(strip_type_marker(ml,cfg),cfg.contextFormat) for _,_,ml in rows]
        with contextlib.redirect_stdout(sys.stderr):
            P[n][tag]=[x["label"] for x in _triple_classify(texts,cfg)]
    print(f"[{n}] done", file=sys.stderr, flush=True)

names=[n for n,_ in MODELS]
def acc(idx,tag,n): 
    rows=W if tag=="W" else T
    return sum(1 for i in idx if P[n][tag][i]==rows[i][1])/len(idx) if idx else None

langs=collections.defaultdict(list)
for i,(s,_,_) in enumerate(W): langs[classify_locale(s)[1]].append(i)
tail=[i for i,(s,_,_) in enumerate(W) if classify_locale(s)[1] not in EN|DEF|{"pl"}]
enx =[i for i,(s,_,_) in enumerate(W) if classify_locale(s)[1] in EN]

print("\n=== testing-world.txt per-locale accuracy (leaked rows removed) ===")
print(f"{'locale':8} {'n':>5}  " + "  ".join(f"{n:>13}" for n in names) + "   SHIP-tlt5d")
print("-"*(16+15*len(names)+13))
def line(tag_label,idx):
    a={n:acc(idx,"W",n) for n in names}
    d=(a['SHIP 4L/13k']-a['tlt5d v0.3.4'])*100
    mark=" <<< REGRESSION" if d<-0.05 else ""
    print(f"{tag_label:8} {len(idx):5d}  " + "  ".join(f"{a[n]*100:12.1f}%" for n in names) + f"   {d:+7.1f}pp{mark}")
for lang,idx in sorted(langs.items(), key=lambda kv:-len(kv[1])):
    if len(idx)<30: continue
    line(lang,idx)
print("-"*(16+15*len(names)+13))
line("EN-fam",enx); line("TAIL",tail); line("ALL",list(range(len(W))))

print("\n=== testing-tailgold-hint.txt (independent tail gold, 0 leakage) ===")
a={n:acc(list(range(len(T))),"T",n) for n in names}
print("  " + "  ".join(f"{n} {a[n]*100:.1f}%" for n in names) +
      f"   SHIP-tlt5d {(a['SHIP 4L/13k']-a['tlt5d v0.3.4'])*100:+.1f}pp")
