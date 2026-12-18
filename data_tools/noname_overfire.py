"""The 13k model over-fires cc-exp on featureless inputs. How widespread?
testing-world.txt has 1,106 rows (22%) with NO field name, all gold 'other'."""
import sys, os, io, zipfile, contextlib, collections
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from metaflow import Run, namespace
from dotraining import Config, strip_type_marker, reformat_context, _triple_classify
from build_dataset import load_field_types
namespace(None)
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
print("label id 1 ==", inv.get(1))
leak=set(l.split(",",1)[0] for l in open("training-world.txt",encoding="utf-8"))
rows=[]
for line in open("testing-world.txt",encoding="utf-8"):
    q=line.rstrip("\n").split(",")
    if len(q)<4 or q[0] in leak: continue
    g=inv.get(int(q[2]))
    if g: rows.append((q[0],q[1],g,",".join(q[3:])))
nn=[i for i,r in enumerate(rows) if r[1]=="--NONE--"]
print(f"unnamed rows (leak-filtered): {len(nn)}; gold set: {set(rows[i][2] for i in nn)}")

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
for n,mk in (("SHIP 4L/13k",lambda:cfg_local("-world13a4Ltop2",4,2)),
             ("4L/40k",lambda:cfg_local("-worldlocal4L",4,2)),
             ("tlt5d v0.3.4",lambda:cfg_remote("tlt5d"))):
    cfg=mk()
    texts=[reformat_context(strip_type_marker(rows[i][3],cfg),cfg.contextFormat) for i in nn]
    with contextlib.redirect_stdout(sys.stderr):
        pr=[x["label"] for x in _triple_classify(texts,cfg)]
    c=collections.Counter(pr); ok=c["other"]
    print(f"\n{n}: correct(other) {ok}/{len(nn)} = {100*ok/len(nn):.1f}%  | top wrong: "
          + ", ".join(f"{k}={v}" for k,v in c.most_common(6) if k!="other"))
