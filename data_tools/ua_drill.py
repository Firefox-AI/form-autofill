"""Why does the Ukraine locale collapse at 12,960 vocab (72.8%) while the same
architecture at 40,348 vocab matches v0.3.4 (95.1%)?"""
import sys, os, io, zipfile, contextlib, collections
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from transformers import AutoTokenizer
from dotraining import Config, strip_type_marker, reformat_context, _triple_classify, classify_locale
from build_dataset import load_field_types
FT=load_field_types("dotraining.py"); inv={v:k for k,v in FT.items()}
leak=set(l.split(",",1)[0] for l in open("training-world.txt",encoding="utf-8"))
rows=[]
for line in open("testing-world.txt",encoding="utf-8"):
    q=line.rstrip("\n").split(",")
    if len(q)<4 or q[0] in leak: continue
    if classify_locale(q[0])[1]!="ua": continue
    g=inv.get(int(q[2]))
    if g: rows.append((q[0],q[1],g,",".join(q[3:])))
print(f"ua rows {len(rows)} forms {len(set(r[0] for r in rows))}")
print("forms:", sorted(set(r[0] for r in rows))[:12])

def cfg_local(s,l,k): return Config(modelName=f"output-models/autofill-tiny-all{s}-fold0of20",
    dataVariant="-world",contextFormat="triple",headInteractions=True,encoderLayers=l,keepTopLayers=k,
    windowSize=3,windowFusion="attention",pooling="cls",numFolds=20,foldIndex=0,modelSuffix=s)
P={}
for n,c in (("SHIP13k",cfg_local("-world13a4Ltop2",4,2)),("40k",cfg_local("-worldlocal4L",4,2))):
    texts=[reformat_context(strip_type_marker(ml,c),c.contextFormat) for _,_,_,ml in rows]
    with contextlib.redirect_stdout(sys.stderr):
        P[n]=[x["label"] for x in _triple_classify(texts,c)]

print(f"\n{'gold':22} {'SHIP13k':22} {'40k':22} {'n':>4}")
cm=collections.Counter()
for (src,fn,g,_),a,b in zip(rows,P["SHIP13k"],P["40k"]):
    if a!=g: cm[(g,a,b)]+=1
for (g,a,b),n in cm.most_common(12):
    print(f"{g:22} {a:22} {b:22} {n:4d}")
print(f"\nSHIP13k wrong {sum(1 for (_,_,g,_),a in zip(rows,P['SHIP13k']) if a!=g)}/{len(rows)}, "
      f"40k wrong {sum(1 for (_,_,g,_),b in zip(rows,P['40k']) if b!=g)}/{len(rows)}")
# per-form breakdown: is it one bad form?
pf=collections.defaultdict(lambda:[0,0,0])
for (src,_,g,_),a,b in zip(rows,P["SHIP13k"],P["40k"]):
    pf[src][0]+=1; pf[src][1]+= (a==g); pf[src][2]+= (b==g)
print(f"\n{'form':40} {'n':>4} {'SHIP':>6} {'40k':>6}")
for s,(n,x,y) in sorted(pf.items(), key=lambda kv:(kv[1][1]/kv[1][0])):
    print(f"{s[:40]:40} {n:4d} {100*x/n:5.0f}% {100*y/n:5.0f}%")
