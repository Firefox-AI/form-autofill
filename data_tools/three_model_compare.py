"""Compare 3 models on the SAME test set, sliced EN / DE / other-languages.

Models: (1) ship-candidate hinted EN+DE hybrid, (2) earlier English-only TinyBERT
(hinted), (3) the shipped multilingual hybrid. All evaluated on testing-ende.txt
(= testing-weakmulti3hint, hinted) so the forms are identical; each uses its own
context format + tokenizer. Writes three_model.json.
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, fieldTypesDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device, fieldNamesCloseDict)
from transformers import pipeline
namespace("production:autofillflow-0-egrc")

MODELS = [("Ship candidate: EN+DE hybrid (hinted)", "mpqn5"),
          ("EN+DE hybrid (NO-hint)", "vkthr"),
          ("English-only TinyBERT (hinted)", "dgkxr"),
          ("Shipped multilingual hybrid v0.3.4", "tlt5d")]
# Hinted models eval on testing-ende.txt; the no-hint model on the hint-stripped
# testing-endenohint.txt (same forms/labels/order) to avoid train/inference mismatch.
def test_file(cfg):
    return "testing-endenohint.txt" if cfg.dataVariant == "-endenohint" else "testing-ende.txt"
langmap = json.load(open("data/cc_lang_map.json")); en_cc = {k for k,v in langmap.items() if v=="en"}
def is_en(s): return bool(classify_locale(s)[2]) or (s.startswith("CC_") and s in en_cc)
def is_de(s): return classify_locale(s)[1] in ("de", "at") or s.startswith("DE_")
def slice_of(s): return "en" if is_en(s) else ("de" if is_de(s) else "other")

def is_close(g, p):  # matches dotraining: pred correct, or gold is a 'close' neighbor of pred
    return g == p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def metrics(pl):
    n = len(pl)
    if n == 0:
        return {"accuracy":None, "close":None, "f1":None, "n":0}
    corr = sum(1 for g,p in pl if g == p)
    clo = sum(1 for g,p in pl if is_close(g, p))
    f1s = []
    for c in set(g for g,_ in pl):   # macro-F1 over classes with gold support
        tp = sum(1 for g,p in pl if g==c and p==c)
        fp = sum(1 for g,p in pl if g!=c and p==c)
        fn = sum(1 for g,p in pl if g==c and p!=c)
        prec = tp/(tp+fp) if tp+fp else 0.0
        rec  = tp/(tp+fn) if tp+fn else 0.0
        f1s.append(2*prec*rec/(prec+rec) if prec+rec else 0.0)
    return {"accuracy":corr/n, "close":clo/n, "f1":(sum(f1s)/len(f1s) if f1s else 0.0), "n":n}

def pull_cfg(rid):
    r = Run(f"AutofillFlow/argo-autofillflow-{rid}"); d = r["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format","bb"),
        dataVariant=g("data_variant","-ende"), encoderLayers=g("encoder_layers",0),
        headInteractions=g("head_interactions",False), headProjDim=g("head_proj_dim",0),
        headConcatCurrent=g("head_concat_current",True), headFullCurrent=g("head_full_current",False),
        numHeads=g("num_heads",1), windowSize=g("window_size",3),
        windowFusion=g("window_fusion","attention"), pooling=g("pooling","cls"),
        modelSuffix=f"cmp-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

def load_rows(path):
    rows = []
    for line in open(dataset_path(path), encoding="utf-8"):
        p = line.rstrip("\n").split(",", ignoreLineCount+1)
        if len(p) < ignoreLineCount+2: continue
        rows.append((p[0], fieldTypesReversedDict[int(p[ignoreLineCount])], p[ignoreLineCount+1]))
    return rows

out = {"models": [], "slices": ["en","de","other"]}
for label, rid in MODELS:
    cfg = pull_cfg(rid)
    raw = load_rows(test_file(cfg))
    texts = [reformat_context(strip_type_marker(r[2], cfg), cfg.contextFormat) for r in raw]
    with contextlib.redirect_stdout(sys.stderr):
        if cfg.contextFormat == "triple":
            preds = [x["label"] for x in _triple_classify(texts, cfg)]
        else:
            clf = pipeline("text-classification", model=cfg.saveModelDir, truncation=True,
                           max_length=512, device=select_device())
            preds = [x["label"] for x in clf(texts, truncation=True, batch_size=64)]
    pairs = {sl: [] for sl in ("en","de","other")}
    for (src,gold,_),pred in zip(raw, preds):
        pairs[slice_of(src)].append((gold, pred))
    res = {sl: metrics(pairs[sl]) for sl in ("en","de","other")}
    out["models"].append({"label":label, "rid":rid, "ctx":cfg.contextFormat, "metrics":res})
    print(f"[{rid}] {label}: "+" ".join(f"{sl} acc{res[sl]['accuracy']*100:.1f}/cls{res[sl]['close']*100:.1f}/f1{res[sl]['f1']*100:.1f}"
          for sl in ("en","de","other")), file=sys.stderr, flush=True)

# Regex-heuristic baseline: the regex prediction is the leading '**hint<class>'
# token of each field in the HINTED test (hyphens stripped; suppressed classes ->
# '**hintnone'). Reverse the hyphen-strip to recover the predicted field type.
hint_rev = {name.replace("-", ""): name for name in fieldTypesDict}
def heur_pred(ml):
    t0 = ml.split(" ", 1)[0]
    if t0.startswith("**hint"):
        return hint_rev.get(t0[len("**hint"):], "other")   # 'none' -> other
    return "other"
hp = {sl: [] for sl in ("en","de","other")}
for src, gold, ml in load_rows("testing-ende.txt"):
    hp[slice_of(src)].append((gold, heur_pred(ml)))
out["heuristic"] = {sl: metrics(hp[sl]) for sl in ("en","de","other")}
print("[heuristic] "+" ".join(f"{sl} acc{out['heuristic'][sl]['accuracy']*100:.1f}/f1{out['heuristic'][sl]['f1']*100:.1f}"
      for sl in ("en","de","other")), file=sys.stderr)

json.dump(out, open("three_model.json","w"), indent=1)
print("wrote three_model.json", file=sys.stderr)
