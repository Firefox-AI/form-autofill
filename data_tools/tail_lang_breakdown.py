"""Per-language tail check: v1.0.0 vs v0.3.4 on every non-en/de/pl locale.

The aggregate TAIL number can hide a language-sized regression, which is the
real risk of replacing a 18.5k-vocab multilingual model with a 14.6k one. This
scores each locale separately, with a FORM-CLUSTERED bootstrap CI so the small
slices are not over-read.

Most per-language slices are tiny (a handful of forms). A language is only
called a regression when the CI excludes zero; everything else is reported as
underpowered, not as evidence of parity.
"""
import sys, os, io, zipfile, contextlib, collections, random, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, _triple_classify,
                        classify_locale, fieldNamesCloseDict, ENGLISH_LOCALES)
from build_dataset import load_field_types
namespace(None)
FT = load_field_types("dotraining.py"); inv = {v: k for k, v in FT.items()}
EN = {l.lower() for l in ENGLISH_LOCALES} | {"en"}; DEF = {"de", "at", "ch"}
leak = set(l.split(",", 1)[0] for l in open("training-world-ja2.txt", encoding="utf-8"))

def load(p, drop=False):
    out = []
    for line in open(p, encoding="utf-8"):
        q = line.rstrip("\n").split(",")
        if len(q) < 4: continue
        if drop and q[0] in leak: continue
        g = inv.get(int(q[2]))
        # TAILGOLD_<lang>_... encodes its language in the filename, but
        # classify_locale does not recognise the prefix and buckets the whole
        # set as "other". Parse it directly.
        lg = q[0].split("_")[1] if q[0].startswith("TAILGOLD_") else classify_locale(q[0])[1]
        if g: out.append((q[0], g, ",".join(q[3:]), lg))
    return out

SRC = {"world": load("testing-world.txt", True), "tailgold": load("testing-tailgold-hint.txt", False)}
for k, v in SRC.items(): print(f"{k}: {len(v)} rows", file=sys.stderr)

def cfg_local(suffix, variant):
    return Config(modelName=f"output-models/autofill-tiny-all{suffix}-fold0of20",
        dataVariant=variant, contextFormat="triple", headInteractions=True, encoderLayers=4,
        keepTopLayers=2, windowSize=3, windowFusion="attention", pooling="cls",
        numFolds=20, foldIndex=0, modelSuffix=suffix)
def cfg_remote(rid):
    d = Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data; g = lambda k, dv=None: getattr(d, k, dv)
    c = Config(modelName=g("model_name"), contextFormat=g("context_format", "bb"),
        dataVariant=g("data_variant", "-ende"), encoderLayers=g("encoder_layers", 0),
        keepTopLayers=g("keep_top_layers", 0), headInteractions=g("head_interactions", False),
        headProjDim=g("head_proj_dim", 0), numHeads=g("num_heads", 1), windowSize=g("window_size", 3),
        windowFusion=g("window_fusion", "attention"), pooling=g("pooling", "cls"), modelSuffix=f"sw-{rid}")
    if not os.path.isdir(c.saveModelDir):
        os.makedirs(c.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(c.saveModelDir)
    c.modelName = c.saveModelDir
    return c

MODELS = [("v1.0.0", lambda: cfg_local("-worldja2-4Ltop2", "-world-ja2")),
          ("v0.3.4", lambda: cfg_remote("tlt5d"))]
HIT = {}
for name, mk in MODELS:
    cfg = mk(); HIT[name] = {}
    for sk, rows in SRC.items():
        texts = [reformat_context(strip_type_marker(ml, cfg), cfg.contextFormat) for _, _, ml, _ in rows]
        with contextlib.redirect_stdout(sys.stderr):
            pr = [x["label"] for x in _triple_classify(texts, cfg)]
        HIT[name][sk] = [p == g for (_, g, _, _), p in zip(rows, pr)]
    print(f"[{name}] done", file=sys.stderr, flush=True)

rng = random.Random(20261208)
out = {"sets": {}}
for sk, rows in SRC.items():
    idx_by_lang = collections.defaultdict(list)
    for i, (_, _, _, lg) in enumerate(rows):
        if sk == "world" and lg in EN | DEF | {"pl"}: continue
        idx_by_lang[lg].append(i)
    langs = []
    for lg, idxs in sorted(idx_by_lang.items(), key=lambda kv: -len(kv[1])):
        byform = collections.defaultdict(list)
        for i in idxs: byform[rows[i][0]].append(i)
        forms = list(byform)
        a = [HIT["v1.0.0"][sk][i] for i in idxs]; b = [HIT["v0.3.4"][sk][i] for i in idxs]
        delta = 100 * (sum(a) - sum(b)) / len(idxs)
        lo = hi = None; verdict = "underpowered"
        if len(forms) >= 3:
            ds = []
            for _ in range(2000):
                bi = [i for f in (rng.choice(forms) for _ in forms) for i in byform[f]]
                ds.append(100 * (sum(HIT['v1.0.0'][sk][i] for i in bi) -
                                 sum(HIT['v0.3.4'][sk][i] for i in bi)) / len(bi))
            ds.sort(); lo, hi = round(ds[50], 1), round(ds[1949], 1)
            verdict = "win" if lo > 0 else ("REGRESSION" if hi < 0 else "ns")
        langs.append({"lang": lg, "rows": len(idxs), "forms": len(forms),
                      "new": round(100 * sum(a) / len(idxs), 1),
                      "old": round(100 * sum(b) / len(idxs), 1),
                      "delta": round(delta, 1), "ci": [lo, hi], "verdict": verdict})
    out["sets"][sk] = langs

json.dump(out, open(os.path.join(HERE, "tail_lang_breakdown.json"), "w", encoding="utf-8"), indent=1)
print("\nwrote data_tools/tail_lang_breakdown.json")
for sk, langs in out["sets"].items():
    print(f"\n=== {sk} ===")
    print(f"{'lang':6}{'rows':>7}{'forms':>7}{'v1.0.0':>9}{'v0.3.4':>9}{'delta':>8}   CI            verdict")
    for l in langs:
        ci = f"[{l['ci'][0]:+.1f},{l['ci'][1]:+.1f}]" if l['ci'][0] is not None else "    --      "
        print(f"{l['lang']:6}{l['rows']:>7}{l['forms']:>7}{l['new']:>8.1f}%{l['old']:>8.1f}%"
              f"{l['delta']:>+8.1f}   {ci:14} {l['verdict']}")
