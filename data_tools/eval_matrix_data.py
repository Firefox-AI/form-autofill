"""Full results matrix: every shipped/candidate model x every held-out slice.

Writes data_tools/eval_matrix.json for build_eval_report.py. Extends
eval_worldja.py with (a) the two other shipped models, (b) close-accuracy and
macro-F1 alongside raw accuracy, (c) a form-clustered bootstrap of each model's
gap to v1.0.0.

Form-clustered, not row-level: rows cluster inside forms, so a row-level SE
badly overstates precision.
"""
import sys, os, io, zipfile, contextlib, collections, random, json, re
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
_HINT = re.compile(r"^(?:aa|bb)?\*\*hint")
strip_hints = lambda ml: " ".join(t for t in ml.split(" ") if not _HINT.match(t))

leak = set(l.split(",", 1)[0] for l in open("training-world-ja2.txt", encoding="utf-8"))

def load(p, drop=False, keep=None):
    out = []
    for line in open(p, encoding="utf-8"):
        q = line.rstrip("\n").split(",")
        if len(q) < 4: continue
        if drop and q[0] in leak: continue
        lg = classify_locale(q[0])[1]
        if keep and not keep(lg): continue
        g = inv.get(int(q[2]))
        if g: out.append((q[0], g, ",".join(q[3:])))
    return out

SETS = {
 "JP holdout":       (load("testing-ja.txt"), "Mined Japanese, domain-disjoint from training (62 domains)."),
 "DE holdout":       (load("testing-de-holdout.txt"), "German, domain-disjoint. No training domain appears here."),
 "PL held-out":      (load("testing-pl.txt"), "Polish, domain-grouped reserve; never trained on."),
 "TAIL (non en/de/pl)": (load("testing-world.txt", True, lambda l: l not in EN | DEF | {"pl"}),
                         "Everything outside the three big languages; leaked forms dropped."),
 "TAIL-GOLD":        (load("testing-tailgold-hint.txt"), "Independent hand-checked gold, 1 field per form mostly."),
 "EN (world)":       (load("testing-world.txt", True, lambda l: l in EN), "English slice of the world test set."),
 "IN-DIST (k-fold)": (load("testing-world-ja2.txt"), "The model's own k-fold test slice. Same distribution as training."),
}
for k, (v, _) in SETS.items():
    print(f"{k}: {len(v)} rows / {len(set(r[0] for r in v))} forms", file=sys.stderr)

def cfg_local(suffix, layers, keep_top, variant="-world"):
    return Config(modelName=f"output-models/autofill-tiny-all{suffix}-fold0of20",
        dataVariant=variant, contextFormat="triple", headInteractions=True, encoderLayers=layers,
        keepTopLayers=keep_top, windowSize=3, windowFusion="attention", pooling="cls",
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

# (label, release, vocab, note, factory)
MODELS = [
 ("Worldwide v1.0.0", "v1.0.0", 14596, "shipping; 4L, hinted, triple",
  lambda: cfg_local("-worldja2-4Ltop2", 4, 2, "-world-ja2")),
 ("Pre-JP candidate", "(unreleased)", 12960, "same recipe, before the Japanese mining round",
  lambda: cfg_local("-world13a4Ltop2", 4, 2)),
 ("Multilingual v0.3.4", "v0.3.4", 18473, "the model v1.0.0 replaces", lambda: cfg_remote("tlt5d")),
 ("German/EN-DE v0.3.5", "v0.3.5", 16816, "de-locale specialist", lambda: cfg_remote("fzlng")),
 ("English v0.3.6", "v0.3.6", 30522, "English-only TinyBERT, no-hint", lambda: cfg_remote("p6vn4")),
]

is_close = lambda g, p: g == p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])

def macro_f1(pairs):
    fs = []
    for c in set(g for g, _ in pairs):
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return sum(fs) / len(fs) if fs else 0

HITS = {}; PREDS = {}
for label, rel, vocab, note, mk in MODELS:
    cfg = mk()
    nohint = cfg.dataVariant.endswith("nh")
    HITS[label] = {}; PREDS[label] = {}
    for sn, (rows, _) in SETS.items():
        texts = []
        for _, _, ml in rows:
            t = strip_hints(ml) if nohint else ml
            texts.append(reformat_context(strip_type_marker(t, cfg), cfg.contextFormat))
        with contextlib.redirect_stdout(sys.stderr):
            pr = [x["label"] for x in _triple_classify(texts, cfg)]
        HITS[label][sn] = [p == g for (_, g, _), p in zip(rows, pr)]
        PREDS[label][sn] = pr
    print(f"[{label}] done (nohint={nohint})", file=sys.stderr, flush=True)

rng = random.Random(20261208)
BASE = MODELS[0][0]
out = {"sets": [], "models": [{"label": l, "release": r, "vocab": v, "note": n}
                              for l, r, v, n, _ in MODELS], "base": BASE}
for sn, (rows, desc) in SETS.items():
    entry = {"name": sn, "desc": desc, "rows": len(rows),
             "forms": len(set(r[0] for r in rows)), "cells": {}}
    byform = collections.defaultdict(list)
    for i, (s, _, _) in enumerate(rows): byform[s].append(i)
    forms = list(byform)
    boots = [[i for f in (rng.choice(forms) for _ in forms) for i in byform[f]] for _ in range(2000)]
    for label, *_ in MODELS:
        hits = HITS[label][sn]; pr = PREDS[label][sn]
        pairs = [(g, p) for (_, g, _), p in zip(rows, pr)]
        cell = {"acc": round(100 * sum(hits) / len(rows), 2),
                "close": round(100 * sum(is_close(g, p) for g, p in pairs) / len(rows), 2),
                "macro_f1": round(100 * macro_f1(pairs), 2)}
        if label != BASE:
            bh = HITS[BASE][sn]
            d = sorted(100 * (sum(bh[i] for i in idx) - sum(hits[i] for i in idx)) / len(idx) for idx in boots)
            lo, hi = d[50], d[1949]
            cell["delta"] = round(100 * (sum(bh) - sum(hits)) / len(rows), 2)
            cell["ci"] = [round(lo, 2), round(hi, 2)]
            cell["verdict"] = "win" if lo > 0 else ("loss" if hi < 0 else "ns")
        entry["cells"][label] = cell
    out["sets"].append(entry)

json.dump(out, open(os.path.join(HERE, "eval_matrix.json"), "w", encoding="utf-8"), indent=1)
print("\nwrote data_tools/eval_matrix.json")
w = max(len(s["name"]) for s in out["sets"])
print(f"\n{'slice':{w}} " + "".join(f"{m['label'][:19]:>21}" for m in out["models"]))
for s in out["sets"]:
    print(f"{s['name']:{w}} " + "".join(f"{s['cells'][m['label']]['acc']:>20.1f}%" for m in out["models"]))
