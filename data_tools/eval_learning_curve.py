"""Learning-curve eval: accuracy vs training-data fraction.

For each (label, run-id) pair, pull the trained model from the Argo run and report
ENGLISH-slice accuracy on two held-out sets that are IDENTICAL across fractions:
  - val   = fold-0 held-out rows of training-ende.txt (train_fraction thins only
            the train folds, so fold 0 is the same rows for every run)
  - test  = testing-ende.txt
Two dimensions per set: 'overall' (all EN rows) and 'address' (EN rows whose GOLD
is a core postal-address field). English = classify_locale OR CC page langdetect=en.

Usage:
  .venv/bin/python data_tools/eval_learning_curve.py 100:b44w7 75:9cpvn 50:gjbn6 25:n6v4v
Prints a table (fraction x set x dimension) ready to plot.
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device, fold_of)
from transformers import pipeline

namespace("production:autofillflow-0-egrc")

ADDRESS_CORE = {"street-address", "address-line1", "address-line2", "address-line3",
                "address-housenumber", "address-level1", "address-level2",
                "address-level3", "postal-code", "country", "country-name"}

langmap = json.load(open("data/cc_lang_map.json"))
en_cc = {k for k, v in langmap.items() if v == "en"}
def is_english(src):
    return classify_locale(src)[2] or (src.startswith("CC_") and src in en_cc)

def load_rows(path):
    rows = []
    for line in open(dataset_path(path), encoding="utf-8"):
        p = line.rstrip("\n").split(",", ignoreLineCount + 1)
        if len(p) < ignoreLineCount + 2:
            continue
        rows.append((p[0], fieldTypesReversedDict[int(p[ignoreLineCount])],
                     p[ignoreLineCount + 1]))
    return rows

def pull_cfg(rid):
    r = Run(f"AutofillFlow/argo-autofillflow-{rid}")
    d = r["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(
        modelName=g("model_name"), contextFormat=g("context_format", "bb"),
        dataVariant=g("data_variant", "-ende"), encoderLayers=g("encoder_layers", 0),
        headInteractions=g("head_interactions", False), headProjDim=g("head_proj_dim", 0),
        headConcatCurrent=g("head_concat_current", True), headFullCurrent=g("head_full_current", False),
        numHeads=g("num_heads", 1), windowSize=g("window_size", 3),
        windowFusion=g("window_fusion", "attention"), pooling=g("pooling", "cls"),
        closeLabelEps=g("close_label_eps", 0.0),
        numFolds=g("num_folds", 0), foldIndex=g("fold_index", 0), foldSeed=g("fold_seed", 20261106),
        groupByDomain=g("group_by_domain", False), modelSuffix=f"lc-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf:
            zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir   # triple tokenizer must come from the model dir
    return cfg

def classify(cfg, texts):
    with contextlib.redirect_stdout(sys.stderr):
        if cfg.contextFormat == "triple":
            return [x["label"] for x in _triple_classify(texts, cfg)]
        clf = pipeline("text-classification", model=cfg.saveModelDir, truncation=True,
                       max_length=512, device=select_device())
        return [x["label"] for x in clf(texts, truncation=True, batch_size=64)]

def acc(rows, preds):
    o = [0, 0]; a = [0, 0]
    for (src, gold, _), pred in zip(rows, preds):
        if not is_english(src):
            continue
        ok = int(gold == pred)
        o[0] += ok; o[1] += 1
        if gold in ADDRESS_CORE:
            a[0] += ok; a[1] += 1
    return o, a

pairs = [tuple(a.split(":", 1)) for a in sys.argv[1:]]

results = {}
for frac, rid in pairs:
    cfg = pull_cfg(rid)
    # Derive data files from the run's OWN data_variant so hinted (-ende) and
    # no-hint (-endenohint) sweeps each evaluate on their matching representation.
    train_rows = load_rows("training" + cfg.dataVariant + ".txt")   # fold-0 slice = val
    test_rows = load_rows("testing" + cfg.dataVariant + ".txt")
    val = [r for r in train_rows if fold_of(r[0], cfg) == cfg.foldIndex]
    print(f"[{frac}% {rid}] val fold-{cfg.foldIndex} rows {len(val)}, test rows {len(test_rows)}",
          file=sys.stderr, flush=True)
    vo, va = acc(val, classify(cfg, [reformat_context(strip_type_marker(r[2], cfg), cfg.contextFormat) for r in val]))
    to, ta = acc(test_rows, classify(cfg, [reformat_context(strip_type_marker(r[2], cfg), cfg.contextFormat) for r in test_rows]))
    results[frac] = {"val_overall": vo, "val_address": va, "test_overall": to, "test_address": ta}

cols = ["val_overall", "val_address", "test_overall", "test_address"]
print("\nENGLISH-slice accuracy vs training fraction")
print(f"{'frac':>6} | " + " | ".join(f"{c:>16}" for c in cols))
print("-" * (9 + 19 * len(cols)))
for frac, _ in pairs:
    row = results[frac]
    cells = []
    for c in cols:
        n, d = row[c]
        cells.append(f"{n/d:.4f} ({d})" if d else "n=0")
    print(f"{frac:>5}% | " + " | ".join(f"{x:>16}" for x in cells))
print("\n(address = EN rows whose GOLD is a core postal-address field; () = n)")
