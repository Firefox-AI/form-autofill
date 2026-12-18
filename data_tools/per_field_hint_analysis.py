"""Per-field-type comparison of a HINT model vs a NO-HINT model on the test set.

Goal: see which classes the regex-hint regime helps vs hurts at full data, to tune
build_dataset.DEFAULT_HINT_SUPPRESS. For each gold class we report recall (own-field
classification) and for each predicted class precision (over-firing). A class where
the no-hint model is clearly better is a candidate to SUPPRESS; where the hint model
is clearly better, keep hinting.

Each model is evaluated on its OWN test representation (testing-ende.txt for hint,
testing-endenohint.txt for no-hint) via its run's data_variant.

Usage: .venv/bin/python data_tools/per_field_hint_analysis.py <hint_rid> <nohint_rid> [--slice en|de|all]
"""
import sys, os, io, zipfile, contextlib, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from collections import Counter
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device)
from build_dataset import SUPPORTED_FIELDS, DEFAULT_HINT_SUPPRESS
from transformers import pipeline

namespace("production:autofillflow-0-egrc")
ap = argparse.ArgumentParser()
ap.add_argument("hint_rid"); ap.add_argument("nohint_rid")
ap.add_argument("--slice", default="all", choices=["all", "en", "de"])
ap.add_argument("--min-support", type=int, default=10)
args = ap.parse_args()

langmap = json.load(open("data/cc_lang_map.json"))
en_cc = {k for k, v in langmap.items() if v == "en"}
def is_en(s): return classify_locale(s)[2] or (s.startswith("CC_") and s in en_cc)
def is_de(s): return classify_locale(s)[1] in ("de", "at") or s.startswith("DE_")
def keep(s):
    return True if args.slice == "all" else (is_en(s) if args.slice == "en" else is_de(s))

def pull_cfg(rid):
    r = Run(f"AutofillFlow/argo-autofillflow-{rid}"); d = r["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format", "bb"),
        dataVariant=g("data_variant", "-ende"), encoderLayers=g("encoder_layers", 0),
        headInteractions=g("head_interactions", False), headProjDim=g("head_proj_dim", 0),
        headConcatCurrent=g("head_concat_current", True), headFullCurrent=g("head_full_current", False),
        numHeads=g("num_heads", 1), windowSize=g("window_size", 3),
        windowFusion=g("window_fusion", "attention"), pooling=g("pooling", "cls"),
        numFolds=g("num_folds", 0), foldIndex=g("fold_index", 0), modelSuffix=f"lc-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf:
            zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

def preds_on_test(cfg):
    rows = []
    for line in open(dataset_path("testing" + cfg.dataVariant + ".txt"), encoding="utf-8"):
        p = line.rstrip("\n").split(",", ignoreLineCount + 1)
        if len(p) < ignoreLineCount + 2 or not keep(p[0]):
            continue
        rows.append((p[0], fieldTypesReversedDict[int(p[ignoreLineCount])],
                     reformat_context(strip_type_marker(p[ignoreLineCount + 1], cfg), cfg.contextFormat)))
    with contextlib.redirect_stdout(sys.stderr):
        if cfg.contextFormat == "triple":
            out = [x["label"] for x in _triple_classify([r[2] for r in rows], cfg)]
        else:
            clf = pipeline("text-classification", model=cfg.saveModelDir, truncation=True,
                           max_length=512, device=select_device())
            out = [x["label"] for x in clf([r[2] for r in rows], truncation=True, batch_size=64)]
    return [(r[1], p) for r, p in zip(rows, out)]   # (gold, pred)

ch = pull_cfg(args.hint_rid); cn = pull_cfg(args.nohint_rid)
print(f"hint={args.hint_rid} ({ch.dataVariant})  nohint={args.nohint_rid} ({cn.dataVariant})  slice={args.slice}",
      file=sys.stderr, flush=True)
H = preds_on_test(ch); N = preds_on_test(cn)
assert [g for g, _ in H] == [g for g, _ in N], "row misalignment between the two test files"
golds = [g for g, _ in H]

def stats(pairs):   # per class: support, tp(recall num), pred_count(precision den)
    sup, tp, predc = Counter(), Counter(), Counter()
    for g, p in pairs:
        sup[g] += 1; predc[p] += 1
        if g == p: tp[g] += 1
    return sup, tp, predc
sH, tpH, pcH = stats(H); sN, tpN, pcN = stats(N)

classes = sorted(set(sH) | set(sN), key=lambda c: -sH.get(c, 0))
rows = []
for c in classes:
    sup = sH.get(c, 0)
    if sup < args.min_support:
        continue
    rH = tpH[c] / sup; rN = tpN[c] / sup
    preH = tpH[c] / pcH[c] if pcH[c] else 0.0
    preN = tpN[c] / pcN[c] if pcN[c] else 0.0
    f1H = 2*preH*rH/(preH+rH) if (preH+rH) else 0.0
    f1N = 2*preN*rN/(preN+rN) if (preN+rN) else 0.0
    rows.append((c, sup, rH, rN, rN-rH, preH, preN, preN-preH, f1N-f1H))

supp = lambda c: "SUP" if c in DEFAULT_HINT_SUPPRESS else ("   " if c in SUPPORTED_FIELDS else "unL")
print(f"\nPER-FIELD hint vs no-hint on TEST (slice={args.slice}). dRecall/dPrec/dF1 = nohint - hint "
      f"(POSITIVE => no-hint better => hint HURTS). flag: SUP=already suppressed, unL=unsupported class")
print(f"{'field':22} {'fl':3} {'n':>4} | {'rec_H':>6} {'rec_N':>6} {'dRec':>6} | {'prc_H':>6} {'prc_N':>6} {'dPrc':>6} | {'dF1':>6}")
print("-"*96)
for c, sup, rH, rN, dR, pH, pN, dP, dF in sorted(rows, key=lambda x: x[8], reverse=True):
    print(f"{c:22} {supp(c):3} {sup:>4} | {rH:6.3f} {rN:6.3f} {dR:+6.3f} | {pH:6.3f} {pN:6.3f} {dP:+6.3f} | {dF:+6.3f}")
print("\nReading: large +dF1 (no-hint better) among NON-suppressed = candidate to ADD to DEFAULT_HINT_SUPPRESS;")
print("large -dF1 (hint better) = keep hinting (ensure NOT suppressed). Own-hint is the dominant per-field signal,")
print("but neighbor hints also move things -> treat as directional, confirm the top movers.")
