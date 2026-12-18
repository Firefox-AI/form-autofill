"""Comprehensive eval -> results.json for the HTML report.

Evaluates all 8 learning-curve runs (hint + no-hint x 100/75/50/25%) on both the
validation fold-0 and the test set, recording every (gold, pred, src). From that it
computes accuracy for each slice (all / en / de) x dimension (overall / address /
non-address), plus per-field recall/precision/F1 for the hint-vs-no-hint 100% pair.

Usage: .venv/bin/python data_tools/eval_full_report.py
Writes report_data.json.
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from collections import Counter
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device, fold_of)
from transformers import pipeline

namespace("production:autofillflow-0-egrc")

RUNS = [  # (sweep, fraction, run_id)
    ("hint", 100, "mpqn5"), ("hint", 75, "wp52s"), ("hint", 50, "wxlmv"), ("hint", 25, "rldgh"),
    ("nohint", 100, "vkthr"), ("nohint", 75, "2grnd"), ("nohint", 50, "zgm44"), ("nohint", 25, "w6wpk"),
]
ADDRESS_CORE = {"street-address", "address-line1", "address-line2", "address-line3",
                "address-housenumber", "address-level1", "address-level2",
                "address-level3", "postal-code", "country", "country-name"}
langmap = json.load(open("data/cc_lang_map.json"))
en_cc = {k for k, v in langmap.items() if v == "en"}
def is_en(s): return bool(classify_locale(s)[2]) or (s.startswith("CC_") and s in en_cc)
def is_de(s): return classify_locale(s)[1] in ("de", "at") or s.startswith("DE_")
def in_slice(s, sl):
    if sl == "all": return True
    if sl == "en": return is_en(s)
    if sl == "de": return is_de(s)
    if sl == "tail": return (not is_en(s)) and (not is_de(s))  # neither EN nor DE
    return False
SLICES_OUT = ("all", "en", "de", "tail")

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

def rows_of(path, cfg, val_only=False):
    out = []
    for line in open(dataset_path(path), encoding="utf-8"):
        p = line.rstrip("\n").split(",", ignoreLineCount + 1)
        if len(p) < ignoreLineCount + 2:
            continue
        src = p[0]
        if val_only and fold_of(src, cfg) != cfg.foldIndex:
            continue
        out.append((src, fieldTypesReversedDict[int(p[ignoreLineCount])],
                    reformat_context(strip_type_marker(p[ignoreLineCount + 1], cfg), cfg.contextFormat)))
    return out

def classify(cfg, texts):
    with contextlib.redirect_stdout(sys.stderr):
        if cfg.contextFormat == "triple":
            return [x["label"] for x in _triple_classify(texts, cfg)]
        clf = pipeline("text-classification", model=cfg.saveModelDir, truncation=True,
                       max_length=512, device=select_device())
        return [x["label"] for x in clf(texts, truncation=True, batch_size=64)]

def acc_cell(triples):  # list of (src,gold,pred); return per slice/dim acc
    cell = {}
    for sl in SLICES_OUT:
        for dim in ("overall", "address", "nonaddress"):
            c = n = 0
            for src, gold, pred in triples:
                if not in_slice(src, sl):
                    continue
                if dim == "address" and gold not in ADDRESS_CORE:
                    continue
                if dim == "nonaddress" and gold in ADDRESS_CORE:
                    continue
                n += 1; c += int(gold == pred)
            cell[f"{sl}:{dim}"] = {"acc": (c / n if n else None), "n": n}
    return cell

results = {"runs": {}, "per_field": {}}
preds_cache = {}   # rid -> {"val":[(src,gold,pred)], "test":[...]}
for sweep, frac, rid in RUNS:
    cfg = pull_cfg(rid)
    tr = rows_of("training" + cfg.dataVariant + ".txt", cfg, val_only=True)
    te = rows_of("testing" + cfg.dataVariant + ".txt", cfg)
    print(f"[{sweep} {frac}% {rid}] val {len(tr)} test {len(te)}", file=sys.stderr, flush=True)
    vp = classify(cfg, [t[2] for t in tr]); tp = classify(cfg, [t[2] for t in te])
    val = [(t[0], t[1], p) for t, p in zip(tr, vp)]
    test = [(t[0], t[1], p) for t, p in zip(te, tp)]
    preds_cache[rid] = {"val": val, "test": test}
    results["runs"][f"{sweep}:{frac}"] = {"rid": rid, "sweep": sweep, "fraction": frac,
                                          "val": acc_cell(val), "test": acc_cell(test)}

# per-field: hint(mpqn5) vs nohint(vkthr) at 100%, on test and val, slice all
def per_field(h_triples, n_triples):
    def st(triples):
        sup, tp, pc = Counter(), Counter(), Counter()
        for _, g, p in triples:
            sup[g] += 1; pc[p] += 1
            if g == p: tp[g] += 1
        return sup, tp, pc
    sH, tpH, pcH = st(h_triples); sN, tpN, pcN = st(n_triples)
    fields = sorted(set(sH) | set(sN), key=lambda c: -sH.get(c, 0))
    rows = []
    for c in fields:
        sup = sH.get(c, 0)
        if sup == 0:
            continue
        def prf(tp, pc, s):
            r = tp[c] / s if s else 0.0; pr = tp[c] / pc[c] if pc[c] else 0.0
            f = 2*pr*r/(pr+r) if (pr+r) else 0.0
            return r, pr, f
        rH, pH, fH = prf(tpH, pcH, sup); rN, pN, fN = prf(tpN, pcN, sup)
        rows.append({"field": c, "n": sup, "rec_h": rH, "rec_n": rN,
                     "prc_h": pH, "prc_n": pN, "f1_h": fH, "f1_n": fN, "dF1": fN - fH})
    return rows
for split in ("test", "val"):
    results["per_field"][split] = per_field(preds_cache["mpqn5"][split], preds_cache["vkthr"][split])

from build_dataset import DEFAULT_HINT_SUPPRESS, SUPPORTED_FIELDS
results["meta"] = {"address_core": sorted(ADDRESS_CORE),
                   "suppressed": sorted(DEFAULT_HINT_SUPPRESS),
                   "supported": sorted(SUPPORTED_FIELDS)}
json.dump(results, open("report_data.json", "w"), indent=1)
print("wrote report_data.json", file=sys.stderr)
