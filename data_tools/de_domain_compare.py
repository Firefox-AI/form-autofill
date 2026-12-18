"""German sanity check: leaky (form-grouped) DE val vs clean (domain-grouped) DE val.

For each fraction, evaluate the matching -ende run (form-grouped folds -> DE val has
~31% same-domain leakage) and the domain-stratified run (domain-grouped folds -> DE
val leak-free) on their OWN DE validation fold, plus the shared DE test set. If the
leaky val was inflated, the clean val should sit lower while DE test stays ~same.

Usage: .venv/bin/python data_tools/de_domain_compare.py
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device, fold_of)
namespace("production:autofillflow-0-egrc")

PAIRS = [(100, "mpqn5", "zdw8m"), (50, "wxlmv", "nk5z6"), (25, "rldgh", "857vv")]
ADDRESS_CORE = {"street-address","address-line1","address-line2","address-line3",
                "address-housenumber","address-level1","address-level2","address-level3",
                "postal-code","country","country-name"}
def is_de(s): return classify_locale(s)[1] in ("de", "at") or s.startswith("DE_")

def pull_cfg(rid):
    r = Run(f"AutofillFlow/argo-autofillflow-{rid}"); d = r["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format", "bb"),
        dataVariant=g("data_variant", "-ende"), encoderLayers=g("encoder_layers", 0),
        headInteractions=g("head_interactions", False),
        numFolds=g("num_folds", 0), foldIndex=g("fold_index", 0), foldSeed=g("fold_seed", 20261106),
        groupByDomain=g("group_by_domain", False), modelSuffix=f"lc-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

def de_rows(path, cfg, val_only):
    out = []
    for line in open(dataset_path(path), encoding="utf-8"):
        p = line.rstrip("\n").split(",", ignoreLineCount + 1)
        if len(p) < ignoreLineCount + 2 or not is_de(p[0]): continue
        if val_only and fold_of(p[0], cfg) != cfg.foldIndex: continue
        out.append((fieldTypesReversedDict[int(p[ignoreLineCount])],
                    reformat_context(strip_type_marker(p[ignoreLineCount+1], cfg), cfg.contextFormat)))
    return out

def run(cfg, rows):
    with contextlib.redirect_stdout(sys.stderr):
        preds = [x["label"] for x in _triple_classify([r[1] for r in rows], cfg)]
    ov = [0,0]; ad = [0,0]
    for (g,_),pr in zip(rows, preds):
        ov[1]+=1; ov[0]+=int(g==pr)
        if g in ADDRESS_CORE: ad[1]+=1; ad[0]+=int(g==pr)
    return ov, ad

print(f"{'frac':>5} {'run':>7} {'grouping':>13} | {'DE val ov':>12} {'DE val addr':>12} | {'DE test ov':>11} {'DE test addr':>12}")
print("-"*92)
for frac, leaky_rid, dom_rid in PAIRS:
    for rid, tag in [(leaky_rid, "form (leaky)"), (dom_rid, "domain (clean)")]:
        cfg = pull_cfg(rid)
        vo, va = run(cfg, de_rows("training"+cfg.dataVariant+".txt", cfg, True))
        to, ta = run(cfg, de_rows("testing"+cfg.dataVariant+".txt", cfg, False))
        f=lambda x:f"{x[0]/x[1]*100:.1f} (n{x[1]})" if x[1] else "n=0"
        print(f"{frac:>4}% {rid:>7} {tag:>13} | {f(vo):>12} {f(va):>12} | {f(to):>11} {f(ta):>12}")
    print()
