"""3-fold paired hint-vs-no-hint comparison on the fixed TEST set.

Each arch has 3 fold models (trained on different 4/5 splits); all evaluate on the
same test set. Reports per-fold test accuracy (EN overall, EN address, all overall,
DE overall) for both arches, the mean +/- spread, and the paired per-fold diff
(no-hint - hint). If the fold-0 result (no-hint ahead on EN) holds across folds, the
drop-hints decision is de-risked.

Usage: .venv/bin/python data_tools/fold_hint_compare.py
"""
import sys, os, io, zipfile, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from statistics import mean, pstdev
from metaflow import Run, namespace
from dotraining import (Config, strip_type_marker, reformat_context, dataset_path,
                        fieldTypesReversedDict, ignoreLineCount, _triple_classify,
                        classify_locale, select_device)
namespace("production:autofillflow-0-egrc")

FOLDS = {"hint": ["mpqn5", "sb899", "csvkh"], "nohint": ["vkthr", "qskfn", "fnqbc"]}
ADDRESS_CORE = {"street-address","address-line1","address-line2","address-line3",
                "address-housenumber","address-level1","address-level2","address-level3",
                "postal-code","country","country-name"}
langmap = json.load(open("data/cc_lang_map.json")); en_cc = {k for k,v in langmap.items() if v=="en"}
def is_en(s): return bool(classify_locale(s)[2]) or (s.startswith("CC_") and s in en_cc)
def is_de(s): return classify_locale(s)[1] in ("de", "at") or s.startswith("DE_")

def pull_cfg(rid):
    r = Run(f"AutofillFlow/argo-autofillflow-{rid}"); d = r["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format","bb"),
        dataVariant=g("data_variant","-ende"), encoderLayers=g("encoder_layers",0),
        headInteractions=g("head_interactions",False), modelSuffix=f"lc-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

def eval_test(rid):
    cfg = pull_cfg(rid); rows = []
    for line in open(dataset_path("testing"+cfg.dataVariant+".txt"), encoding="utf-8"):
        p = line.rstrip("\n").split(",", ignoreLineCount+1)
        if len(p) < ignoreLineCount+2: continue
        rows.append((p[0], fieldTypesReversedDict[int(p[ignoreLineCount])],
                     reformat_context(strip_type_marker(p[ignoreLineCount+1], cfg), cfg.contextFormat)))
    with contextlib.redirect_stdout(sys.stderr):
        preds = [x["label"] for x in _triple_classify([r[2] for r in rows], cfg)]
    m = {k:[0,0] for k in ("en_ov","en_ad","all_ov","de_ov")}
    for (src,g,_),p in zip(rows, preds):
        ok=int(g==p)
        m["all_ov"][0]+=ok; m["all_ov"][1]+=1
        if is_en(src):
            m["en_ov"][0]+=ok; m["en_ov"][1]+=1
            if g in ADDRESS_CORE: m["en_ad"][0]+=ok; m["en_ad"][1]+=1
        if is_de(src): m["de_ov"][0]+=ok; m["de_ov"][1]+=1
    return {k:(v[0]/v[1] if v[1] else None) for k,v in m.items()}, {k:v[1] for k,v in m.items()}

res={}; ns=None
for arch, rids in FOLDS.items():
    res[arch]=[]
    for rid in rids:
        acc, ns = eval_test(rid); res[arch].append((rid,acc))
        print(f"[{arch} {rid}] "+" ".join(f"{k}={acc[k]*100:.1f}" for k in acc), file=sys.stderr, flush=True)

COLS=[("en_ov","EN overall"),("en_ad","EN address"),("all_ov","All overall"),("de_ov","DE overall")]
print(f"\n3-FOLD TEST accuracy (n: EN ov {ns['en_ov']}, EN addr {ns['en_ad']}, all {ns['all_ov']}, DE {ns['de_ov']})")
for key,lab in COLS:
    print(f"\n{lab}:")
    print(f"  {'fold':>5} | {'hint':>7} {'no-hint':>8} {'nohint-hint':>12}")
    hs=[a[key] for _,a in res['hint']]; nsv=[a[key] for _,a in res['nohint']]
    for i in range(len(hs)):
        d=(nsv[i]-hs[i])*100
        print(f"  {i:>5} | {hs[i]*100:>6.1f} {nsv[i]*100:>7.1f} {d:>+11.2f}")
    dh=mean(hs)*100; dn=mean(nsv)*100
    print(f"  {'mean':>5} | {dh:>6.1f} {dn:>7.1f} {dn-dh:>+11.2f}   (hint sd {pstdev(hs)*100:.2f}, nohint sd {pstdev(nsv)*100:.2f})")
    diffs=[(nsv[i]-hs[i])*100 for i in range(len(hs))]
    agree = all(x>0 for x in diffs) or all(x<0 for x in diffs)
    print(f"  -> all {len(diffs)} folds agree in sign: {agree} ({'no-hint better' if mean(diffs)>0 else 'hint better'})")
