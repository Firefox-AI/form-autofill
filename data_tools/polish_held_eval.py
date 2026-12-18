"""Carve a DOMAIN-GROUPED Polish held-out set from labeled_terra.jsonl, then score models.

Domain-grouped (not form-grouped): the same shop platform repeats near-identical forms
across a domain's pages, so a form-level split would leak templates into the test set
and overstate accuracy.

Writes:
  testing-pl.txt      held-out eval rows  (RESERVE: never train on this)
  training-pl-tr.txt  the remaining train rows
Scores every model on the held-out slice: overall, by pool (address/general), and by
field family (ADDR / NAME).

Usage: .venv/bin/python -I data_tools/polish_held_eval.py [--heldout-pct 20]
"""
import sys, os, io, csv, json, zipfile, contextlib, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
csv.field_size_limit(10 ** 7)
import torch, torch.nn.functional as F
from bs4 import BeautifulSoup
from metaflow import Run, namespace
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from dotraining import (Config, strip_type_marker, reformat_context, fieldTypesDict,
                        _triple_classify, select_device, fieldNamesCloseDict)
from ff_preprocess import fillable_fields, tokenize_elements, hint_token
from heuristics_regexp import regex_hint
from build_dataset import load_field_types, adjusted_field_name, DEFAULT_HINT_SUPPRESS
from gen.ccextract import domain_of
namespace("production:autofillflow-0-egrc")
FT = load_field_types(os.path.join(HERE, "..", "dotraining.py"))

ap = argparse.ArgumentParser()
ap.add_argument("--heldout-pct", type=int, default=20)
ap.add_argument("--skip-big", action="store_true", help="skip the local full-vocab model")
args = ap.parse_args()

def norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""
NAME = {"name", "given-name", "family-name", "additional-name"}
ADDR = {"street-address", "address-line1", "address-line2", "address-line3",
        "address-housenumber", "address-level1", "address-level2", "address-level3",
        "postal-code", "country", "country-name"}
import re as _re
_HINT = _re.compile(r"^(?:aa|bb)?\*\*hint")
def strip_hints(ml): return " ".join(t for t in ml.split(" ") if not _HINT.match(t))

# Metaflow-hosted models. 'big' is handled separately (local checkpoint, not a run).
# Run ids and their ablation letters come from abl*.err:
#   fzlng baseline 4L ende | (a) cbwlr +multi 4L evenly | (b) hmdtj +layer 5L-top2 ende
#   (c) ncrm9 +multi +5L-top2 | (e) mqbrx +multi [0,1,4,7,11] 5L | (f) b68s2 +multi [0,1,4,11] 4L
MODELS = [("tlt5d multilingual v0.3.4 (SHIPPED)",   "tlt5d"),
          ("fzlng EN-DE 4L v0.3.5 (SHIPPED de)",    "fzlng"),
          ("p6vn4 English v0.3.6 (SHIPPED)",        "p6vn4"),
          ("cckrm bb v0.2.6 (SHIPPED)",             "cckrm"),
          ("hmdtj (b) EN-DE +LAYER 5L-top2",        "hmdtj"),   # v0.3.5 + extra layer, never shipped
          ("ncrm9 (c) +multi +5L-top2",             "ncrm9"),
          ("cbwlr (a) +multi 4L evenly",            "cbwlr"),
          ("mqbrx (e) +multi [0,1,4,7,11] 5L",      "mqbrx"),
          ("b68s2 (f) +multi [0,1,4,11] 4L",        "b68s2")]
BIG_DIR = os.path.join(HERE, "..", "autofill-tiny-allwm3hint-scripts-wd0.1-ep10", "checkpoint-21380")

# ---- form_hash -> domain, from the mined CSVs (labeled jsonl keeps url too) ----
dom_of_hash = {}
for name in ("polish_address_forms", "polish_forms", "polish_from_mined2026"):
    p = os.path.join(HERE, "..", "data", "cc_polish_2026", f"{name}.csv")
    if not os.path.exists(p): continue
    pool = "address" if "address" in name else "general"
    for r in csv.DictReader(open(p, encoding="utf-8")):
        h = r.get("form_hash")
        if h and h not in dom_of_hash:
            dom_of_hash[h] = (domain_of(r.get("url", "")), pool)

def is_heldout(domain):
    """Stable hash of the domain -> held-out bucket; reproducible across reruns."""
    return int(hashlib.sha1(domain.encode()).hexdigest(), 16) % 100 < args.heldout_pct

held = []     # (pool, gold, mlData)
ntr = 0; skipalign = 0; nodom = 0
tr = open(os.path.join(HERE, "..", "training-pl-tr.txt"), "w", encoding="utf-8")
te = open(os.path.join(HERE, "..", "testing-pl.txt"), "w", encoding="utf-8")
for line in open(os.path.join(HERE, "..", "data", "cc_polish_2026", "labeled_terra.jsonl"),
                 encoding="utf-8"):
    rec = json.loads(line); h = rec["form_hash"]
    dom, pool = dom_of_hash.get(h, ("", "general"))
    if not dom:
        dom = domain_of(rec.get("url", ""))
    if not dom:
        nodom += 1; continue
    if any(f.get("label") is None for f in rec["fields"]):
        continue
    soup = BeautifulSoup(f"<html><body>{rec['form']}</body></html>", "html.parser")
    fields = fillable_fields(soup)
    if len(fields) != len(rec["fields"]):
        skipalign += 1; continue
    if not fields:
        continue
    rhs = [norm(regex_hint(el, soup)) for el in fields]
    hints = [hint_token(r if (r and r not in DEFAULT_HINT_SUPPRESS) else "") for r in rhs]
    ml = tokenize_elements(soup, type_marker="training", hints=hints)
    src = f"PL_{h}"
    ho = is_heldout(dom)
    for i, fobj in enumerate(rec["fields"]):
        lab = fobj.get("label") or "other"
        if lab == "__skip__": lab = "other"
        g = norm(lab) or "other"
        fieldname = (fobj.get("name") or fobj.get("id") or "").replace(",", " ")
        row = f"{src},{fieldname},{fieldTypesDict[g]},{ml[i]}\n"
        if ho:
            held.append((pool, g, ml[i])); te.write(row)
        else:
            tr.write(row); ntr += 1
tr.close(); te.close()
hd = len(set(d for d, _ in dom_of_hash.values() if is_heldout(d)))
print(f"held-out {len(held)} fields / {hd} domains | train {ntr} rows | "
      f"align-skipped {skipalign} | no-domain {nodom}", file=sys.stderr, flush=True)

# ---------------- scoring ----------------
def pull_cfg(rid):
    d = Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format", "bb"),
        dataVariant=g("data_variant", "-ende"), encoderLayers=g("encoder_layers", 0),
        headInteractions=g("head_interactions", False), headProjDim=g("head_proj_dim", 0),
        headConcatCurrent=g("head_concat_current", True), headFullCurrent=g("head_full_current", False),
        numHeads=g("num_heads", 1), windowSize=g("window_size", 3),
        windowFusion=g("window_fusion", "attention"), pooling=g("pooling", "cls"), modelSuffix=f"plh-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

def classify_dir(model_dir, texts):
    """Score a plain local HF checkpoint (the full-vocab model)."""
    dev = select_device()
    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval()
    i2l = {int(k): v for k, v in m.config.id2label.items()}; out = []
    for i in range(0, len(texts), 64):
        t = tok(texts[i:i + 64], truncation=True, max_length=512, padding=True,
                return_tensors="pt").to(dev)
        with torch.no_grad():
            idx = F.softmax(m(**t).logits, -1).argmax(-1).tolist()
        out += [i2l.get(j, f"cls{j}") for j in idx]
    return out

def classify(cfg, texts):
    if cfg.contextFormat == "triple":
        return [x["label"] for x in _triple_classify(texts, cfg)]
    return classify_dir(cfg.saveModelDir, texts)

is_close = lambda g, p: g == p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def stats(pl):
    n = len(pl)
    if not n: return (None, None, None, 0)
    corr = sum(g == p for g, p in pl); clo = sum(is_close(g, p) for g, p in pl); fs = []
    for c in set(g for g, _ in pl):
        tp = sum(1 for g, p in pl if g == c and p == c)
        fp = sum(1 for g, p in pl if g != c and p == c)
        fn = sum(1 for g, p in pl if g == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return (corr / n, clo / n, sum(fs) / len(fs) if fs else 0, n)

f = lambda x: f"{x*100:.1f}" if x is not None else "-"
rows_out = []
print(f"\nPOLISH HELD-OUT (terra-labeled, domain-grouped, n={len(held)}) — acc/close/macroF1")
print(f"{'model':36} | {'all':>18} | {'address pool':>18} | {'general pool':>18} | {'ADDR flds':>13} | {'NAME flds':>13}")
print("-" * 136)

def report(label, preds):
    allp = [(g, p) for (_, g, _), p in zip(held, preds)]
    ap_ = [(g, p) for (k, g, _), p in zip(held, preds) if k == "address"]
    gp = [(g, p) for (k, g, _), p in zip(held, preds) if k == "general"]
    ad = [(g, p) for (_, g, _), p in zip(held, preds) if g in ADDR]
    nm = [(g, p) for (_, g, _), p in zip(held, preds) if g in NAME]
    def cell(s):
        a, c, fl, n = stats(s); return f"{f(a)}/{f(c)}/{f(fl)}" if n else "-"
    def acc(s):
        a, _, _, n = stats(s); return f"{f(a)}(n{n})"
    print(f"{label:36} | {cell(allp):>18} | {cell(ap_):>18} | {cell(gp):>18} | {acc(ad):>13} | {acc(nm):>13}", flush=True)
    rows_out.append((label, stats(allp), stats(ap_), stats(ad), stats(nm)))

for label, rid in MODELS:
    try:
        cfg = pull_cfg(rid)
        nh = cfg.dataVariant.endswith("nh")
        texts = [reformat_context(strip_type_marker(strip_hints(ml) if nh else ml, cfg),
                                  cfg.contextFormat) for _, _, ml in held]
        with contextlib.redirect_stdout(sys.stderr):
            preds = classify(cfg, texts)
        report(label, preds)
    except Exception as e:
        print(f"{label:36} | FAILED: {repr(e)[:70]}", flush=True)

if not args.skip_big and os.path.isdir(BIG_DIR):
    # Full-vocab (102,028) multilingual model, 4L/384, hinted -weakmulti3hint. bb format.
    cfgb = Config(modelName=BIG_DIR, contextFormat="bb", dataVariant="-weakmulti3hint",
                  modelSuffix="plh-big")
    texts = [reformat_context(strip_type_marker(ml, cfgb), "bb") for _, _, ml in held]
    with contextlib.redirect_stdout(sys.stderr):
        preds = classify_dir(BIG_DIR, texts)
    report("BIG full-vocab 102k (never shipped)", preds)

print(f"\nheld-out composition: address-pool {sum(1 for k,_,_ in held if k=='address')}, "
      f"general-pool {sum(1 for k,_,_ in held if k=='general')}, "
      f"ADDR flds {sum(1 for _,g,_ in held if g in ADDR)}, NAME flds {sum(1 for _,g,_ in held if g in NAME)}")
print("wrote testing-pl.txt (RESERVE — do not train on) and training-pl-tr.txt")
