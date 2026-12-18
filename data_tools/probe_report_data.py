"""Emit per-probe, per-language distractor/real results as JSON for the report.

Runs the semantic-name probes (semantic_probes.csv: Pet Name, Haustiername, Team
Number, ...) through the dedicated English (p6vn4), dedicated German/EN-DE (fzlng),
and generalized multilingual (tlt5d) models, recording each model's top-1 and
whether it matched the expected type. Writes data_tools/probe_report.json.
"""
import sys, os, io, zipfile, contextlib, json, csv, re as _re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F
from bs4 import BeautifulSoup
from metaflow import Run, namespace
from transformers import AutoTokenizer
from dotraining import (Config, strip_type_marker, split_context, select_device,
                        TripleEncoderForSequenceClassification, pop_hint)
from ff_preprocess import fillable_fields, tokenize_elements, hint_token
from heuristics_regexp import regex_hint
from build_dataset import load_field_types, adjusted_field_name, DEFAULT_HINT_SUPPRESS
namespace("production:autofillflow-0-egrc")
FT = load_field_types(os.path.join(os.path.dirname(__file__), "..", "dotraining.py"))
_HINT = _re.compile(r"^(?:aa|bb)?\*\*hint")
strip_hints = lambda ml: " ".join(t for t in ml.split(" ") if not _HINT.match(t))

# (display name, id, kind, scope, source)
#   source "metaflow" -> pull the run artifact; otherwise a local output-models dir.
MODELS = [("English v0.3.6", "p6vn4", "dedicated", "en", "metaflow"),
          ("German / EN-DE v0.3.5", "fzlng", "dedicated", "de", "metaflow"),
          ("Multilingual v0.3.4", "tlt5d", "generalized", "all", "metaflow"),
          ("Worldwide v1.0.0", "worldja2", "generalized", "all",
           "-worldja2-4Ltop2")]

def norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""

def build_mldata(label, slug):
    html = (f'<html><body><form><label for="{slug}">{label}</label>'
            f'<input id="{slug}" name="{slug}" type="text" placeholder="{label}"></form></body></html>')
    soup = BeautifulSoup(html, "html.parser")
    fields = fillable_fields(soup)
    rhs = [norm(regex_hint(el, soup)) for el in fields]
    hints = [hint_token(r if (r and r not in DEFAULT_HINT_SUPPRESS) else "") for r in rhs]
    return tokenize_elements(soup, type_marker="training", hints=hints)[0]

def local_cfg(suffix, rid):
    """Config for a locally-trained checkpoint (v1.0.0 was trained on MPS, not Metaflow).
    `suffix` is the modelSuffix, so Config derives
    saveModelDir = output-models/autofill-tiny-all{suffix}-fold{foldIndex}of{numFolds};
    modelName must point at the same dir (that is where the tokenizer lives)."""
    cfg = Config(modelName="", dataVariant="-world-ja2", contextFormat="triple",
                 headInteractions=True, encoderLayers=4, keepTopLayers=2, windowSize=3,
                 windowFusion="attention", pooling="cls", numFolds=20, foldIndex=0,
                 modelSuffix=suffix)
    cfg.modelName = cfg.saveModelDir
    return cfg

def pull_cfg(rid):
    d = Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format", "bb"),
        dataVariant=g("data_variant", "-ende"), encoderLayers=g("encoder_layers", 0),
        headInteractions=g("head_interactions", False), headProjDim=g("head_proj_dim", 0),
        headConcatCurrent=g("head_concat_current", True), headFullCurrent=g("head_full_current", False),
        numHeads=g("num_heads", 1), windowSize=g("window_size", 3),
        windowFusion=g("window_fusion", "attention"), pooling=g("pooling", "cls"), modelSuffix=f"probe-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

def make_predict(cfg):
    dev = select_device()
    tok = AutoTokenizer.from_pretrained(cfg.modelName)
    model = TripleEncoderForSequenceClassification.from_pretrained(cfg.saveModelDir).to(dev).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    hint_on = int(getattr(model.config, "hint_classes", 0) or 0) > 0
    nohint = cfg.dataVariant.endswith("nh")
    def predict(ml):
        if nohint: ml = strip_hints(ml)
        cur, prev, nxt = split_context(strip_type_marker(ml, cfg))
        secs = {"current": cur, "previous": prev, "next": nxt}; enc = {}; hd = {}
        if hint_on:
            for k in secs: secs[k], hd[k] = pop_hint(secs[k])
        for k, v in secs.items():
            t = tok([v], truncation=True, max_length=512, padding=True, return_tensors="pt")
            enc[f"input_ids_{k}"] = t["input_ids"].to(dev); enc[f"attention_mask_{k}"] = t["attention_mask"].to(dev)
        if hint_on:
            for k in secs: enc[f"hint_{k}"] = torch.tensor([hd[k]], dtype=torch.long).to(dev)
        with torch.no_grad():
            p = F.softmax(model(**enc).logits, dim=-1)[0]
        i = int(torch.argmax(p)); return id2label[i], float(p[i])
    return predict

PROBES = list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), "data", "semantic_probes.csv"), encoding="utf-8")))
out = {"models": [], "probes": []}
# probe metadata (lang/expect/category) once
def category(r):
    # Furigana probes are tracked separately: v1.0.0 *intends* to answer "other"
    # there but demonstrably often does not, so folding them into the distractor
    # rate would conflate a known open gap with ordinary distractor robustness.
    if r.get("note") == "furigana":
        return "furigana"
    return "distractor" if r["expect"] == "other" else "real"

LANGS = sorted({r["lang"] for r in PROBES})
for r in PROBES:
    out["probes"].append({"label": r["label"], "lang": r["lang"], "expect": r["expect"],
                          "category": category(r), "note": r.get("note", "")})
out["langs"] = LANGS

for name, rid, kind, scope, source in MODELS:
    cfg = pull_cfg(rid) if source == "metaflow" else local_cfg(source, rid)
    with contextlib.redirect_stdout(sys.stderr):
        predict = make_predict(cfg)
    preds = []
    for r in PROBES:
        ml = build_mldata(r["label"], r["slug"])
        with contextlib.redirect_stdout(sys.stderr):
            lab, sc = predict(ml)
        preds.append({"top1": lab, "score": round(sc, 3), "correct": lab == r["expect"]})
    # aggregate per lang x category
    agg = {}
    for lang in LANGS:
        for cat in ("distractor", "real", "furigana"):
            idx = [i for i, r in enumerate(PROBES) if r["lang"] == lang and category(r) == cat]
            n = len(idx); c = sum(preds[i]["correct"] for i in idx)
            agg[f"{lang}_{cat}"] = {"correct": c, "n": n, "pct": round(100 * c / n, 1) if n else None}
    out["models"].append({"name": name, "rid": rid, "kind": kind, "scope": scope,
                          "source": source, "preds": preds, "agg": agg})
    print(f"[{rid}] {name} done", file=sys.stderr, flush=True)

json.dump(out, open(os.path.join(os.path.dirname(__file__), "probe_report.json"), "w"), indent=1)
print("wrote data_tools/probe_report.json")
# quick console summary
hdr = "  ".join(f"{l.upper():>11}" for l in LANGS)
print(f"{'model':24} {hdr}   (distractor % / real %)")
for m in out["models"]:
    a = m["agg"]
    cells = []
    for l in LANGS:
        d, r = a[f"{l}_distractor"]["pct"], a[f"{l}_real"]["pct"]
        cells.append(f"{(str(d) if d is not None else '-'):>5}/{(str(r) if r is not None else '-'):<5}")
    print(f"{m['name']:24} " + "  ".join(cells))
