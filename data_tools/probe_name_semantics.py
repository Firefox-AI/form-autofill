"""Probe: does the model understand NAME semantics, or just match the word 'name'?

Builds minimal synthetic form fields (label + id/name/placeholder) for person-name
vs non-person 'X name' distractors, EN + DE, tokenizes them through the SAME pipeline
as training (ff_preprocess + selective regex hint), and reports the model's top
predictions. Value-blind model, so the field's attributes are the whole input.

Usage: .venv/bin/python data_tools/probe_name_semantics.py <run_id>   (default fzlng)
"""
import sys, os, io, zipfile, contextlib, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F
from bs4 import BeautifulSoup
from metaflow import Run, namespace
from transformers import AutoTokenizer
from dotraining import (Config, strip_type_marker, reformat_context, split_context,
                        fieldTypesReversedDict, _resolve_encoder_config, select_device,
                        TripleEncoderForSequenceClassification, pop_hint)
from ff_preprocess import fillable_fields, tokenize_elements, hint_token
from heuristics_regexp import regex_hint
from build_dataset import load_field_types, adjusted_field_name, DEFAULT_HINT_SUPPRESS
namespace("production:autofillflow-0-egrc")
FT = load_field_types(os.path.join(os.path.dirname(__file__), "..", "dotraining.py"))
def norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""

# (label, slug, lang, expectation note)
import csv as _csv
# Probes live in an editable CSV (label,slug,lang,expect,note) -- add rows there to
# grow the test (e.g. 'Team Number'/teamnumber/en/other). expect = the correct
# autofill type (or 'other' for a distractor); a prediction != expect is flagged.
_PROBE_CSV = os.path.join(os.path.dirname(__file__), "data", "semantic_probes.csv")
PROBES = [(r["label"], r["slug"], r["lang"], r["expect"])
          for r in _csv.DictReader(open(_PROBE_CSV, encoding="utf-8"))]

def build_mldata(label, slug):
    html = (f'<html><body><form>'
            f'<label for="{slug}">{label}</label>'
            f'<input id="{slug}" name="{slug}" type="text" placeholder="{label}">'
            f'</form></body></html>')
    soup = BeautifulSoup(html, "html.parser")
    fields = fillable_fields(soup)
    regex_labels = [norm(regex_hint(el, soup)) for el in fields]
    hints = [hint_token(r if (r and r not in DEFAULT_HINT_SUPPRESS) else "") for r in regex_labels]
    ml = tokenize_elements(soup, type_marker="training", hints=hints)
    return ml[0], (regex_labels[0] or "none")

def pull_cfg(rid):
    d = Run(f"AutofillFlow/argo-autofillflow-{rid}")["train"].task.data
    g = lambda k, dv=None: getattr(d, k, dv)
    cfg = Config(modelName=g("model_name"), contextFormat=g("context_format","bb"),
        dataVariant=g("data_variant","-ende"), encoderLayers=g("encoder_layers",0),
        headInteractions=g("head_interactions",False), headProjDim=g("head_proj_dim",0),
        headConcatCurrent=g("head_concat_current",True), headFullCurrent=g("head_full_current",False),
        numHeads=g("num_heads",1), windowSize=g("window_size",3),
        windowFusion=g("window_fusion","attention"), pooling=g("pooling","cls"), modelSuffix=f"probe-{rid}")
    if not os.path.isdir(cfg.saveModelDir):
        os.makedirs(cfg.saveModelDir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(d.model_artifact)) as zf: zf.extractall(cfg.saveModelDir)
    cfg.modelName = cfg.saveModelDir
    return cfg

import re as _re
_HINT=_re.compile(r"^(?:aa|bb)?\*\*hint")
def strip_hints(ml): return " ".join(t for t in ml.split(" ") if not _HINT.match(t))
rid = sys.argv[1] if len(sys.argv) > 1 else "fzlng"
cfg = pull_cfg(rid)
NOHINT = cfg.dataVariant.endswith("nh")   # no-hint model -> strip hint tokens before predict
dev = select_device()

if cfg.contextFormat == "triple":
    tok = AutoTokenizer.from_pretrained(cfg.modelName)
    model = TripleEncoderForSequenceClassification.from_pretrained(cfg.saveModelDir).to(dev).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    hint_on = int(getattr(model.config, "hint_classes", 0) or 0) > 0
    def predict(ml):
        cur, prev, nxt = split_context(strip_type_marker(ml, cfg))
        enc = {}; secs = {"current": cur, "previous": prev, "next": nxt}
        if hint_on:
            hd = {}
            for k in secs: secs[k], hd[k] = pop_hint(secs[k])
        for k, v in secs.items():
            t = tok([v], truncation=True, max_length=512, padding=True, return_tensors="pt")
            enc[f"input_ids_{k}"] = t["input_ids"].to(dev); enc[f"attention_mask_{k}"] = t["attention_mask"].to(dev)
        if hint_on:
            for k in secs: enc[f"hint_{k}"] = torch.tensor([hd[k]], dtype=torch.long).to(dev)
        with torch.no_grad():
            p = F.softmax(model(**enc).logits, dim=-1)[0]
        top = torch.topk(p, 3)
        return [(id2label[i], float(p[i])) for i in top.indices.tolist()]
else:   # bb single-sequence text-classification (manual; label ids are 1..66, so
        # the HF pipeline's id2label[0] lookup KeyErrors -> infer directly)
    from transformers import AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(cfg.modelName)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.saveModelDir).to(dev).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    def predict(ml):
        text = reformat_context(strip_type_marker(ml, cfg), cfg.contextFormat)
        t = tok([text], truncation=True, max_length=512, return_tensors="pt").to(dev)
        with torch.no_grad():
            p = F.softmax(model(**t).logits, dim=-1)[0]
        top = torch.topk(p, 3)
        return [(id2label.get(i, f"cls{i}"), float(p[i])) for i in top.indices.tolist()]

print(f"NAME-SEMANTICS PROBE on {rid} ({cfg.contextFormat}, {cfg.dataVariant})\n")
print(f"{'label':22} {'lang':4} {'expect':11} {'regex':10} | top-1            top-2            top-3")
print("-"*110)
tot = {"all":[0,0], "distractor":[0,0], "real":[0,0]}
for label, slug, lang, exp in PROBES:
    ml, rx = build_mldata(label, slug)
    with contextlib.redirect_stdout(sys.stderr):
        top = predict(strip_hints(ml) if NOHINT else ml)
    cells = "  ".join(f"{n}:{s*100:.0f}" for n, s in top)
    ok = int(top[0][0] == exp)
    cat = "distractor" if exp == "other" else "real"
    tot["all"][0]+=ok; tot["all"][1]+=1; tot[cat][0]+=ok; tot[cat][1]+=1
    print(f"{label:22} {lang:4} {exp:12} {rx:10} | {cells}{'' if ok else '  <-- MISS'}")
sc = lambda k: f"{100*tot[k][0]/tot[k][1]:.1f}% ({tot[k][0]}/{tot[k][1]})" if tot[k][1] else "-"
print(f"\nSCORE[{rid}]  overall {sc('all')} | distractor {sc('distractor')} | real {sc('real')}")
