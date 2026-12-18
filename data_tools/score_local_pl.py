"""Score local HF checkpoints on testing-pl.txt (no Metaflow needed).

Also prints each model's accuracy on testing-ende.txt as a FORMAT SANITY GATE: a
model fed the wrong context format collapses there, so a plausible ende number is
evidence the Polish number is real.

Usage: .venv/bin/python -I data_tools/score_local_pl.py
"""
import sys, os, csv, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
csv.field_size_limit(10 ** 7)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from dotraining import Config, strip_type_marker, reformat_context, select_device, fieldNamesCloseDict
from build_dataset import load_field_types
FT = load_field_types(os.path.join(HERE, "..", "dotraining.py"))
inv = {v: k for k, v in FT.items()}
ADDR = {"street-address","address-line1","address-line2","address-line3","address-housenumber",
        "address-level1","address-level2","address-level3","postal-code","country","country-name"}
NAME = {"name","given-name","family-name","additional-name"}

MODELS = [
    ("BIG full-vocab 102k (never shipped)", "autofill-tiny-allwm3hint-scripts-wd0.1-ep10/checkpoint-21380"),
    ("bb-intl pruned 18k wd0.1",            "autofill-tiny-allbbintl-wmh-wd0.1-ep10/checkpoint-21590"),
    ("bb-intl pruned 18k wd0.01",           "autofill-tiny-allbbintl-wmh-wd0.01-ep10/checkpoint-21590"),
    ("bb wm3hint-nocommon pruned 18k",      "autofill-tiny-allbb-wm3hintnocommon-wd0.1-ep10/checkpoint-85510"),
]

def load_rows(path, limit=None):
    out = []
    for line in open(os.path.join(HERE, "..", path), encoding="utf-8"):
        p = line.rstrip("\n").split(",")
        if len(p) < 4: continue
        g = inv.get(int(p[2]))
        if g is None: continue
        out.append((g, ",".join(p[3:])))
        if limit and len(out) >= limit: break
    return out

pl = load_rows("testing-pl.txt")
ende = load_rows("testing-ende.txt", 1500)
print(f"polish held-out rows {len(pl)} | ende sanity rows {len(ende)}\n", file=sys.stderr)

is_close = lambda g, p: g == p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
def stats(pairs):
    n = len(pairs)
    if not n: return (None, None, None, 0)
    corr = sum(g == p for g, p in pairs); clo = sum(is_close(g, p) for g, p in pairs); fs = []
    for c in set(g for g, _ in pairs):
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
        fs.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return (corr/n, clo/n, sum(fs)/len(fs) if fs else 0, n)

def run(model_dir, rows):
    cfg = Config(modelName=model_dir, contextFormat="bb", dataVariant="-weakmulti3hint", modelSuffix="sc")
    dev = select_device()
    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval()
    i2l = {int(k): v for k, v in m.config.id2label.items()}
    texts = [reformat_context(strip_type_marker(ml, cfg), "bb") for _, ml in rows]
    out = []
    for i in range(0, len(texts), 64):
        t = tok(texts[i:i+64], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            out += F.softmax(m(**t).logits, -1).argmax(-1).tolist()
    return [i2l.get(j, "?") for j in out]

fm = lambda x: f"{x*100:.1f}" if x is not None else "-"
print(f"{'model':38} | {'PL all':>18} | {'PL ADDR':>13} | {'PL NAME':>13} | {'ende gate':>9}")
print("-" * 104)
for label, d in MODELS:
    full = os.path.join(HERE, "..", d)
    if not os.path.isdir(full):
        print(f"{label:38} | MISSING {d}"); continue
    pp = run(full, pl)
    pairs = list(zip([g for g, _ in pl], pp))
    ad = [(g, p) for (g, p) in pairs if g in ADDR]
    nm = [(g, p) for (g, p) in pairs if g in NAME]
    ep = run(full, ende)
    eacc = sum(g == p for (g, _), p in zip(ende, ep)) / len(ende)
    a, c, f1, n = stats(pairs)
    aa = stats(ad); nn = stats(nm)
    print(f"{label:38} | {fm(a)}/{fm(c)}/{fm(f1):>4} | {fm(aa[0])}(n{aa[3]}) | {fm(nn[0])}(n{nn[3]}) | {fm(eacc):>9}", flush=True)
