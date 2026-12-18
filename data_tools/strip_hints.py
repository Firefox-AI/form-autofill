"""Produce a NO-HINT dataset variant by removing regex-hint tokens from mlData.

tokenize_elements prepends a '**hint<class>' token to each field's own words when
hints are enabled (and it reappears as 'aa**hint..'/'bb**hint..' on neighbors).
Generating with hints=None is byte-identical to the hinted mlData MINUS exactly
those tokens -- so stripping them reproduces the no-hint representation faithfully,
while preserving labels (incl. the OOF cleanup) and every other token.

Keeps type/attribute markers (**email, **select-one, **maxlen5, aa**email, ...);
drops only (aa|bb)?**hint*. Writes training<out>.txt / testing<out>.txt.

Usage: .venv/bin/python data_tools/strip_hints.py --in -ende --out -endenohint
"""
import sys, os, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dotraining import ignoreLineCount

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inv", default="-ende", help="input data_variant suffix")
ap.add_argument("--out", dest="outv", default="-endenohint", help="output data_variant suffix")
ap.add_argument("--splits", nargs="*", default=["training", "testing"])
args = ap.parse_args()

HINT_TOK = re.compile(r"^(?:aa|bb)?\*\*hint")

def strip_ml(ml):
    return " ".join(t for t in ml.split(" ") if not HINT_TOK.match(t))

for split in args.splits:
    src = f"{split}{args.inv}.txt"
    dst = f"{split}{args.outv}.txt"
    if not os.path.exists(src):
        print(f"SKIP {src} (not found)"); continue
    n = 0; hint_tokens_removed = 0; labels_changed = 0
    with open(src, encoding="utf-8") as fh, open(dst, "w", encoding="utf-8") as out:
        for line in fh:
            p = line.rstrip("\n").split(",", ignoreLineCount + 1)
            if len(p) < ignoreLineCount + 2:
                out.write(line); continue
            ml = p[ignoreLineCount + 1]
            before = ml.count("**hint")
            p[ignoreLineCount + 1] = strip_ml(ml)
            hint_tokens_removed += before
            out.write(",".join(p) + "\n")
            n += 1
    print(f"{src} -> {dst}: {n} rows, removed {hint_tokens_removed} **hint tokens")
