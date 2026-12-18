"""Build the language-balanced worldwide training mix (training-world.txt).

Combines -endemulti with the new Polish train split and caps each language at
--cap rows. Caps drop whole FORMS, never individual rows: the triple context
format feeds each field its previous/next siblings, so splitting a form would
corrupt the context windows of the rows that remain.

Language is classify_locale, with the CC_ bucket resolved through
data/cc_lang_map.json (unresolved CC stays its own 'cc?' bucket and is kept whole).

Deterministic: forms are shuffled with a fixed seed, so reruns give byte-identical
output and the vocab prune downstream stays in sync.

Usage: .venv/bin/python -I data_tools/build_world_dataset.py [--cap 20000] [--out training-world.txt]
"""
import sys, os, json, random, argparse, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from dotraining import classify_locale

ap = argparse.ArgumentParser()
ap.add_argument("--cap", type=int, default=20000)
ap.add_argument("--seed", type=int, default=20261204)
ap.add_argument("--out", default="training-world.txt")
ap.add_argument("--inputs", nargs="+", default=["training-endemulti.txt", "training-pl-tr.txt"])
args = ap.parse_args()
ROOT = os.path.join(HERE, "..")

lang_map = json.load(open(os.path.join(ROOT, "data", "cc_lang_map.json"), encoding="utf-8"))
def lang_of(src):
    l = classify_locale(src)[1]
    if l == "cc":
        return lang_map.get(src) or lang_map.get(src.replace("CC_", "")) or "cc?"
    return l

# group rows by form, preserving original order within a form
rows_by_form = collections.OrderedDict()
for f in args.inputs:
    p = os.path.join(ROOT, f)
    for line in open(p, encoding="utf-8"):
        rows_by_form.setdefault(line.split(",", 1)[0], []).append(line)

by_lang = collections.defaultdict(list)
for src, rows in rows_by_form.items():
    by_lang[lang_of(src)].append(src)

rng = random.Random(args.seed)
kept_forms = []
report = []
for lang in sorted(by_lang):
    forms = sorted(by_lang[lang])          # sort first => shuffle is seed-stable
    rng.shuffle(forms)
    acc = 0; take = []
    for src in forms:
        if acc >= args.cap: break
        take.append(src); acc += len(rows_by_form[src])
    kept_forms += take
    report.append((lang, acc, len(take), sum(len(rows_by_form[s]) for s in forms), len(forms)))

# write in a stable order (by form name) so the file is reproducible
kept_forms.sort()
out_path = os.path.join(ROOT, args.out)
n = 0
with open(out_path, "w", encoding="utf-8") as out:
    for src in kept_forms:
        for line in rows_by_form[src]:
            out.write(line); n += 1

report.sort(key=lambda r: -r[1])
tot_in = sum(r[3] for r in report)
print(f"{'lang':6} {'kept':>7} {'share':>6} {'forms':>6}   (of {'avail':>7} rows)")
for lang, acc, nf, avail, af in report[:14]:
    print(f"{lang:6} {acc:7} {100*acc/n:5.1f}% {nf:6}   (of {avail:7})")
print(f"\n{n} rows / {len(kept_forms)} forms -> {args.out}  ({100*n/tot_in:.0f}% of the {tot_in}-row pool)")
