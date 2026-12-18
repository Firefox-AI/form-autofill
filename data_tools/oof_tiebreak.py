"""LLM tie-break for OOF 'other<->field' suspects.

For each suspect where the OOF model and the terra label disagree on whether a
field is a real type vs 'other', ask an INDEPENDENT arbiter LLM (default sol --
stronger than terra, and NOT the model that produced the labels) for the true
type, given the field's own tokens + neighbor context (regex-hint token stripped
so the arbiter isn't biased by the heuristic). Emit only confirmed changes
(arbiter != terra) to confirmed_fixes.csv.

Usage: .venv/bin/python data_tools/oof_tiebreak.py [--model gpt-5.6-sol] [--conf 0.9] [--budget 5]
"""
import sys, os, csv, re, argparse, asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
csv.field_size_limit(10 ** 7)
from collections import Counter
from dotraining import ignoreLineCount
from build_dataset import load_field_types, adjusted_field_name
from gen.llm import Usage, request_field_labels
from openai import AsyncOpenAI

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt-5.6-sol")
ap.add_argument("--conf", type=float, default=0.9)
ap.add_argument("--budget", type=float, default=5.0)
ap.add_argument("--suspects", default="oof_suspects.csv")
ap.add_argument("--train", default="training-ende.txt")
ap.add_argument("--out", default="confirmed_fixes.csv")
ap.add_argument("--concurrency", type=int, default=6)
args = ap.parse_args()
FT = load_field_types(os.path.join(os.path.dirname(__file__), "..", "dotraining.py"))
def norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else (raw or "other")

HINT = re.compile(r"\*\*hint\w*")
MARK = re.compile(r"\*\*\w+")
def clean(tokstr):
    return MARK.sub("", HINT.sub("", tokstr)).strip()
def split_own_nbr(ml):
    # own tokens are before the first ' aa'/' bb' prefixed neighbor token
    own = ml.split(" aa")[0].split(" bb")[0]
    nbr = ml[len(own):]
    nbr = re.sub(r"\b(aa|bb)", "", nbr)   # drop neighbor-direction prefixes
    return clean(own), clean(nbr)

# index training-ende mlData by (src, field, label_idx)
idx = {}
for line in open(args.train, encoding="utf-8"):
    p = line.rstrip("\n").split(",", ignoreLineCount + 1)
    if len(p) < ignoreLineCount + 2:
        continue
    idx.setdefault((p[0], p[1]), []).append((p[ignoreLineCount], p[ignoreLineCount + 1]))
def mldata(src, fn, gold):
    cand = idx.get((src, fn), []); want = str(FT.get(gold))
    for lab, ml in cand:
        if lab == want:
            return ml
    return cand[0][1] if cand else ""

# other<->field suspects at conf threshold
sus = []
for r in csv.DictReader(open(args.suspects, encoding="utf-8")):
    if float(r["conf"]) < args.conf:
        continue
    g, p = r["gold"], r["oof_pred"]
    if (g == "other") != (p == "other"):   # exactly one side is 'other'
        ml = mldata(r["src"], r["field"], g)
        if not ml:
            continue
        own, nbr = split_own_nbr(ml)
        sus.append({"src": r["src"], "field": r["field"], "terra": g, "model": p,
                    "own": own, "nbr": nbr})
print(f"{len(sus)} other<->field suspects (conf>={args.conf}) -> arbiter {args.model}", flush=True)

def ctx(s, i):
    return {"index": i, "tag": "input", "type": "text", "label": s["own"][:100],
            "placeholder": "", "name": "", "id": "", "options": "", "nearby": s["nbr"][:150]}

async def main():
    client = AsyncOpenAI(); usage = Usage(); sem = asyncio.Semaphore(args.concurrency)
    for s in sus:
        s["sol"] = None
    batches = [sus[i:i + 30] for i in range(0, len(sus), 30)]
    stop = [False]
    async def run(b):
        if stop[0] or usage.cost(args.model) >= args.budget:
            stop[0] = True; return
        async with sem:
            try:
                labs = await request_field_labels(client, args.model, [ctx(s, k) for k, s in enumerate(b)], usage)
            except Exception as e:
                print("batch err", repr(e)[:100], flush=True); return
            for k, s in enumerate(b):
                s["sol"] = norm(labs.get(k, "other"))
    await asyncio.gather(*(run(b) for b in batches))
    done = [s for s in sus if s["sol"] is not None]
    agree_terra = sum(1 for s in done if s["sol"] == s["terra"])
    agree_model = sum(1 for s in done if s["sol"] == s["model"])
    neither = len(done) - agree_terra - agree_model
    fixes = [s for s in done if s["sol"] != s["terra"]]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["src", "field", "terra", "model", "arbiter", "sides_with"])
        for s in fixes:
            side = "model" if s["sol"] == s["model"] else "neither"
            w.writerow([s["src"], s["field"], s["terra"], s["model"], s["sol"], side])
    print(f"arbitrated {len(done)} | cost ${usage.cost(args.model):.2f}")
    print(f"  sol == terra (label right, keep):     {agree_terra} ({100*agree_terra/len(done):.0f}%)")
    print(f"  sol == model (terra mislabel, FIX):   {agree_model} ({100*agree_model/len(done):.0f}%)")
    print(f"  sol == neither (third type):          {neither} ({100*neither/len(done):.0f}%)")
    print(f"-> {len(fixes)} confirmed changes written to {args.out}")

asyncio.run(main())
