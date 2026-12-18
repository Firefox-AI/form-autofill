"""Pick the --keep-top-tokens budget that hits a target model size, WITHOUT running
the full prune (no model load). Reports resulting vocab and int8 MB for each setting.

int8 size = (vocab x 384) bytes embeddings + ~fixed encoder/head cost. The fixed cost
is taken from the measured 12,960-vocab build at 13.0MB.

Usage: .venv/bin/python -I data_tools/vocab_size_probe.py --corpus training-world-ja.txt testing-world.txt
"""
import sys, os, argparse, collections
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,".."))
os.chdir(os.path.join(HERE,".."))
from transformers import AutoTokenizer

ap=argparse.ArgumentParser()
ap.add_argument("--model", default="microsoft/Multilingual-MiniLM-L12-H384")
ap.add_argument("--corpus", nargs="+", required=True)
ap.add_argument("--min-counts", type=int, nargs="+", default=[2,3,4,6,8])
ap.add_argument("--settings", nargs="+",
                default=["en:4000,de:4000,pl:4000",
                         "en:4000,de:4000,pl:4000,ja:1000",
                         "en:4000,de:4000,pl:4000,ja:2000",
                         "en:4000,de:4000,pl:4000,ja:3000",
                         "en:3000,de:3000,pl:3000,ja:2000",
                         "en:3000,de:3000,pl:3000,ja:3000"])
a=ap.parse_args()
tok=AutoTokenizer.from_pretrained(a.model)

cnt=collections.Counter()
for f in a.corpus:
    if not os.path.exists(f): print(f"  (missing {f})", file=sys.stderr); continue
    with open(f,encoding="utf-8") as fh:
        for line in fh:
            q=line.rstrip("\n").split(",",3)
            if len(q)<4: continue
            cnt.update(tok(q[3], add_special_tokens=False)["input_ids"])
special=set(tok.all_special_ids)
for mc in a.min_counts:
    print(f"corpus tokens >= {mc}: {len({i for i,c in cnt.items() if c>=mc})}")

from wordfreq import top_n_list
cache={}
def lang_ids(spec):
    ids=set()
    for part in spec.split(","):
        lg,n=part.split(":"); n=int(n)
        key=(lg,n)
        if key not in cache:
            s=set()
            for w in top_n_list(lg,n): s.update(tok(w,add_special_tokens=False)["input_ids"])
            cache[key]=s
        ids|=cache[key]
    return ids

FIXED=13.0-12960*384/1e6   # measured: 12,960-vocab build = 13.0MB all-int8
print(f"(fixed non-embedding cost ~{FIXED:.2f}MB)\n")
print(f"{'min':>4} {'keep-top setting':34} {'vocab':>7} {'embed MB':>9} {'total MB':>9}")
for mc in a.min_counts:
    cids={i for i,c in cnt.items() if c>=mc}
    for st in a.settings:
        v=len(cids|lang_ids(st)|special)
        emb=v*384/1e6
        flag=" <-- target" if 12.8 <= FIXED+emb <= 14.2 else ""
        print(f"{mc:4d} {st:34} {v:7d} {emb:9.2f} {FIXED+emb:9.2f}{flag}")
