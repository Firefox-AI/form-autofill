"""Apply a recipe to the canonical shards: which forms go into a training set.

Reproduces build_world_dataset.py's selection semantics exactly, because that
is what produced the shipped corpora:

  * caps are per LANGUAGE and counted in ROWS, but drop whole FORMS -- the
    triple context format feeds each field its previous/next siblings, so
    splitting a form corrupts the windows of the rows that remain;
  * forms are sorted before the shuffle so the seed is stable;
  * output order is by form name, so the file is byte-reproducible.

Emits a plain list of src_name values; corpus.materialize turns those into rows.

Usage:
  .venv/bin/python -m corpus.select --recipe recipes/world-ja2.yaml \
      --shards corpus/data/*.parquet --out build/world-ja2.forms
"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import random
import sys

import pyarrow.parquet as pq
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def load_recipe(path):
    r = yaml.safe_load(open(path, encoding="utf-8"))
    r.setdefault("cap_per_language", 0)
    r.setdefault("seed", 0)
    r.setdefault("pools", None)
    r.setdefault("exclude_forms_in", [])
    r.setdefault("languages", None)
    return r


def select(recipe, shards):
    """Return (kept form_ids sorted, per-language report rows, excluded).

    Keyed on form_id, never src_name: src_name is the column-0 value in
    training-*.txt and is NOT unique -- six basenames exist as different files
    in both data/training (pool `qa`) and data/testing (pool `qa_test`).
    A dict keyed on src_name silently drops one of each colliding pair.
    """
    rows_per_form, lang_of, pool_of, src_of = {}, {}, {}, {}
    for shard in shards:
        t = pq.read_table(shard, columns=["form_id", "src_name", "pool", "lang",
                                          "fields", "split_hint"])
        for rec in t.to_pylist():
            if recipe["pools"] and rec["pool"] not in recipe["pools"]:
                continue
            if rec["split_hint"] != "train":
                continue
            fid = rec["form_id"]
            if fid in rows_per_form:
                raise SystemExit(f"ABORT: duplicate form_id {fid!r} across shards")
            rows_per_form[fid] = len(rec["fields"])
            lang_of[fid] = rec["lang"] or "und"
            pool_of[fid] = rec["pool"]
            src_of[fid] = rec["src_name"]

    # A recipe naming a pool with no shard used to be ignored in silence --
    # `mined_fr` and `legacy` sat in world-ja2.yaml for weeks looking load-bearing.
    if recipe["pools"]:
        seen_pools = set()
        for shard in shards:
            seen_pools |= set(pq.read_table(shard, columns=["pool"]).column("pool").to_pylist())
        phantom = [p for p in recipe["pools"] if p not in seen_pools]
        if phantom:
            raise SystemExit(
                f"ABORT: recipe names pool(s) with no shard in the given set: {phantom}\n"
                f"  available: {sorted(seen_pools)}\n"
                "  Fix the recipe, or pass the missing shard.")

    excluded = set()
    for path in recipe["exclude_forms_in"]:
        if not os.path.exists(path):
            raise SystemExit(f"exclude_forms_in: {path} not found")
        for line in open(path, encoding="utf-8"):
            excluded.add(line.split(",", 1)[0])
    if excluded:
        # exclude_forms_in points at a training-*.txt, whose column 0 is src_name.
        rows_per_form = {k: v for k, v in rows_per_form.items()
                         if src_of[k] not in excluded}

    by_lang = collections.defaultdict(list)
    for fid in rows_per_form:
        by_lang[lang_of[fid]].append(fid)

    cap = recipe["cap_per_language"]
    rng = random.Random(recipe["seed"])
    kept, report = [], []
    for lang in sorted(by_lang):
        forms = sorted(by_lang[lang])        # sort first => shuffle is seed-stable
        rng.shuffle(forms)
        acc, take = 0, []
        for src in forms:
            if cap and acc >= cap:
                break
            take.append(src)
            acc += rows_per_form[src]
        kept += take
        report.append((lang, acc, len(take),
                       sum(rows_per_form[s] for s in forms), len(forms)))
    kept.sort()
    return kept, sorted(report, key=lambda r: -r[1]), excluded


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    shards = [s for pat in a.shards for s in sorted(glob.glob(pat))] or a.shards
    recipe = load_recipe(a.recipe)
    kept, report, excluded = select(recipe, shards)

    tot = sum(r[1] for r in report)
    print(f"recipe={recipe['name']} shards={len(shards)} excluded_forms={len(excluded)}")
    print(f"{'lang':6} {'kept':>7} {'share':>6} {'forms':>6}  (of {'avail':>7} rows)")
    for lang, acc, nf, avail, _ in report[:16]:
        print(f"{lang:6} {acc:7} {100*acc/max(tot,1):5.1f}% {nf:6}  (of {avail:7})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + "\n")
    print(f"\n{tot} rows / {len(kept)} forms -> {a.out}")


if __name__ == "__main__":
    main()
