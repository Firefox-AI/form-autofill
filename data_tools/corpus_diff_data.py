"""Compare the training corpora behind v0.3.4 (-weakmulti3hint) and v1.0.0 (-world-ja2).

Writes data_tools/corpus_diff.json for build_corpus_diff_report.py.

The two questions this answers that the single-model corpus report cannot:
  1. what changed between the two corpora, pool by pool and language by
     language -- including the fact that the SYNTHETIC pool shrank;
  2. what the synthetic pool actually contains BEFORE `adjusted_field_name`
     collapses it, which is where the rare-class coverage goes.
"""
import os, re, ast, json, glob, collections

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

V = {
    "v0.3.4": {"train": "training-weakmulti3hint.txt", "variant": "-weakmulti3hint"},
    "v1.0.0": {"train": "training-world-ja2.txt",      "variant": "-world-ja2"},
}

# fieldTypesDict without importing dotraining (that pulls in torch).
_src = open("dotraining.py", encoding="utf-8").read()
FT = ast.literal_eval(re.search(r"fieldTypesDict\s*=\s*(\{.*?\n\})", _src, re.S).group(1))
ID2LABEL = {v: k for k, v in FT.items()}

# The label-normalisation Firefox applies (build_dataset.adjusted_field_name).
_bd = open("data_tools/build_dataset.py", encoding="utf-8").read()
SUPPORTED = ast.literal_eval(re.search(r"SUPPORTED_FIELDS\s*=\s*(\{.*?\n\})", _bd, re.S).group(1))
NOMINAL   = ast.literal_eval(re.search(r"NOMINAL_MAP\s*=\s*(\{.*?\n\})", _bd, re.S).group(1))

MINED = {"DE": "de", "PL": "pl", "JP": "ja", "EN": "en", "FR": "fr"}
CC_LANG = json.load(open("data/cc_lang_map.json", encoding="utf-8"))

def pool(src):
    """The EN_/DE_/FR_ prefix is AMBIGUOUS: `EN_B144b.html` is a hand-built seed
    form from data/training, `EN_3f07a2b1` is a CC-mined form. Only the mined
    ones end in a bare hash, so split on the .html suffix -- classifying by
    prefix alone credits the seed corpus to the mining runs."""
    h = src.split("_")[0]
    if h == "CC":  return "CommonCrawl (weak-labeled)"
    if h == "GEN": return "Synthetic (LLM-authored)"
    if h == "QA":  return "Seed corpus (hand-built)"
    if h in MINED:
        return ("Seed corpus (hand-built)" if src.endswith(".html")
                else f"CC mined + LLM-labeled ({h})")
    return "Seed corpus (hand-built)" if src.endswith(".html") else "Legacy / misc"

def lang_of(src):
    h = src.split("_")[0]
    if h in MINED: return MINED[h]   # true for seed and mined alike
    if h == "CC":  return CC_LANG.get(src, "und")
    if h == "GEN": return src.split("_")[1].split("-")[0]
    return "other"

def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split(",")
        if len(p) < 4 or not p[2].isdigit():
            continue
        rows.append((p[0], ID2LABEL.get(int(p[2]), f"?{p[2]}"), ",".join(p[3:])))
    return rows

out = {"versions": {}, "field_types_total": len(FT)}
datasets = {}
for name, cfg in V.items():
    rows = load(cfg["train"])
    datasets[name] = rows
    by_pool, by_lang, by_label = collections.Counter(), collections.Counter(), collections.Counter()
    fpool, flang = collections.defaultdict(set), collections.defaultdict(set)
    hint_rows = 0
    for src, lab, text in rows:
        p, l = pool(src), lang_of(src)
        by_pool[p] += 1; by_lang[l] += 1; by_label[lab] += 1
        fpool[p].add(src); flang[l].add(src)
        if "**hint" in text: hint_rows += 1
    out["versions"][name] = {
        "variant": cfg["variant"], "train_file": cfg["train"],
        "rows": len(rows), "forms": len({r[0] for r in rows}),
        "hint_rows": hint_rows,
        "classes_present": len(by_label),
        "pools":  {k: {"rows": v, "forms": len(fpool[k])} for k, v in by_pool.items()},
        "langs":  {k: {"rows": v, "forms": len(flang[k])} for k, v in by_lang.items()},
        "labels": dict(by_label),
    }

# ---- synthetic pool: locale detail + what normalisation removes -----------
def gen_locales(rows):
    c, f = collections.Counter(), collections.defaultdict(set)
    for src, _, _ in rows:
        if src.startswith("GEN_"):
            loc = src.split("_")[1]
            c[loc] += 1; f[loc].add(src)
    return {k: {"rows": v, "forms": len(f[k])} for k, v in c.items()}

out["synthetic"] = {n: gen_locales(r) for n, r in datasets.items()}
ga = {s for s, _, _ in datasets["v0.3.4"] if s.startswith("GEN_")}
gb = {s for s, _, _ in datasets["v1.0.0"] if s.startswith("GEN_")}
out["synthetic_delta"] = {
    "forms_v034": len(ga), "forms_v100": len(gb),
    "dropped": sorted(ga - gb), "added": sorted(gb - ga),
    "dropped_by_locale": dict(collections.Counter(s.split("_")[1] for s in (ga - gb))),
}

# Raw (pre-normalisation) label content of the generated HTML corpus.
raw = collections.Counter(); nfiles = 0
for p in glob.glob("data/generated/GEN_*.html"):
    nfiles += 1
    try: h = open(p, encoding="utf-8", errors="ignore").read()
    except OSError: continue
    for m in re.finditer(r'data-moz-autofill-type="([^"]*)"', h):
        raw[m.group(1)] += 1
collapsed = [{"raw": k, "n": v, "becomes": NOMINAL.get(k, "other (dropped)")}
             for k, v in raw.most_common() if k not in SUPPORTED]
out["synthetic_raw"] = {
    "html_files": nfiles, "fields_total": sum(raw.values()),
    "fields_collapsed": sum(c["n"] for c in collapsed),
    "collapsed": collapsed,
}
out["missing_classes"] = sorted(set(FT) - set(out["versions"]["v0.3.4"]["labels"])
                                        - set(out["versions"]["v1.0.0"]["labels"]))
json.dump(out, open("data_tools/corpus_diff.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("wrote data_tools/corpus_diff.json")
for n, d in out["versions"].items():
    print(f"  {n}: {d['rows']:,} rows / {d['forms']:,} forms / {d['classes_present']} classes")
