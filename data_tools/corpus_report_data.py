"""Collect training-corpus + tokenization stats for the v1.0.0 (worldja2) model.

Writes data_tools/corpus_report.json, consumed by build_corpus_report.py.

Covers three things the other reports do not:
  1. what the 103,638 training rows are made of (pool, language, label);
  2. how a raw field becomes model input (the bb/aa -> triple split, the
     **hint / **maxlen / select-option tokens), with a worked example;
  3. what the 14,596-token pruned vocabulary buys per language (fertility =
     wordpieces per field, UNK rate, script mix).
"""
import sys, os, json, collections, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))
from transformers import AutoTokenizer
from dotraining import classify_locale, split_context, strip_type_marker
from build_dataset import load_field_types

CKPT = "output-models/autofill-tiny-all-worldja2-4Ltop2-fold0of20"
TRAIN = "training-world-ja2.txt"
BASE_VOCAB = 250002  # paraphrase-multilingual-MiniLM-L12-v2

# Source prefix -> which mining/generation pool the row came from.
def pool(src):
    h = src.split("_")[0]
    if h == "CC":  return "CommonCrawl (weak-labeled)"
    if h == "GEN": return "Generated (synthetic)"
    if h == "QA":  return "QA suite (hand-built)"
    if h in ("DE", "PL", "JP", "EN", "FR"): return f"CC mined + LLM-labeled ({h})"
    return "Other / legacy"

# Language: trust the explicit mining prefix; for the weak-labeled CommonCrawl
# pool the filename carries no language tag, so use the langdetect map built for
# the English-only experiment (data/cc_lang_map.json); else classify_locale.
MINED_LANG = {"DE": "de", "PL": "pl", "JP": "ja", "EN": "en", "FR": "fr"}
CC_LANG = json.load(open("data/cc_lang_map.json", encoding="utf-8"))
def lang_of(src):
    h = src.split("_")[0]
    if h in MINED_LANG: return MINED_LANG[h]
    if h == "CC": return CC_LANG.get(src, "und")
    return (classify_locale(src)[1] or "other").lower()

def script_of(tok):
    t = tok.lstrip("▁")
    if not t: return "special"
    cats = set()
    for ch in t:
        if ch.isdigit(): cats.add("digit"); continue
        n = unicodedata.name(ch, "")
        if   "CJK" in n:                      cats.add("cjk")
        elif "HIRAGANA" in n or "KATAKANA" in n: cats.add("kana")
        elif "CYRILLIC" in n:                 cats.add("cyrillic")
        elif "ARABIC" in n:                   cats.add("arabic")
        elif "HANGUL" in n:                   cats.add("hangul")
        elif "LATIN" in n:                    cats.add("latin")
        elif n:                               cats.add("other")
    if not cats: return "punct/sym"
    for k in ("cjk", "kana", "cyrillic", "arabic", "hangul"):
        if k in cats: return k
    if "latin" in cats: return "latin"
    if "digit" in cats: return "digit"
    return "punct/sym"

tok = AutoTokenizer.from_pretrained(CKPT)
vocab = tok.get_vocab()

# Row layout: src, field-identifier, LABEL-ID, mldata.  Column 1 is the field's
# own id/name (e.g. "form_fields[vorname]"), NOT the label -- the label is the
# integer in column 2, mapped back through dotraining's field-type table.
FT = load_field_types("dotraining.py")
ID2LABEL = {v: k for k, v in FT.items()}
rows = []
for line in open(TRAIN, encoding="utf-8"):
    p = line.rstrip("\n").split(",")
    if len(p) < 4 or not p[2].isdigit(): continue
    rows.append((p[0], ID2LABEL.get(int(p[2]), f"?{p[2]}"), ",".join(p[3:])))
print(f"{len(rows):,} rows", file=sys.stderr)

out = {"meta": {"checkpoint": CKPT, "train_file": TRAIN,
                "rows": len(rows), "forms": len({r[0] for r in rows}),
                "vocab": len(vocab), "base_vocab": BASE_VOCAB}}

# ---- 1. composition -------------------------------------------------------
by_pool, by_lang, by_label = collections.Counter(), collections.Counter(), collections.Counter()
forms_by_lang, forms_by_pool = collections.defaultdict(set), collections.defaultdict(set)
lang_label_pos = collections.Counter()
for src, lab, _ in rows:
    pl, lg = pool(src), lang_of(src)
    by_pool[pl] += 1; by_lang[lg] += 1; by_label[lab] += 1
    forms_by_lang[lg].add(src); forms_by_pool[pl].add(src)
    if lab not in ("other", "--NONE--"): lang_label_pos[lg] += 1

out["pools"] = [{"name": k, "rows": v, "forms": len(forms_by_pool[k])}
                for k, v in by_pool.most_common()]
out["langs"] = [{"lang": k, "rows": v, "forms": len(forms_by_lang[k]),
                 "labeled": lang_label_pos[k],
                 "labeled_pct": round(100 * lang_label_pos[k] / v, 1)}
                for k, v in by_lang.most_common()]
out["labels"] = [{"label": k, "rows": v} for k, v in by_label.most_common()]
# Supported classes the corpus never shows the model at all.
out["meta"]["classes_total"] = len(FT)
out["meta"]["classes_present"] = len(by_label)
out["missing_labels"] = sorted(set(FT) - set(by_label))

# ---- 2. tokenization ------------------------------------------------------
HINT = "**hint"
hint_counts = collections.Counter()
feat_counts = collections.Counter()
for _, _, text in rows:
    for w in text.split(" "):
        if w.startswith(HINT): hint_counts[w[len(HINT):]] += 1
        elif w.startswith("**maxlen"): feat_counts["**maxlen"] += 1
        elif w.startswith("**inputmode"): feat_counts["**inputmode"] += 1
        elif "..." in w: feat_counts["select_option range"] += 1
# The hint is injected as a bare "**hint<class>" word. It is NOT a single vocab
# entry -- the sentencepiece model shreds it -- so measure what each one costs.
out["hints"] = [{"hint": k or "(none)", "n": v,
                 "pieces": len(tok.tokenize("**hint" + k)),
                 "example_pieces": tok.tokenize("**hint" + k)}
                for k, v in hint_counts.most_common()]
_hp = sum(h["n"] * h["pieces"] for h in out["hints"])
_hn = sum(h["n"] for h in out["hints"])
out["meta"]["hint_tokens_total"] = _hp
out["meta"]["hint_tokens_mean"] = round(_hp / max(_hn, 1), 2)
out["meta"]["feature_tokens"] = {
    k: {"n": v, "pieces": len(tok.tokenize(k if k.startswith("**") else "1...12"))}
    for k, v in feat_counts.items()}
out["features"] = [{"feature": k, "n": v} for k, v in feat_counts.most_common()]

# Worked example: a real labeled Japanese postal-code field.
example = None
for src, lab, text in rows:
    if lang_of(src) == "ja" and lab == "postal-code":
        cur, prev, nxt = split_context(text)
        if cur and prev:
            # The hint is the first word of the current section; count its
            # pieces exactly rather than pattern-matching the token strings.
            first = cur.split(" ")[0]
            example = {"src": src, "label": lab, "raw": text,
                       "sections": {"current": cur, "previous": prev, "next": nxt},
                       "hint_word": first,
                       "hint_pieces": len(tok.tokenize(first)) if first.startswith("**hint") else 0,
                       "tokens": {k: tok.tokenize(v) for k, v in
                                  (("current", cur), ("previous", prev), ("next", nxt))}}
            break
out["example"] = example

# ---- 3. fertility + UNK, per language -------------------------------------
UNK = tok.unk_token_id
fert = collections.defaultdict(lambda: {"fields": 0, "tokens": 0, "unk": 0, "chars": 0})
for src, _, text in rows:
    lg = lang_of(src)
    cur = split_context(text)[0]
    if not cur: continue
    ids = tok(cur, add_special_tokens=False)["input_ids"]
    f = fert[lg]
    f["fields"] += 1; f["tokens"] += len(ids)
    f["unk"] += sum(1 for i in ids if i == UNK); f["chars"] += len(cur)
out["fertility"] = [
    {"lang": k, "fields": v["fields"],
     "tokens_per_field": round(v["tokens"] / v["fields"], 2),
     "tokens_per_100_chars": round(100 * v["tokens"] / max(v["chars"], 1), 1),
     "unk_per_1k": round(1000 * v["unk"] / max(v["tokens"], 1), 2)}
    for k, v in sorted(fert.items(), key=lambda kv: -kv[1]["fields"])]

# ---- 3b. how the vocabulary was CHOSEN ------------------------------------
# Reproduced exactly (union == 14,596) by re-running prune_vocab's selection on
# the corpus it was built from. See /tmp/vocab_attrib.py.
out["tokenizer_build"] = json.load(open(os.path.join(HERE, "vocab_attrib.json"), encoding="utf-8"))

# Which languages the SHIPPED vocabulary actually covers: tokenize each
# language's 2,000 most frequent words (wordfreq) and measure how often the
# tokenizer has to fall back to <unk>, plus how many pieces a word costs.
from wordfreq import top_n_list, available_languages
IN_CORPUS = {l["lang"] for l in out["langs"]}
PROBE_LANGS = ["en","de","pl","ja","fr","es","it","nl","pt","sv","da","fi","cs",
               "ro","hu","tr","uk","ru","el","bg","ko","ar","zh","hi","he","vi","th"]
avail = set(available_languages())
cov = []
for lg in PROBE_LANGS:
    if lg not in avail: continue
    words = top_n_list(lg, 2000)
    if not words: continue
    clean = pieces = 0
    for w in words:
        ids = tok(w, add_special_tokens=False)["input_ids"]
        pieces += len(ids)
        if UNK not in ids: clean += 1
    cov.append({"lang": lg, "words": len(words),
                "clean_pct": round(100 * clean / len(words), 1),
                "pieces_per_word": round(pieces / len(words), 2),
                "in_corpus": lg in IN_CORPUS})
out["lang_coverage"] = sorted(cov, key=lambda c: -c["clean_pct"])

# ---- 4. vocab script mix --------------------------------------------------
scripts = collections.Counter(script_of(t) for t in vocab)
out["vocab_scripts"] = [{"script": k, "n": v} for k, v in scripts.most_common()]

json.dump(out, open(os.path.join(HERE, "corpus_report.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("wrote data_tools/corpus_report.json")
print(f"  rows {out['meta']['rows']:,}  forms {out['meta']['forms']:,}  vocab {out['meta']['vocab']:,}")
for f in out["fertility"][:8]:
    print(f"  {f['lang']:6s} {f['fields']:7,d} fields  {f['tokens_per_field']:5.2f} tok/field  "
          f"{f['unk_per_1k']:5.2f} UNK/1k")
