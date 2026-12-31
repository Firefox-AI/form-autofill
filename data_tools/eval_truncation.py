"""What does truncating the encoder's input cost in accuracy?

Runs the full shipped ONNX path (int8 encoder -> masked-mean pooling -> fused
1920 -> fp32 head) at several `max_length` settings. Only the tokenizer's
truncation changes between columns.

This is the TWO-HEAD path, so truncation applies per SECTION (cur / prev / next
are encoded separately). That matters: in the single-head path the three are
concatenated as `cur ++ bb-prev ++ aa-next`, so truncating there removes the
NEXT-field context first and the two are not comparable.
"""
import sys, os, json, collections, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# append (not insert): the repo root holds a `datasets/` directory that would
# otherwise shadow the HuggingFace `datasets` package dotraining imports.
sys.path.append(HERE); sys.path.append(os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))

import onnxruntime as ort
from tokenizers import Tokenizer
from dotraining import split_context, classify_locale, fieldNamesCloseDict, ENGLISH_LOCALES
from build_dataset import load_field_types

ENC = "onnx/quantization/worldja2-4Ltop2/encoder/onnx/model_quantized.onnx"
TOKJ = "onnx/quantization/worldja2-4Ltop2/encoder/tokenizer.json"
HEAD = "onnx/quantization/worldja2-4Ltop2/head/model_inlined.onnx"
HEADJ = "onnx/quantization/worldja2-4Ltop2/head/head.json"

LIMITS = [8, 12, 16, 24, 32, 48, 64, 96, 128, 512]

FT = load_field_types("dotraining.py"); inv = {v: k for k, v in FT.items()}
id2label = {int(k): v for k, v in json.load(open(HEADJ, encoding="utf-8"))["id2label"].items()}
EN = {l.lower() for l in ENGLISH_LOCALES} | {"en"}
DEF = {"de", "at", "ch"}
leak = set(l.split(",", 1)[0] for l in open("local-data/runs/training-world-ja2.txt",
                                            encoding="utf-8"))


def load(p, drop=False, keep=None):
    out = []
    path = p if os.path.exists(p) else os.path.join("local-data/runs", p)
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        q = line.rstrip("\n").split(",")
        if len(q) < 4:
            continue
        if drop and q[0] in leak:
            continue
        lg = q[0].split("_")[1] if q[0].startswith("TAILGOLD_") else classify_locale(q[0])[1]
        if keep and not keep(lg):
            continue
        g = inv.get(int(q[2]))
        if g:
            out.append((q[0], g, ",".join(q[3:])))
    return out


SETS = {
    "IN-DIST": load("testing-world-ja2.txt"),
    "JP holdout": load("testing-ja.txt"),
    "DE holdout": load("testing-de-holdout.txt"),
    "PL held-out": load("testing-pl.txt"),
    "TAIL-GOLD": load("testing-tailgold-hint.txt"),
    "TAIL": load("testing-world.txt", True, lambda l: l not in EN | DEF | {"pl"}),
}
SETS = {k: v for k, v in SETS.items() if v}
for k, v in SETS.items():
    print(f"{k}: {len(v):,} rows", file=sys.stderr)

enc = ort.InferenceSession(ENC, providers=["CPUExecutionProvider"])
head = ort.InferenceSession(HEAD, providers=["CPUExecutionProvider"])

need = {""}
rows_sections = {}
for sn, rows in SETS.items():
    secs = [split_context(ml) for _, _, ml in rows]
    rows_sections[sn] = secs
    for c, p, n in secs:
        need.update((c, p, n))
need = sorted(need)
print(f"unique section strings: {len(need):,}\n", file=sys.stderr)

is_close = lambda g, p: g == p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
results = collections.defaultdict(dict)
truncated_frac = {}

for lim in LIMITS:
    tok = Tokenizer.from_file(TOKJ)
    tok.enable_truncation(max_length=lim)
    tok_full = Tokenizer.from_file(TOKJ)
    tok_full.enable_truncation(max_length=512)

    emb = {}
    B = 256
    ntrunc = 0
    for i in range(0, len(need), B):
        chunk = need[i:i + B]
        encs = tok.encode_batch(chunk)
        full = tok_full.encode_batch(chunk)
        ntrunc += sum(1 for a, b in zip(encs, full) if len(a.ids) < len(b.ids))
        L = max(len(e.ids) for e in encs)
        ids = np.zeros((len(chunk), L), dtype=np.int64)
        am = np.zeros((len(chunk), L), dtype=np.int64)
        for j, e in enumerate(encs):
            ids[j, :len(e.ids)] = e.ids
            am[j, :len(e.ids)] = 1
        out = enc.run(["last_hidden_state"],
                      {"input_ids": ids, "attention_mask": am,
                       "token_type_ids": np.zeros_like(ids)})[0]
        m = am[..., None].astype(np.float32)
        pooled = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        for j, s in enumerate(chunk):
            emb[s] = pooled[j]
    truncated_frac[lim] = 100 * ntrunc / len(need)

    for sn, rows in SETS.items():
        secs = rows_sections[sn]
        fused = np.stack([np.concatenate([emb[c], emb[p], emb[n],
                                          emb[c] - emb[p], emb[c] - emb[n]])
                          for c, p, n in secs]).astype(np.float32)
        logits = np.concatenate([head.run(["logits"], {"fused": fused[i:i + 512]})[0]
                                 for i in range(0, len(fused), 512)])
        pred = [id2label[int(i)] for i in logits.argmax(1)]
        gold = [g for _, g, _ in rows]
        acc = 100 * sum(g == p for g, p in zip(gold, pred)) / len(rows)
        close = 100 * sum(is_close(g, p) for g, p in zip(gold, pred)) / len(rows)
        results[sn][lim] = (acc, close)
    print(f"  max_length={lim:4d}  ({truncated_frac[lim]:5.1f}% of sections truncated)  "
          + "  ".join(f"{sn} {results[sn][lim][0]:.2f}" for sn in SETS),
          file=sys.stderr, flush=True)

print("\n=== exact accuracy (%) by encoder max_length ===")
hdr = "  " + f"{'set':14s}" + "".join(f"{l:>8d}" for l in LIMITS)
print(hdr); print("  " + "-" * (len(hdr) - 2))
for sn in SETS:
    base = results[sn][512][0]
    print(f"  {sn:14s}" + "".join(f"{results[sn][l][0]:8.2f}" for l in LIMITS))
    print(f"  {'  vs 512':14s}" + "".join(f"{results[sn][l][0]-base:+8.2f}" for l in LIMITS))
print("\n  sections truncated (%):")
print(f"  {'':14s}" + "".join(f"{truncated_frac[l]:8.1f}" for l in LIMITS))
json.dump({"limits": LIMITS, "truncated_pct": truncated_frac,
           "results": {k: {str(l): v for l, v in d.items()} for k, d in results.items()}},
          open("data_tools/truncation_sweep.json", "w"), indent=1)
print("\nwrote data_tools/truncation_sweep.json")
