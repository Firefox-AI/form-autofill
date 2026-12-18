"""Does quantizing the fusion head to int8 cost accuracy?

Runs the FULL shipped ONNX path (int8 encoder -> masked-mean pooling -> fused
1920 -> head) twice, changing only the head: fp32 (what v1.0.0 ships) vs q8.
Encoder embeddings are computed ONCE and reused, so the only difference between
the two columns is the head's numerics.
"""
import sys, os, json, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
os.chdir(os.path.join(HERE, ".."))
import onnxruntime as ort
from tokenizers import Tokenizer
from dotraining import split_context, strip_type_marker, classify_locale, fieldNamesCloseDict, ENGLISH_LOCALES
from build_dataset import load_field_types

ENC   = "onnx/quantization/worldja2-4Ltop2/encoder/onnx/model_quantized.onnx"
TOKJ  = "onnx/quantization/worldja2-4Ltop2/encoder/tokenizer.json"
HEAD32, HEAD8 = "/tmp/headq/onnx/model.onnx", "/tmp/headq/out/model_quantized.onnx"
HEADJ = "onnx/quantization/worldja2-4Ltop2/head/head.json"

FT = load_field_types("dotraining.py"); inv = {v: k for k, v in FT.items()}
EN = {l.lower() for l in ENGLISH_LOCALES} | {"en"}; DEF = {"de", "at", "ch"}
id2label = {int(k): v for k, v in json.load(open(HEADJ, encoding="utf-8"))["id2label"].items()}
leak = set(l.split(",", 1)[0] for l in open("training-world-ja2.txt", encoding="utf-8"))

def load(p, drop=False, keep=None):
    out = []
    for line in open(p, encoding="utf-8"):
        q = line.rstrip("\n").split(",")
        if len(q) < 4: continue
        if drop and q[0] in leak: continue
        lg = q[0].split("_")[1] if q[0].startswith("TAILGOLD_") else classify_locale(q[0])[1]
        if keep and not keep(lg): continue
        g = inv.get(int(q[2]))
        if g: out.append((q[0], g, ",".join(q[3:])))
    return out

SETS = {
 "JP holdout":   load("testing-ja.txt"),
 "DE holdout":   load("testing-de-holdout.txt"),
 "PL held-out":  load("testing-pl.txt"),
 "TAIL":         load("testing-world.txt", True, lambda l: l not in EN | DEF | {"pl"}),
 "TAIL-GOLD":    load("testing-tailgold-hint.txt"),
 "EN (world)":   load("testing-world.txt", True, lambda l: l in EN),
 "IN-DIST":      load("testing-world-ja2.txt"),
}
for k, v in SETS.items(): print(f"{k}: {len(v)} rows", file=sys.stderr)

tok = Tokenizer.from_file(TOKJ)
tok.enable_truncation(max_length=512)
enc = ort.InferenceSession(ENC, providers=["CPUExecutionProvider"])
h32 = ort.InferenceSession(HEAD32, providers=["CPUExecutionProvider"])
h8  = ort.InferenceSession(HEAD8,  providers=["CPUExecutionProvider"])

# ---- one embedding per unique section string (incl. "" for absent neighbours)
need = {""}
rows_sections = {}
for sn, rows in SETS.items():
    secs = [split_context(ml) for _, _, ml in rows]
    rows_sections[sn] = secs
    for cur, prv, nxt in secs: need.update((cur, prv, nxt))
need = sorted(need)
print(f"\nunique section strings to embed: {len(need):,}", file=sys.stderr)

emb = {}
B = 256
for i in range(0, len(need), B):
    chunk = need[i:i+B]
    encs = tok.encode_batch(chunk)
    L = max(len(e.ids) for e in encs)
    ids = np.zeros((len(chunk), L), dtype=np.int64)
    am  = np.zeros((len(chunk), L), dtype=np.int64)
    for j, e in enumerate(encs):
        ids[j, :len(e.ids)] = e.ids; am[j, :len(e.ids)] = 1
    out = enc.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": am,
                                          "token_type_ids": np.zeros_like(ids)})[0]
    m = am[..., None].astype(np.float32)
    pooled = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)   # masked mean
    for j, s in enumerate(chunk): emb[s] = pooled[j]
    if i % (B*40) == 0: print(f"  embedded {i+len(chunk):,}/{len(need):,}", file=sys.stderr, flush=True)

is_close = lambda g, p: g == p or (p in fieldNamesCloseDict and g in fieldNamesCloseDict[p])
res = {"sets": [], "head_fp32_bytes": os.path.getsize(HEAD32), "head_q8_bytes": os.path.getsize(HEAD8)}
maxdiff_all = 0.0; disagree_all = 0; total_all = 0
for sn, rows in SETS.items():
    secs = rows_sections[sn]
    fused = np.stack([np.concatenate([emb[c], emb[p], emb[n], emb[c]-emb[p], emb[c]-emb[n]])
                      for c, p, n in secs]).astype(np.float32)
    l32 = np.concatenate([h32.run(["logits"], {"fused": fused[i:i+512]})[0] for i in range(0, len(fused), 512)])
    l8  = np.concatenate([h8 .run(["logits"], {"fused": fused[i:i+512]})[0] for i in range(0, len(fused), 512)])
    p32 = [id2label[int(i)] for i in l32.argmax(1)]
    p8  = [id2label[int(i)] for i in l8.argmax(1)]
    gold = [g for _, g, _ in rows]
    md = float(np.abs(l32 - l8).max()); dis = int((l32.argmax(1) != l8.argmax(1)).sum())
    maxdiff_all = max(maxdiff_all, md); disagree_all += dis; total_all += len(rows)
    a32 = 100 * sum(g == p for g, p in zip(gold, p32)) / len(rows)
    a8  = 100 * sum(g == p for g, p in zip(gold, p8))  / len(rows)
    c32 = 100 * sum(is_close(g, p) for g, p in zip(gold, p32)) / len(rows)
    c8  = 100 * sum(is_close(g, p) for g, p in zip(gold, p8))  / len(rows)
    res["sets"].append({"name": sn, "rows": len(rows), "acc_fp32": round(a32, 2), "acc_q8": round(a8, 2),
                        "close_fp32": round(c32, 2), "close_q8": round(c8, 2),
                        "delta": round(a8 - a32, 2), "max_logit_diff": round(md, 5), "argmax_disagree": dis})
    print(f"[{sn}] fp32 {a32:.2f}% -> q8 {a8:.2f}% ({a8-a32:+.2f})  maxdiff {md:.4f}  disagree {dis}/{len(rows)}",
          file=sys.stderr, flush=True)
res["overall"] = {"max_logit_diff": round(maxdiff_all, 5), "argmax_disagree": disagree_all, "rows": total_all}
json.dump(res, open(os.path.join(HERE, "head_q8_eval.json"), "w"), indent=1)

print("\n" + "=" * 86)
print(f"{'slice':14}{'rows':>8}{'head fp32':>12}{'head q8':>11}{'delta':>9}{'maxdiff':>11}{'disagree':>11}")
for s in res["sets"]:
    print(f"{s['name']:14}{s['rows']:>8,}{s['acc_fp32']:>11.2f}%{s['acc_q8']:>10.2f}%"
          f"{s['delta']:>+9.2f}{s['max_logit_diff']:>11.4f}{s['argmax_disagree']:>11}")
print(f"\nhead fp32 {res['head_fp32_bytes']/1048576:.2f}MB -> q8 {res['head_q8_bytes']/1048576:.2f}MB")
print(f"overall: max logit diff {maxdiff_all:.4f}, {disagree_all} argmax disagreements / {total_all:,} rows")
