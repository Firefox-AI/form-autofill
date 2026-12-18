"""Back-apply the German label fixes into labeled_terra.jsonl.

The tie-break edited only the processed training-ende.txt. build_german_dataset.py
builds the DE rows from labeled_terra.jsonl in field order (one row per
rec['fields'][i]), so the k-th DE row of a form corresponds to fields[k]. By
diffing the pre-cleanup backup against the cleaned training file BY ROW POSITION
we recover (src, field_index, new_label) exactly -- no (src,field) ambiguity --
and write the new label name into rec['fields'][i]['label'].

Keeps the JSONL consistent so a future rebuild won't revert the fixes.

Usage: .venv/bin/python data_tools/back_apply_de_fixes.py [--dry-run]
"""
import sys, os, json, shutil, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from collections import defaultdict, Counter
from dotraining import ignoreLineCount, fieldTypesReversedDict

ap = argparse.ArgumentParser()
ap.add_argument("--pre", default="training-ende-precleanup.txt")
ap.add_argument("--post", default="training-ende.txt")
ap.add_argument("--jsonl", default="data/cc_german_2026/labeled_terra.jsonl")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

def label_of(line):
    p = line.rstrip("\n").split(",", ignoreLineCount + 1)
    if len(p) < ignoreLineCount + 2:
        return None, None
    return p[0], p[ignoreLineCount]

pre = open(args.pre, encoding="utf-8").readlines()
post = open(args.post, encoding="utf-8").readlines()
assert len(pre) == len(post), f"row count mismatch {len(pre)} != {len(post)}"

# Walk both files in lockstep; track a per-src field index over ROWS of that src
# (file order == fields order). Record DE rows whose label changed.
de_idx = Counter()                 # src -> next field index
fixes = defaultdict(dict)          # src -> {field_index: new_label_name}
for a, b in zip(pre, post):
    src_a, la = label_of(a)
    src_b, lb = label_of(b)
    if src_a is None:
        continue
    assert src_a == src_b, f"row src mismatch: {src_a} vs {src_b} (files not aligned)"
    is_de = src_a.startswith("DE_")
    i = de_idx[src_a] if is_de else None
    if is_de:
        de_idx[src_a] += 1
        if la != lb:
            fixes[src_a][i] = fieldTypesReversedDict[int(lb)]

n_fix = sum(len(v) for v in fixes.values())
print(f"DE fixes to back-apply: {n_fix} across {len(fixes)} forms")

# Apply into the JSONL, keyed by form_hash (src = 'DE_' + form_hash).
records = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]
applied = 0; oob = 0; missing = 0; changed_forms = 0
by_hash = {}
for rec in records:
    by_hash.setdefault("DE_" + rec.get("form_hash", ""), rec)
for src, idxmap in fixes.items():
    rec = by_hash.get(src)
    if rec is None:
        missing += len(idxmap); continue
    nf = len(rec.get("fields", []))
    touched = False
    for i, name in idxmap.items():
        if i >= nf:
            oob += 1; continue
        if rec["fields"][i].get("label") != name:
            rec["fields"][i]["label"] = name
            applied += 1; touched = True
    if touched:
        changed_forms += 1

print(f"applied {applied} field labels in {changed_forms} forms | "
      f"out-of-range {oob} | form_hash not found {missing}")
if args.dry_run:
    print("[dry-run] JSONL not written")
    sys.exit(0)
backup = args.jsonl + ".precleanup.bak"
if not os.path.exists(backup):
    shutil.copy2(args.jsonl, backup)
    print(f"backed up JSONL -> {backup}")
else:
    print(f"backup exists, leaving it: {backup}")
with open(args.jsonl, "w", encoding="utf-8") as fh:
    for rec in records:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"wrote {args.jsonl} ({len(records)} records)")
