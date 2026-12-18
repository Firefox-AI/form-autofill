"""Apply confirmed OOF tie-break corrections to the training set.

Reads confirmed_fixes.csv (from oof_tiebreak.py: rows where the sol arbiter
disagreed with the terra label) and rewrites training-ende.txt, replacing the
label of each matching (src, field) row with the arbiter's verdict. Backs up the
original to training-ende-precleanup.txt first (never overwrites an existing
backup). '__skip__' -> 'other'.

Usage: .venv/bin/python data_tools/apply_oof_fixes.py [--train training-ende.txt] [--fixes confirmed_fixes.csv] [--dry-run]
"""
import sys, os, csv, shutil, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
csv.field_size_limit(10 ** 7)
from collections import Counter
from dotraining import ignoreLineCount, fieldTypesDict, fieldTypesReversedDict
from build_dataset import adjusted_field_name

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="training-ende.txt")
ap.add_argument("--fixes", default="confirmed_fixes.csv")
ap.add_argument("--backup", default="")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

# Normalize EVERY label through the SAME taxonomy the dataset build uses
# (adjusted_field_name -> SUPPORTED_FIELDS + NOMINAL_MAP, else 'other'). This keeps
# fixes inside the model's live label space: types outside it (e.g. loginname, which
# has id 66 while num_labels=66 -> out of range -> CUDA device-side assert) collapse
# to 'other'. Used for dedup, no-op detection, AND the written index.
def canon(x):
    if x in ("__skip__", "", None, "other"):
        return "other"
    return adjusted_field_name(x) or "other"
def ft_index(name):
    return fieldTypesDict.get(canon(name), fieldTypesDict["other"])

# Key fixes on (src, field, canon(terra)) so a correction only touches rows whose
# CURRENT label is the one sol overruled -- sibling fields that share a name but
# carry a different (correct) label are left alone. If the same key maps to more
# than one distinct arbiter verdict (two same-named fields sol judged differently),
# it is ambiguous -> skip it rather than guess.
fix_sets = {}   # (src, field, canon_terra) -> set(canon_arbiter)
raw = 0
for r in csv.DictReader(open(args.fixes, encoding="utf-8")):
    raw += 1
    fix_sets.setdefault((r["src"], r["field"], canon(r["terra"])), set()).add(canon(r["arbiter"]))
fixes = {}
ambig_keys = 0
for k, verdicts in fix_sets.items():
    verdicts.discard(k[2])          # drop no-ops (arbiter == terra after canon)
    if len(verdicts) == 1:
        fixes[k] = next(iter(verdicts))
    elif len(verdicts) > 1:
        ambig_keys += 1
print(f"{raw} fix rows -> {len(fix_sets)} keys -> {len(fixes)} applicable "
      f"(dropped {ambig_keys} ambiguous, rest no-ops)")

backup = args.backup or (os.path.splitext(args.train)[0] + "-precleanup.txt")
rows = open(args.train, encoding="utf-8").readlines()

# The arbiter judged ONE field, identified by the representative mlData that
# oof_tiebreak used: the FIRST training row matching (src, field, FT[terra]).
# Resolve each applicable fix to that exact mlData, then flip only rows whose
# (src, mlData) match it -- i.e. the arbitrated field and any byte-identical twin
# (identical tokens must get an identical label). This sidesteps the ambiguity of
# empty/duplicate field names entirely.
rep = {}   # (src, field, terra_idx) -> first mlData seen
for line in rows:
    p = line.rstrip("\n").split(",", ignoreLineCount + 1)
    if len(p) < ignoreLineCount + 2:
        continue
    k = (p[0], p[1], p[ignoreLineCount])
    rep.setdefault(k, p[ignoreLineCount + 1])

targets = {}   # (src, mlData) -> verdict label
unresolved = 0
for (src, field, cterra), verdict in fixes.items():
    terra_idx = str(fieldTypesDict.get(cterra, fieldTypesDict["other"]))
    ml = rep.get((src, field, terra_idx))
    if ml is None:
        unresolved += 1; continue
    targets[(src, ml)] = verdict

applied = Counter(); newlines = []; changed = 0
for line in rows:
    p = line.rstrip("\n").split(",", ignoreLineCount + 1)
    if len(p) < ignoreLineCount + 2:
        newlines.append(line); continue
    tkey = (p[0], p[ignoreLineCount + 1])
    if tkey in targets:
        idx = ft_index(targets[tkey])
        if idx is not None and str(idx) != p[ignoreLineCount]:
            old = fieldTypesReversedDict.get(int(p[ignoreLineCount]), "other")
            applied[f"{canon(old)}->{targets[tkey]}"] += 1
            p[ignoreLineCount] = str(idx); changed += 1
        newlines.append(",".join(p) + "\n")
    else:
        newlines.append(line)

print(f"resolved {len(targets)} target fields ({unresolved} unresolvable) | rows changed: {changed}")
if args.dry_run:
    print("[dry-run] no files written")
    sys.exit(0)
if not os.path.exists(backup):
    shutil.copy2(args.train, backup)
    print(f"backed up original -> {backup}")
else:
    print(f"backup already exists, leaving it: {backup}")
with open(args.train, "w", encoding="utf-8") as fh:
    fh.writelines(newlines)
print(f"wrote cleaned {args.train} ({len(newlines)} rows)")
