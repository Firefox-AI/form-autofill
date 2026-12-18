#!/usr/bin/env bash
# Polish training-data pipeline: CC index -> forms -> LLM labels -> dotraining rows.
#
# Produces a SEPARATE dataset (training-pl.txt, source prefix PL_) that can be
# concatenated with training-ende.txt or trained on alone. Nothing here touches the
# existing corpora. Mirrors the German recipe that produced the v0.3.5 German win.
#
# TWO POOLS, like German (measured address density in each):
#   address pool  GATE=polish   field-level gate   German equivalent ran 83% density
#   general pool  GATE=keyword  page-level gate    German equivalent ran  8% density
# The general pool supplies realistic negatives and messy forms; the address pool is
# what actually teaches Polish address structure. Mining only the general pool (the
# first thing we tried) lands ~7% address density and would waste most of the budget.
#
# WHY THE INDEX PATH, NOT WARC SCANNING: Polish is ~1.3% of CommonCrawl. Measured on a
# full 900MB WARC, brute-force scanning (data_tools/mine_polish_warc.py) yields ~18
# Polish forms, of which ~1 has an address field -> ~3000 WARCs (~2.7TB) for 3k address
# forms. The columnar index fetches one ~65KB byte-range per page instead.
#
# THE SHUFFLE IN STEP 2 IS LOAD-BEARING: index rows arrive clustered by domain (one
# domain had 1546 consecutive rows), so PER_DOMAIN=3 rejects almost everything.
# Measured keep rate: 2.5% unshuffled vs 23.75% shuffled -- a 10x difference.
#
# POLISH GOTCHA: bare "adres" is not address evidence. "Adres e-mail" and "Adres strony
# internetowej" (WordPress comment forms) are ~51% of loose-gate hits. See polish_gates.py.
#
# Usage: bash data_tools/run_polish_pipeline.sh <step>
#   step = query | shuffle | fetch-general | fetch-address | audit | label | build
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
CRAWL="${CRAWL:-CC-MAIN-2026-34}"
DIR="data/cc_polish_2026"            # gitignored: scraped HTML must never be committed
CANDS="/tmp/cc_warc/pl_candidates.csv"
SHUF="/tmp/cc_warc/pl_shuf.csv"
GENERAL="$DIR/polish_forms.csv"
ADDRESS="$DIR/polish_address_forms.csv"
REUSED="$DIR/polish_from_mined2026.csv"   # 309 Polish forms recovered free from cc_mined_2026
LABELED="$DIR/labeled_terra.jsonl"   # .jsonl is NOT Metaflow-packaged; keeps scraped text out of the bake
HINTS="koszyk,zamowienie,zamow,kasa,kontakt,rejestrac,konto,adres,dostaw,platnosc,wysylka,formularz,checkout,register,account"

step="${1:-}"

if [ "$step" = query ]; then
  # 'pol' is ISO-639-3 as stored in the index. 250k because the address gate keeps
  # only ~1.6% of candidates, so 3k address forms needs ~190k fetches.
  URL_HINTS="$HINTS" $PY data_tools/cc_index_query.py "$CRAWL" pol 250000 pl
  cp /tmp/cc_warc/index_candidates.csv "$CANDS"
fi

if [ "$step" = shuffle ]; then
  $PY -c "
import csv,random
csv.field_size_limit(10**7)
rows=list(csv.DictReader(open('$CANDS',encoding='utf-8')))
random.seed(0); random.shuffle(rows)
fn=['warc_filename','offset','length','url','content_languages']
w=csv.DictWriter(open('$SHUF','w',newline='',encoding='utf-8'),fieldnames=fn); w.writeheader()
for r in rows: w.writerow({k:r[k] for k in fn})
print('shuffled',len(rows),'->','$SHUF')"
fi

# Both fetch steps are resumable: a rerun skips form_hashes already in either CSV.
if [ "$step" = fetch-general ]; then
  # ~23% keep rate, ~11 fetches/s at WORKERS=8.
  GATE=keyword LANG_PRIMARY=pol PER_DOMAIN=3 WORKERS=8 OUT_CSV="$GENERAL" \
    $PY data_tools/cc_index_fetch.py "${TARGET:-3000}" "$SHUF"
fi

if [ "$step" = fetch-address ]; then
  # ~1.6% keep rate -- this is the long one; run it in the background.
  GATE=polish LANG_PRIMARY=pol PER_DOMAIN=3 WORKERS=8 OUT_CSV="$ADDRESS" \
    $PY data_tools/cc_index_fetch.py "${TARGET:-3000}" "$SHUF"
fi

if [ "$step" = audit ]; then
  $PY data_tools/audit_polish_forms.py "$GENERAL"
  [ -f "$ADDRESS" ] && $PY data_tools/audit_polish_forms.py "$ADDRESS"
fi

if [ "$step" = label ]; then
  # COSTS MONEY. Measured: $0.296 per 1k fields (from the EN run: 34,922 fields = $10.34).
  # Polish corpus is 51,990 fields -> ~$15.40. Budget headroom matters: if the cap trips
  # mid-run, partially-labeled forms are DROPPED by the builder (unlabeled-skipped).
  # Two --set tags mirror the German run; forms are deduped across sets by form_hash.
  $PY data_tools/llm_label_forms.py --out "$LABELED" --model gpt-5.6-terra --budget 20 \
      --set address:"$ADDRESS" --set all:"$GENERAL" --set all:"$REUSED"
fi

if [ "$step" = build ]; then
  # PL_ prefix -> dotraining classify_locale reports ('PL','pl',False); k-folds group by form.
  $PY data_tools/build_german_dataset.py --inp "$LABELED" --out training-pl.txt --prefix PL_
fi
