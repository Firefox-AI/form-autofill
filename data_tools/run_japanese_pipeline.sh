#!/usr/bin/env bash
# Japanese training-data pipeline: CC index -> forms -> LLM labels -> dotraining rows.
# Mirrors run_polish_pipeline.sh (which produced training-pl.txt, +5.4pp Polish).
#
# WHY: all 128 Japanese training forms today are synthetic GEN_ja-JP_* from 27
# generator templates -- only 250 distinct Japanese strings total, and 49% of the
# Japanese vocabulary in the test set never appears in training.
#
# FURIGANA: Japanese forms have セイ/メイ/フリガナ name-reading fields. Firefox has NO
# storage slot for them (AddressRecord = name/given-name/additional-name/family-name),
# so build_dataset's NOMINAL_MAP collapsing phonetic-* -> given-name/family-name would
# teach the model to fill KANJI into a KANA field = a wrong fill. The build step forces
# phonetic-* -> other. Raw terra labels keep the distinction in the .jsonl so the
# decision is reversible if Firefox ever adds alternative-name support.
#
# JAPANESE GOTCHA: katakana アドレス means EMAIL/URL (メールアドレス), not postal address.
# Only kanji 住所 counts. See japanese_gates.py DECOY.
#
# Usage: bash data_tools/run_japanese_pipeline.sh <step>
#   step = query | shuffle | fetch-general | fetch-address | audit | label | build
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
CRAWL="${CRAWL:-CC-MAIN-2026-34}"
DIR="data/cc_japanese_2026"          # gitignored: scraped HTML must never be committed
CANDS="/tmp/cc_warc/ja_candidates.csv"
SHUF="/tmp/cc_warc/ja_shuf.csv"
GENERAL="$DIR/japanese_forms.csv"
ADDRESS="$DIR/japanese_address_forms.csv"
LABELED="$DIR/labeled_terra.jsonl"
HINTS="cart,order,checkout,contact,register,account,entry,shop,form,inquiry,regist,mypage,member,shiharai,chumon,toiawase"

step="${1:-}"
mkdir -p /tmp/cc_warc "$DIR"

if [ "$step" = query ]; then
  # 'jpn' is ISO-639-3 as stored in the index. Japanese is a larger share of CC than
  # Polish, so 150k candidates should comfortably cover a ~1.5k-form target.
  URL_HINTS="$HINTS" $PY data_tools/cc_index_query.py "$CRAWL" jpn 150000 jp
  cp /tmp/cc_warc/index_candidates.csv "$CANDS"
fi

if [ "$step" = shuffle ]; then
  # LOAD-BEARING: index rows are domain-clustered; unshuffled, PER_DOMAIN=3 rejects
  # ~90% of fetches (measured 2.5% vs 23.75% keep rate on Polish).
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

if [ "$step" = fetch-general ]; then
  GATE=keyword LANG_PRIMARY=jpn PER_DOMAIN=3 WORKERS=8 OUT_CSV="$GENERAL" \
    $PY data_tools/cc_index_fetch.py "${TARGET:-700}" "$SHUF"
fi

if [ "$step" = fetch-address ]; then
  GATE=japanese LANG_PRIMARY=jpn PER_DOMAIN=3 WORKERS=8 OUT_CSV="$ADDRESS" \
    $PY data_tools/cc_index_fetch.py "${TARGET:-1000}" "$SHUF"
fi

if [ "$step" = audit ]; then
  $PY data_tools/audit_japanese_forms.py "$ADDRESS" || true
  $PY data_tools/audit_japanese_forms.py "$GENERAL" || true
fi

if [ "$step" = label ]; then
  # COSTS MONEY. ~$0.296 per 1k fields measured. ~1.7k forms x ~9 fields ~= 15k fields ~= $4.50.
  $PY data_tools/llm_label_forms.py --out "$LABELED" --model gpt-5.6-terra --budget 8 \
      --set address:"${ADDRESS%.csv}_bal.csv" --set all:"${GENERAL%.csv}_bal.csv"
fi

if [ "$step" = build ]; then
  # JP_ prefix -> classify_locale reports ('JP','jp',False). --phonetic-other forces
  # furigana fields to 'other' instead of NOMINAL_MAP's given-name/family-name.
  $PY data_tools/build_german_dataset.py --inp "$LABELED" --out training-ja.txt \
      --prefix JP_ --phonetic-other --phonetic-detect
fi

if [ "$step" = finish ]; then
  # Everything after labeling: build JP rows -> rebuild the world mix -> re-prune the
  # vocab with Japanese folded in -> report the size. Training is launched separately.
  $PY data_tools/build_german_dataset.py --inp "$LABELED" --out training-ja.txt \
      --prefix JP_ --phonetic-other --phonetic-detect
  $PY data_tools/build_world_dataset.py --cap 20000 --out training-world-ja.txt \
      --inputs training-endemulti.txt training-pl-tr.txt training-ja.txt
  cp testing-world.txt testing-world-ja.txt      # test set unchanged; variant needs the pair
  $PY data_tools/vocab_size_probe.py --corpus training-world-ja.txt testing-world-ja.txt
  echo
  echo "Next: pick a keep-top setting from the table above, then:"
  echo "  .venv/bin/python -I prune_vocab.py --model microsoft/Multilingual-MiniLM-L12-H384 \\"
  echo "      --corpus training-world-ja.txt testing-world-ja.txt --min-count 2 \\"
  echo "      --keep-top-tokens en:4000,de:4000,pl:4000,ja:2000 --out /tmp/minilm-pruned-worldja"
  echo "  .venv/bin/python -I data_tools/train_world_local.py --base /tmp/minilm-pruned-worldja \\"
  echo "      --layers 4 --keep-top 2 --epochs 6 --suffix=-worldja4Ltop2"
fi
