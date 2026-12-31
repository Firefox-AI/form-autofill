---
license: apache-2.0
language: [en, de, pl, ja, fr, es, it, nl, pt, da, ro, tr, el, sv, nb, cs, uk, ru, fi, ca, bg, hu]
task_categories: [text-classification]
tags: [autofill, firefox, forms, web]
configs:
  - config_name: commoncrawl
    data_files: data/commoncrawl.parquet
  - config_name: generated
    data_files: data/generated.parquet
  - config_name: mined_de
    data_files: data/mined_de.parquet
  - config_name: mined_en
    data_files: data/mined_en.parquet
  - config_name: mined_ja
    data_files: data/mined_ja.parquet
  - config_name: mined_pl
    data_files: data/mined_pl.parquet
  - config_name: non_address
    data_files: data/non_address.parquet
  - config_name: qa
    data_files: data/qa.parquet
  - config_name: qa_test
    data_files: data/qa_test.parquet
---

# form-autofill-corpus

The training corpus behind `Mozilla/form-autofill-embed` and
`Mozilla/form-autofill-head`. One row per web form, one canonical
schema for every pool, with the provenance of each pool recorded alongside.

'qa' is an original hand-curated dataset.

Tags mark the corpus state at each model release: `v1.0.0` here is the corpus
as it stood when `v1.0.0` shipped there. It does **not** regenerate that
model's training file — the corpus layer was built after the release, and
applying `recipes/world-ja2.yaml` to the `v1.0.0` tag yields 98,912 rows
against the 103,638 the model trained on. The exact row files are kept
separately as check artifacts.

## Schema

| column | meaning |
|---|---|
| `form_id` | `<pool>/<hash>`, globally unique |
| `src_name` | the exact column-0 value in the generated `training-*.txt` |
| `pool` | `generated`, `commoncrawl`, `mined_de/pl/ja/en/fr`, `qa`, `non_address` |
| `lang`, `locale` | mining prefix, else langdetect, else filename locale; `und` when unknown |
| `source_url`, `source_domain` | empty for synthetic forms |
| `form_html` | **sanitized** markup (see below) |
| `fields` | `[{index, id, name, type, label_raw, label_adjusted}]` |
| `label_method` | `constructed`, `consensus`, `llm_terra`, `hand` |
| `label_run_id`, `mined_run_id` | keys into `provenance.yaml` |
| `row_style` | `mined_jsonl` or `html_file` — picks the materialisation path |
| `split_hint` | `train`, `test`, `holdout` — assigned once, never recomputed |
| `content_hash` | sha256 over sanitized html + fields, for dedup |

`label_raw` keeps the pre-normalisation type (`phonetic-given-name`,
`country-name`, …). `label_adjusted` is what Firefox's `getAdjustedFieldName`
collapses it to, and is what the shipped models were trained on. Keeping both
is deliberate: 25 of the 66 field types are collapsed away before training, so
`label_raw` is the only record of them and the only way to train them later
without re-mining.

## Sanitization

`form_html` is not the scraped markup. An allow-list keeps only what the
featurizer reads — `id name type placeholder pattern maxlength inputmode
aria-label value for aria-labelledby role selected label multiple` — and
everything else is discarded. This removes embedded third-party credentials by
construction rather than by matching known secret shapes.

Three rules are load-bearing, all three found by the parity gate rather than
by reading the code. `LabelUtils.findNearbyText` walks backwards on a **10-node
budget**, so *deleting* any node lets the walk reach one further and pick up
label text the model never saw. Everything is therefore blanked in place, never
removed:

| Node | Treatment | Cost of deleting it instead |
|---|---|---|
| `<input type=hidden>` | kept, attributes stripped to `type` | 99.0% parity (German pool) |
| `script style noscript iframe svg template object embed link meta` | emptied in place | 2 of 6,033 German forms |
| HTML comments | replaced with `<!---->` | 6 of 400 QA forms |

One pool-dependent exception, and it is a real weakening of the guarantee:
full-page saves (`generated`, `commoncrawl`, `qa`, `non_address`) put CSS and JS
**text** where `findNearbyText` can reach it — selector names like
`back-button advertising cookies` genuinely end up in a field's label context.
Emptying `<script>`/`<style>` there changes 21 of 446 QA forms. For those pools
the text is preserved and only credential-shaped substrings are redacted, with a
length-preserving replacement so tokenisation is unchanged. That is **pattern
matching, not an allow-list**: it catches the shapes enumerated in
`corpus/sanitize.py` and would miss a novel one. The mined pools — the ones that
actually carry the push-blocking secrets — get the stronger treatment, since
emptying is verified safe there.

Every shard is gated: ingest re-featurizes every form through the full training
pipeline — `fillable_fields`, the regex hint, and `tokenize_elements` — and
refuses to write if a single row would differ.

## Verification

The corpus reproduces the v1.0.0 training set exactly:

| | |
|---|---|
| forms present in `training-world-ja2.txt` | **17,061 / 17,061** |
| rows covered | **103,638 / 103,638** |
| `(src_name, label_id, mlData)` identical | **17,061 / 17,061 (100.00%)** |

Since **v1.0.1** it also covers v0.3.4 and the held-out validation split:

| set | forms | status |
|---|---|---|
| `training-world-ja2.txt` (v1.0.0) | 17,061 | rows reproduce **exactly** |
| `training-weakmulti3hint.txt` (v0.3.4) | 11,463 | all forms present; **456 labels differ** |
| `validation-weakmulti3hint.txt` | 560 | all forms present |

The 456 are not data loss — the `(form, mlData)` key sets are identical. They are
label *corrections* made after v0.3.4 (`other -> name` 126, `other -> email` 44,
`other -> given-name` 41, …). The corpus stores the current best label, so it
reproduces v0.3.4's form and feature set but not its original label column. Keep
the historical `.txt` if you need that byte-for-byte.

Comparison is on what `dotraining` consumes. Column 1 of a training row is
cosmetic for most pools and is stale on 777 rows of the reference, because
`apply_oof_fixes.py` / `apply_corrections.py` rewrote the label id in place
without touching the name. Those post-hoc corrections are folded into the
shards and listed in `label_corrections_applied.csv` (42 of them, 25 in
`generated` and 17 in `qa`) so they can later be back-applied to the source
HTML, after which that step becomes a no-op.

## Reproducing a training set

```bash
# NOTE the qa_test exclusion. `src_name` (column 0 of training-*.txt) is NOT a
# unique key: six basenames -- ar.html, jp.html, mx.html, nl.html, pl.html and
# QA_BE_nl.vidaxl.be.html -- exist as DIFFERENT files in both data/training
# (pool `qa`) and data/testing (pool `qa_test`). Passing every shard to a
# training build used to emit the union and leak test forms into training.
# `form_id` ("<pool>/<src_name>") is the unique key; `corpus.select` emits it
# and `corpus.materialize` aborts rather than resolve an ambiguous src_name.
TRAIN_SHARDS=$(ls corpus/data/*.parquet | grep -v qa_test)

python -m corpus.select   --recipe recipes/world-ja2.yaml \
                          --shards $TRAIN_SHARDS --out build/world-ja2.forms
python -m corpus.materialize --shards $TRAIN_SHARDS \
                          --only-forms build/world-ja2.forms \
                          --phonetic-detect --phonetic-other \
                          --out training-world-ja2.txt
```

## What is not here

The raw pre-label mining CSVs (~350 MB). They are only useful for re-labeling,
carry the same content exposure, and are recorded in `provenance.yaml` instead.

`--only-forms` accepts `form_id` or bare `src_name` lines, so a form list
recovered from an existing `training-*.txt` (`cut -d, -f1 ... | sort -u`) still
works — but it aborts if that list is ambiguous for the shards given.

## Splits

`split_hint` is `train` everywhere except `qa_test` (287 forms, `test`) and 165
CommonCrawl forms marked `holdout` — the validation split from
`validation-weakmulti3hint.txt`. `corpus.select` keeps only `train`, so neither
can reach a training set by accident.

## What changed in v1.0.1

The original CommonCrawl ingest was gated on v1.0.0's form list, so 725 of the
4,098 files in `data/common_crawl` never entered the corpus: 165 validation-split
forms and 560 that were in v0.3.4's training set and were evicted from v1.0.0 by
the per-language cap. They are now included, labeled the same way as the rest of
the pool — `label_raw` empty, `label_adjusted` from column 2 of the reference
training rows, never from the HTML's `data-moz-autofill-type` (which holds the
raw weak label and disagrees on 390 forms). All 3,373 previously published
records are byte-identical to v1.0.0.

## Known gap

`recipes/world-ja2.yaml` does **not** reproduce `training-world-ja2.txt`. It names
pools that were never in v1.0.0 (`mined_en`, `mined_fr`, `legacy` — the last two
are not even shards), and `select.py` buckets language from the shard's `lang`
column, whereas the original build resolved CommonCrawl languages through
`data/cc_lang_map.json`. For CommonCrawl the two are perfectly complementary
(the 3,373 forms the map resolves have an empty `lang`; the 3,973 with a `lang`
are absent from the map), so the per-language caps draw a different sample.
`materialize` is verified; `select` is not.
