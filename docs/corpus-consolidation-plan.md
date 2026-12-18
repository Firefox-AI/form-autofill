# Training-data consolidation plan

Status: proposal. Nothing here has been executed.

## 1. What we actually have today

Measured 2026-12-15, not from memory.

| Pool | Location | Format | Size | In git? |
|---|---|---|---|---|
| Generated (synthetic) | `data/generated/` | 3,506 individual `.html` | 16 MB | tracked |
| CommonCrawl weak-labeled | `data/common_crawl/` | 4,098 individual `.html` | 33 MB | tracked |
| QA / training / testing | `data/{training,testing}/` | 743 individual `.html` | 225 MB | tracked |
| Non-address negatives | `data/non_address/` | 400 `.html` | 2 MB | tracked |
| Mined DE / PL / JP / EN | `data/cc_*_2026/` | CSV (mining) + JSONL (labels) | 350 MB | **gitignored** |
| Built training rows | `training-*.txt` | CSV-ish text | ~24 MB each | gitignored |

Two formats for the same thing (one form + its labeled fields): a directory of
HTML files, or a JSONL row whose `form` column holds the HTML as a string.
Everything downstream re-parses HTML either way, so the split is accidental,
not meaningful.

### The secret-scanning blocker, precisely

It is **not** AWS keys. A full scan of all 29 files in `data/cc_*_2026/`:

| Pattern | Matches |
|---|---|
| Google API key (`AIza…`) | 12 |
| JWT (`eyJ….eyJ….`) | 37 |
| AWS / GitHub / Slack / Stripe / private keys | **0** |

All 49 are inside the scraped page HTML in the `form` column, across 14 files.
They are third-party values that happened to be in the markup of the sites we
mined. They are the only reason those 350 MB cannot be pushed.

## 2. The core idea

Split the corpus into two layers and only ever publish the first.

```
  Layer 1  canonical form records   <- the system of record, published, versioned
              |
              |  select (filters, caps, dedup, split assignment)
              v
  Layer 2  training-<variant>.txt   <- derived, regenerable, never published
              |
              v
           train / eval
```

Layer 2 already exists and works. The whole job is to build Layer 1 and make
Layer 2 a pure function of it.

## 3. Layer 1: one record format for everything

One row per form, Parquet (zstd), one shard per pool:

```
form_id          str   stable: "<pool>_<form_hash>"
pool             str   generated | commoncrawl | mined_de | mined_pl | mined_ja |
                       mined_en | mined_fr | qa | non_address | legacy
lang             str   mining prefix, else langdetect, else locale; "und" if unknown
locale           str   generated forms only (e.g. "de-AT")
source_url       str   null for generated
source_domain    str   null for generated
form_html        str   SANITIZED markup (see §4)
fields           list  [{index, id, name, type, label_raw, label_adjusted}]
label_method     str   constructed | consensus | llm_terra | hand
label_run_id     str   FK into provenance.yaml
mined_run_id     str   FK into provenance.yaml
split_hint       str   train | test | holdout  (set once, never recomputed)
content_hash     str   sha256 of sanitized html + fields, for dedup
```

`label_raw` keeps the pre-normalization type (`phonetic-given-name`,
`country-name`, …); `label_adjusted` is what `adjusted_field_name` yields today.
Storing both is what makes the 25 collapsed classes recoverable later without
re-mining — see the v0.3.4-vs-v1.0.0 report.

Estimated total: **~13 MB** as Parquet+zstd for the 125 MB of labeled JSONL,
plus the HTML pools converted in. Small enough that storage is not the hard part.

## 4. Sanitization — measured, not hypothetical

Prototype run against all four `labeled_terra.jsonl` pools, 350 forms each:

- drop `script style noscript iframe svg template object embed link meta` and comments
- keep only the attributes the featurizer reads:
  `id name type placeholder pattern maxlength inputmode aria-label value for
   aria-labelledby role selected label multiple`
- `<input type=hidden>`: **keep the node, strip every attribute but `type`**

Result:

| Metric | Value |
|---|---|
| `tokenize_elements` output identical to raw | **1,400 / 1,400 (100.00%)** |
| Size | 7.72 MB → 4.53 MB (41% smaller) |
| Secret matches in sample | 1 → **0** |

The hidden-input rule is load-bearing: deleting those nodes outright drops
parity to 99.0%, because `find_nearby_text` walks a 10-node budget backwards and
the node count shifts. Keeping an empty `<input type=hidden>` preserves the walk
while discarding the payload — which is where tokens live.

This is sanitization by construction, the same property that makes the synthetic
pool trustworthy: a field that is not on the keep-list cannot reach the file.
It is not a regex scrub of known secret shapes, so it does not rot when a new
secret format appears.

**Gate:** the converter must assert 100% `tokenize_elements` parity per pool and
refuse to write a shard that regresses. Plus a `detect-secrets`/`gitleaks` scan
as a second, independent check — belt and braces, not the primary defence.

## 5. Provenance

A single `data/provenance.yaml` in git, hand-maintained, one block per run:

```yaml
- run_id: mined_pl_2026_12
  pool: mined_pl
  mined:
    script: data_tools/run_polish_pipeline.sh
    method: CC columnar index, two pools (field-level address gate + keyword gate)
    crawl: CC-MAIN-2026-xx
    notes: >
      Shuffle before per-domain cap is load-bearing: 2.5% keep rate unshuffled
      vs 23.75% shuffled. Index path, not WARC scan: Polish is ~1.3% of CC.
    forms_mined: 6253
  labeled:
    script: data_tools/llm_label_forms.py
    model: gpt-5.6-terra
    cost_usd: 11.62
    forms: 6254
    fields: 39080
    known_gaps: never emits phonetic-*
  verification:
    method: hand-check vs LLM labels
    result: 97% agreement (40 forms / 250 fields)
```

The `run_polish_pipeline.sh` / `run_japanese_pipeline.sh` headers already contain
most of this prose — they are the best provenance artifacts in the repo and
should be the template. The YAML makes it queryable; the scripts stay as the
executable record.

## 6. Where to put it

**Recommendation: a Hugging Face dataset repo as the system of record**,
`Mozilla/form-autofill-corpus`, tagged in lockstep with model releases
(`v1.0.0`, …), with one config per pool.

Why:
- The models already live there; a `v1.0.0` tag on both means "this corpus
  trained that model" with no extra machinery.
- Keeps ~100 MB+ out of git history forever, while Parquet shards stay
  content-addressed and diffable by hash.
- The `datasets` loader and the dataset viewer make the pools inspectable by
  people who will never run our scripts.
- Raw pre-label mining CSVs can be a separate `raw` config, private or gated,
  without polluting the clean corpus.

Alternatives considered:

| Option | Verdict |
|---|---|
| Parquet committed to this git repo | Genuinely viable at ~13 MB and simplest to reason about. Loses the release-tag symmetry with the model repos and grows history on every re-mine. **Good fallback if HF publication is blocked.** |
| S3/GCS + manifest in git | Works, but adds credentials to every contributor's path and gives up the viewer, versioning UI and discoverability for nothing. |
| DVC / git-annex | Solves provenance well, but it is a second tool to learn and operate; HF LFS already gives content-addressed storage. Only worth it if the corpus grows past a few GB. |
| Status quo | No. The data that produced the shipping model cannot be pushed anywhere. |

## 7. The pipeline

Three commands, each a pure function of its input:

```bash
# 1. ingest: any source -> canonical shard (sanitizes, asserts parity, stamps provenance)
python -m corpus.ingest --pool mined_pl \
    --from data/cc_polish_2026/labeled_terra.jsonl \
    --run-id mined_pl_2026_12 --out corpus/mined_pl.parquet

# 2. select: canonical -> a named recipe (filters, per-language cap, dedup, splits)
python -m corpus.select --recipe recipes/world-ja2.yaml --out build/world-ja2/

# 3. materialize: recipe output -> the .txt files dotraining already eats
python -m corpus.materialize --from build/world-ja2/ \
    --features regex_hint,select_option,input_attributes \
    --out training-world-ja2.txt testing-world-ja2.txt
```

The recipe file replaces the knowledge currently spread across
`build_world_dataset.py`, `build_weak_dataset.py`, `build_english_dataset.py`,
`build_german_dataset.py` and the per-language pipeline scripts:

```yaml
# recipes/world-ja2.yaml
name: world-ja2
pools: [generated, commoncrawl, mined_de, mined_pl, mined_ja, mined_en, mined_fr, qa, legacy]
cap_per_language: 20000     # drops WHOLE forms; splitting corrupts triple context
cap_unit: rows
seed: 20261204
exclude_forms_in: [testing-de-holdout, testing-ja, testing-pl]
label_mode: adjusted        # or `raw` to train the 66-class taxonomy ungrouped
```

Then `training-world-ja2.txt` becomes a build artifact fully described by
`recipes/world-ja2.yaml` + a corpus revision — which is the reproducibility
property we currently do not have.

## 8. Migration, in order

1. **Write the sanitizer + parity gate.** Standalone, testable, no storage
   decisions. The prototype above is most of it.
2. **Ingest the four mined pools** (the blocked ones). Verify 100% parity and a
   clean secret scan. This alone unblocks pushing.
3. **Ingest the HTML pools** (`generated`, `common_crawl`, `training`, `testing`,
   `non_address`). Same converter, different reader. Keep the HTML directories
   in git until step 5 proves the round-trip.
4. **Write `provenance.yaml`** from the pipeline-script headers and the project
   notes, one block per run.
5. **Reproduce `training-world-ja2.txt` byte-for-byte** through
   `select` + `materialize`. This is the acceptance test for the whole plan.
   Until it passes, nothing is deleted and nothing is published.
6. **Publish** to the HF dataset repo and tag `v1.0.0` to match the shipped model.
7. **Retire** the ad-hoc builders and drop the HTML directories from git, leaving
   the corpus as the single source.

Steps 1–5 are reversible and touch nothing that is shipping. Step 6 is the only
outward-facing one.

## 9. Decisions needed before step 6

- **Public, gated, or private?** The corpus is sanitized third-party markup
  mined from Common Crawl. CC itself is redistributable and we strip scripts and
  attribute payloads, but visible *text* content is preserved, because the
  featurizer reads it. Whether Mozilla republishes that is a legal/privacy call,
  not a technical one. Steps 1–5 are worth doing regardless.
- **Do the raw mining CSVs get published at all,** or only the labeled corpus?
  They are 350 MB, only useful for re-labeling, and carry the same content.
  Default recommendation: do not publish; keep locally, record in provenance.
- **Keep `label_raw`?** It is what would let a future model predict
  `phonetic-*` rather than having it collapsed. Costs nothing to store.


---

## Appendix: what the parity gate caught (added after implementation)

The gate was the most valuable part of the design, and every one of these would
have been a silent corpus/model mismatch:

1. **`<input type=hidden>` cannot be deleted** — 99.0% parity. Known before
   implementation; the others were not.
2. **`<script>`/`<style>` cannot be deleted** — 2 of 6,033 German forms.
3. **HTML comments cannot be deleted** — 6 of 400 QA forms.

All three are the same root cause: `findNearbyText` counts nodes against a
10-node budget, so removing one lets the walk reach *further* and collect text
the original never saw. The fix in every case is to blank in place.

4. **CSS/JS text is real training input on full-page saves.** Emptying
   `<script>`/`<style>` changes 21 of 446 QA forms, because selector names land
   in the nearby-text walk. This is a property of the shipped featurizer, not of
   the sanitiser. It forces a weaker, pattern-based redaction for those pools
   (see the dataset card).

5. **`training-de.txt` in the repo is stale.** It differs from the corpus on
   exactly 301 field labels — identical mlData, labels only. Those 301 are the
   fixes `back_apply_de_fixes.py` wrote into `labeled_terra.jsonl`. The
   corrected rows are in `training-ende.txt`, which the corpus reproduces
   exactly. Nothing shipped is affected; the file should be regenerated or
   deleted.

6. **The already-tracked HTML pools contain credentials too** — `data/training`
   86 Google keys + 213 JWTs, `data/testing` 116 + 187, `data/common_crawl`
   4 + 1. They are already public in the GitHub repo. Independent of this work,
   that is worth a decision.
