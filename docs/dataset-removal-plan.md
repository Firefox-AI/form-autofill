# Getting the datasets out of the git repo

> **STATUS: executed 2026-12-17.** History rewritten with `git filter-repo`
> (two passes), `.git` 151 MB -> 1.1 MB, secret scan over every blob on every
> ref now returns zero. Raw data lives in the gitignored `local-data/`.
> Backup mirror of the pre-rewrite repo:
> `~/Documents/GitHub/form-autofill-BACKUP-20261217-175240.git`.
>
> Note the original survey MISSED three trees that only existed in history and
> not at HEAD: `processed_datasets/` (95.8 MB), `data_tools/data/labeled_2026/`
> (2,413 scraped HTML files) and the `data_tools/*.html` reports, which held
> 169 of the 170 remaining secret hits after the first pass. A HEAD-only
> inventory is not sufficient when the goal is purging history.

Goal: the repo holds **code, recipes and provenance**; the data lives in a
gitignored directory locally and in the private HF dataset
`Mozilla/form-autofill-corpus` canonically.

## What is tracked today

| Path | Size | Files | Corpus pool | Status |
|---|---|---|---|---|
| `data/training/` | 296 MB | 456 | `qa` | 446 in corpus, 8 zero-field, 2 non-HTML |
| `data/testing/` | 154 MB | 288 | `qa_test` | 287 in corpus, 1 zero-field |
| `data/common_crawl/` | 66 MB | 4,099 | `commoncrawl` | **3,373 in corpus, 725 NOT** |
| `data/generated/` | 33 MB | 3,488 | `generated` | 3,486 in corpus, 2 manifests |
| `data/non_address/` | 4 MB | 400 | `non_address` | 379 in corpus, 21 zero-field |
| `data/common_crawl_2026_manifest.jsonl` | 1.9 MB | 1 | — | provenance, keep |
| `dataset-manifests/v1_base … v5_iaor/` | 118 MB | 28 | — | historical `.txt` splits |

Already gitignored and therefore not a concern: `/training-*.txt`,
`/testing-*.txt`, `/validation-*.txt` (51 files, 292 MB at root),
`data/cc_*_2026/`, `corpus/data/`.

## Blocker: 725 CommonCrawl forms exist only in this repo

`data/common_crawl/` holds 4,098 HTML files; only 3,373 were ingested into the
corpus. The other **725 are not empty** — they carry 2–10 fillable fields each.
They are not recoverable from the HF dataset. **Deleting them loses them.**

By contrast the 30 other unmatched files (21 `non_address`, 8 `training`,
1 `testing`) all have **zero** fillable fields, so they contribute no training
rows and are safe to drop — but record them in `provenance.yaml` first.

Resolve before step 2, pick one:

- **(a) Ingest them.** Run `corpus.ingest` over the 725, re-run the parity gate,
  push as `v1.0.1` of the dataset. Preferred — it is the only option that keeps
  the "corpus is the system of record" claim true.
- **(b) Declare them out of scope.** Record in `provenance.yaml` why they were
  excluded, and accept that the repo copy is the only copy until deleted.

First find out *why* ingest skipped them — if they were filtered deliberately
(e.g. absent from every reference `training-*.txt`), (b) is defensible; if it
was a silent drop, it is the same class of bug as the `src_name` collision.

## Target layout

```
local-data/                 # one .gitignore entry covers all of it
  raw/
    training/  testing/  common_crawl/  generated/  non_address/
  mined/                    # the existing data/cc_*_2026 trees
  runs/                     # training-*.txt, testing-*.txt, datasets/vN row files
corpus/data/                # parquet shards, already gitignored (pull from HF)
```

Stays in git: `corpus/`, `data_tools/`, `recipes/`, `docs/`,
`data/provenance.yaml`, `data/label_corrections_applied.csv`,
`data/cc_lang_map.json`, every `MANIFEST.md`.

## Which `.txt` runs to keep on disk

All of them are regenerable from the corpus, so keep only what is expensive to
rebuild or needed as a regression reference:

- `training-world-ja2.txt` + `testing-world-ja2.txt` — v1.0.0, the shipped model
- `training-weakmulti3hint.txt` — v0.3.4, the comparison baseline
- `dataset-manifests/v1_base/` — the original split, for historical reference

The other ~48 root `.txt` files are ablation runs; drop them.

## Steps

1. **Close the 725-file gap** (option a or b above). Re-run parity. Bump the HF
   dataset to `v1.0.1` if shards changed.
2. **Create `local-data/`**, `git mv` the dataset trees into it, add one
   `.gitignore` line. Keep the moves in a single commit so history is followable.
3. **`git rm -r --cached`** the dataset paths and commit.
4. **Add `corpus/fetch.py`** so a fresh clone can pull the shards from HF and run
   the pipeline without the raw HTML. Without this, step 3 breaks new clones.
5. **Decide on history** — see below.

## History: `git rm --cached` does not shrink anything

Removing files from the index leaves every byte in history. The repo stays ~334 MB
and **the secrets stay reachable**. Previously scanned, already committed:

| Path | Google API keys | JWTs |
|---|---|---|
| `data/training/` | 86 | 213 |
| `data/testing/` | 116 | 187 |
| `data/common_crawl/` | 4 | 1 |

(No AWS keys anywhere — the `.jsonl` files that blocked pushes are in the
gitignored mining trees, not here.)

These are third-party credentials scraped from public pages, not Mozilla's. If
that is acceptable, stop at step 4 and note it. If not, step 5 is
`git filter-repo` over those paths, a force-push, and re-cloning by anyone who
has the repo — a coordination cost, not a technical one. **This is a decision to
make before step 3, not after**, because rewriting history after the removal
commit means rewriting the removal too.
