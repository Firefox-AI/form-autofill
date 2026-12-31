# Retraining a shipped model

The exact inputs for every shipped release, recovered and verified. Each entry
has two halves, because every one of these encoders is a **vocab-pruned
derivative** whose embedding table is chosen by the training data:

1. **Build the base** — prune an upstream checkpoint down to the vocabulary the
   data uses. This is the step that used to happen by hand.
2. **Train** — fine-tune that base.

Get the base wrong and nothing downstream matches, so each entry records the
vocabulary's SHA-256. Pass it as `--expect_vocab_sha256` and the run fails
loudly if anything that feeds the vocabulary has drifted, rather than quietly
producing a differently-shaped model.

> The dataset files below live in `local-data/runs/` and are **not** in git (see
> `docs/dataset-removal-plan.md`). The forms themselves are in the canonical
> corpus — `Mozilla/form-autofill-corpus` — but the exact row files these runs
> consumed are only in `local-data/` and the backup mirror.

> **`prune_vocab.py` commands run from the repo root; `autofill_flow.py run`
> commands run from `.runstage`.** Stage first (`prepare_run.py --data ...`,
> see the README) — it copies the named row files in flat, which is why the
> flow's `--prune_corpus` takes bare names while `prune_vocab.py --corpus`
> takes `local-data/runs/` paths. Submitted from the repo root instead,
> Metaflow uploads 1.26 GB per run.

---

## How to run one of these

Four steps. You need this clone with `uv sync` done, Outerbounds credentials,
and the row files named below in `local-data/runs/` — those are **not in the
clone**; they are kept as check artifacts, enough to rebuild these two models
and confirm the pipeline still produces them.

You do *not* need a base model, a tokenizer, or a Hugging Face account. The run
builds its own encoder.

**1. Stage** — copies tracked source plus the named row files into `.runstage/`,
so Metaflow uploads 80 MB instead of 1.26 GB:

```bash
# v0.3.4
uv run python prepare_run.py --data trainpool-relabel.txt \
    training-weakmulti3hint.txt validation-weakmulti3hint.txt testing-weakmulti3hint.txt

# v1.0.0
uv run python prepare_run.py --data training-world-ja.txt testing-world-ja.txt \
    training-world-ja2.txt testing-world-ja2.txt
```

Two sets of files because the vocabulary and the training data are chosen
separately: `trainpool-relabel.txt` and `training-world-ja.txt` are what the
**vocabulary** is pruned from; the rest is what the model **trains** on.

**2. Run** the release's command below, from `.runstage`. Copy it whole — the
flags are long and the vocabulary hash in them is what proves the run is the
right one. It orchestrates from your machine, so leave the terminal open:
roughly **1 hour** for v1.0.0, **3-4 hours** for v0.3.4 (same data, far more
steps — batch 8 for 10 epochs against batch 32 for 6).

**3. Check the gate.** Within the first two minutes `prepare_base` prints:

```
vocab: 250002 -> 14596 kept (13225 used in corpus, 5 specials/bytes, 1845 lang-top [ja:2000])
Vocabulary fingerprint matches: 8c7ccbe6ef032811
```

If anything feeding the vocabulary drifted, the run **fails there** rather than
training a differently-shaped model you would notice much later.

**4. Compare.** `evaluate` prints test-set metrics at the end. Measured on this
cluster, 2026-12-30, both fold 0 of 20:

| v1.0.0 reproduction | accuracy | English | non-English |
|---|---|---|---|
| base pruned in-run | 0.9146 | 0.9544 | 0.9061 |
| base staged by hand | 0.9134 | 0.9579 | 0.9039 |

**What "reproduces" means.** The vocabulary is bit-exact and checked
automatically. The weights are not: v1.0.0 shipped from Apple-silicon MPS and
this runs on CUDA, and GPU nondeterminism moves accuracy by a tenth of a point.
The two rows above are the same recipe twice — that spread, about six rows of a
5,400-row test set, is the noise floor. Expect to land in the same place, not
on the same number.

The published "91.4% ML-only" for v1.0.0 is a *browser* measurement, not this
test-set accuracy. They are close by coincidence; do not compare them.

---

## v1.0.0 — worldwide (`worldja2`), shipped 2026-12-07

Replaces v0.3.4/5/6. 17.59 MB, ML-only browser accuracy 91.4%.

### 1. Base: 14,596 tokens

**Built by the run** — see step 2; nothing needs to exist on your disk first.
The equivalent standalone command, for inspecting a base without training
from it:

```bash
.venv/bin/python prune_vocab.py \
    --model microsoft/Multilingual-MiniLM-L12-H384 \
    --revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf \
    --tokenizer sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --tokenizer-revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 \
    --corpus local-data/runs/training-world-ja.txt \
             local-data/runs/testing-world-ja.txt \
    --min-count 30 \
    --keep-top-tokens ja:2000 \
    --keep-top-words data_tools/top_words/ja-2000.json \
    --out /tmp/minilm-pruned-worldja
```

```
vocab: 250002 -> 14596 kept (13225 used in corpus, 5 specials/bytes,
                             0 script-block, 1845 lang-top [ja:2000])
vocab_sha256  8c7ccbe6ef0328110ad7ed9fd68ef9da43ea9b7ad123ebfc032fc1fa030017b4
```

Verified 2026-12-30: this reproduces the shipped vocabulary exactly — same
tokens, same order, same SHA — and tokenizes identically to the shipped bundle
on every probe tried. The only difference in `tokenizer.json` is the
`truncation` block, which the ONNX export writes.

**Note a methodology deviation here.** This prune includes the *test* file.
`TRAINING_RUNS.md` §18 says to prune over train only, so the test set keeps
honest OOV; v1.0.0 did not. The effect is that v1.0.0's reported test accuracy
is mildly optimistic — no test token was ever out-of-vocabulary. This is
recorded rather than silently fixed, because changing it would make the numbers
non-comparable with what shipped. **Prune train-only for the next model.**

### 2. Train

The shipped model was trained by a local script on Apple-silicon MPS, not
through Metaflow:

```bash
.venv/bin/python -I data_tools/train_world_local.py \
    --base /tmp/minilm-pruned-worldja \
    --layers 4 --keep-top 2 --epochs 6 \
    --variant -world-ja2 --suffix=-worldja2-4Ltop2
```

Everything else comes from that script's hardcoded `Config` and is confirmed by
the saved `training_args.bin`:

| | |
|---|---|
| context format | `triple`, `head_interactions=True` |
| encoder | 4 layers, keep top 2 |
| optimiser | lr 5e-5, weight decay 0.05, warmup 0.1, linear, `adamw_torch_fused` |
| batch | 32 train / 32 eval |
| folds | 20, index 0, seed 20261106 |
| pooling / window | `cls`, window 3, `attention` fusion |
| seed | 189 (`seed` and `data_seed`) |
| epochs | 6 |

Equivalent through the flow, with the base built as part of the run. The one
wrinkle: `microsoft/Multilingual-MiniLM-L12-H384` publishes no `tokenizer.json`,
only `sentencepiece.bpe.model`, and the GPU image cannot do the slow→fast
conversion (`ValueError: tiktoken is required to read a tiktoken file`; `@pypi`
needs `--environment=conda|pypi|fast-bakery`, which this deployment does not
run). Its weights load fine, so borrow the vocabulary from the
sentence-transformers checkpoint, which publishes the same XLM-R tokenizer
already converted — verified identical in token list, order, normalizer,
pre-tokenizer, post-processor and decoder, and reproducing `8c7ccbe6…` exactly:

```bash
cd .runstage
uv run python autofill_flow.py run \
    --base_model microsoft/Multilingual-MiniLM-L12-H384 \
    --base_revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf \
    --base_tokenizer sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --base_tokenizer_revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 \
    --prune_corpus training-world-ja.txt,testing-world-ja.txt \
    --prune_min_count 30 --prune_keep_top_tokens ja:2000 \
    --prune_keep_top_words data_tools/top_words/ja-2000.json \
    --expect_vocab_sha256 8c7ccbe6ef0328110ad7ed9fd68ef9da43ea9b7ad123ebfc032fc1fa030017b4 \
    --data_variant -world-ja2 --context_format triple --head_interactions True \
    --encoder_layers 4 --keep_top_layers 2 --num_epochs 6 \
    --learning_rate 5e-5 --weight_decay 0.05 --warmup_ratio 0.1 \
    --train_batch_size 32 --eval_batch_size 32 \
    --num_folds 20 --fold_index 0 --fold_seed 20261106 \
    --model_suffix -worldja2-4Ltop2
```

`--prune_keep_top_words` is the second substitution of the same kind: the
image has no `wordfreq` either, so the `ja:2000` list is frozen into
`data_tools/top_words/ja-2000.json` (wordfreq 3.1.1) and committed. That is an
improvement on its own terms — wordfreq's lists change between releases, and
this prune folds 1,845 tokens in from them, so the installed version was
quietly choosing part of the vocabulary. Both substitutions together still
reproduce `8c7ccbe6…` exactly.

No base model has to exist locally, and none is passed in: `prepare_base`
downloads the weights itself. (Run 529639 did it the other way — prune locally,
stage the 109 MB base, submit with
`METAFLOW_DEFAULT_PACKAGE_SUFFIXES=.py,.json,.txt,.safetensors` so the weights
were packaged at all. `--model_name <dir>` still accepts a staged base, and
`prepare_base` checks its weights survived packaging, but there is no longer a
reason to do it.)

---

## v0.3.4 — multilingual (`tlt5d`)

The model v1.0.0 replaces. Base 18,473 tokens.

### 1. Base

Built by the run (step 2). Standalone equivalent:

```bash
.venv/bin/python prune_vocab.py \
    --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --corpus local-data/runs/trainpool-relabel.txt \
    --min-count 1 \
    --out /tmp/minilm-pruned-notest-relabel
```

```
vocab: 250002 -> 18473 kept (18471 used in corpus, 5 specials/bytes,
                             0 script-block, 0 lang-top)
vocab_sha256  0c1f6a0181336c79eea657b3b430b9cd26bac2f8b10f40408fb5318fa7b2317e
base revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42
```

This recipe was **not recorded anywhere** and was recovered on 2026-12-30 by
sweeping candidate corpora and parameters against the surviving vocabulary. It
reproduces the published base exactly — same tokens, same order, same SHA. It
is "every token in the train+validation pool, none from test, no frequency
threshold, no wordfreq top-up", which matches how it was remembered.

The corpus was found as `trainpool-relabel.txt.bak` loose in the repo root,
matched by the `*.bak` gitignore rule and untracked — one cleanup away from
making this base unreproducible forever. It is now also at
`local-data/runs/trainpool-relabel.txt`
(sha256 `274bff222e2423e5e94b…`, 58,559 lines).

Confirmed in-run by run 529605: `prepare_base` pruned it on the cluster to the
same 18,473 tokens and the same SHA. This is the simplest of the bases —
`paraphrase-multilingual-MiniLM-L12-v2` publishes `tokenizer.json`, so no
borrowed tokenizer, and `--min-count 1` with no top-token fold-in needs no
`wordfreq`.

The published artifact is also still on the hub at
`rolf-mozilla/minilm-pruned-notest-relabel`, commit
`24ea0340b195f14d91211b7bdef132f446fd250b`, but pinning it is no longer a way
to avoid a rebuild — it is just a second copy of what the run produces.

### 2. Train

Recovered from the Metaflow run `AutofillFlow/argo-autofillflow-tlt5d`:

```bash
uv run python autofill_flow.py run \
    --base_model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --base_revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 \
    --prune_corpus trainpool-relabel.txt --prune_min_count 1 \
    --expect_vocab_sha256 0c1f6a0181336c79eea657b3b430b9cd26bac2f8b10f40408fb5318fa7b2317e \
    --data_variant -weakmulti3hint --context_format triple \
    --encoder_layers 4 --head_interactions True --head_concat_current True \
    --num_epochs 10 --learning_rate 7e-5 --weight_decay 0.05 --warmup_ratio 0.0 \
    --train_batch_size 8 --eval_batch_size 8 \
    --pooling cls --window_size 3 --window_fusion attention \
    --model_suffix triple-wm3hint-interact-wd0.05-ep10
```

This run predates the k-fold parameters, so it used the flow's own
train/validation split rather than `--num_folds`.

---

## v0.3.5 — German / EN+DE (`fzlng`)

Base: `rolf-mozilla/minilm-pruned-ende`, 16,816 tokens, built TRAIN-ONLY from
`training-ende.txt` with `--min-count 2 --keep-top-tokens en:8000,de:8000`
(see `TRAINING_RUNS.md` §18, which records the verified breakdown).

```bash
uv run python autofill_flow.py run \
    --model_name rolf-mozilla/minilm-pruned-ende \
    --data_variant -ende --context_format triple \
    --encoder_layers 4 --head_interactions True --head_concat_current True \
    --num_epochs 10 --learning_rate 5e-5 --weight_decay 0.05 --warmup_ratio 0.1 \
    --train_batch_size 32 --eval_batch_size 8 \
    --pooling cls --window_size 3 --window_fusion attention \
    --num_folds 20 --fold_index 0 --fold_seed 20261106 \
    --model_suffix -endehyblr5e5b32
```

---

## v0.3.6 — English (`p6vn4`)

No pruning: English-only TinyBERT, used at its stock 30,522-token vocabulary.

```bash
uv run python autofill_flow.py run \
    --model_name huawei-noah/TinyBERT_General_4L_312D \
    --data_variant -wm3enboostnh --context_format triple \
    --encoder_layers 0 --keep_top_layers 0 \
    --head_interactions True --head_concat_current True \
    --num_epochs 10 --learning_rate 5e-5 --weight_decay 0.05 --warmup_ratio 0.1 \
    --train_batch_size 32 --eval_batch_size 8 \
    --pooling cls --window_size 3 --window_fusion attention \
    --num_folds 20 --fold_index 0 --fold_seed 20261106 \
    --model_suffix -wm3enboosthybnh
```

---

## Building the base as part of the run

`autofill_flow.py` has a `prepare_base` step between `start` and `train`:

* `--base_model` (+ `--prune_corpus`, `--prune_min_count`,
  `--prune_keep_scripts`, `--prune_keep_top_tokens`, `--base_revision`) prunes
  the base **inside the run**. The result is stored as the run artifact
  `base_artifact`, and the recipe as `base_fingerprint`.
* `--base_from_run AutofillFlow/<run_id>` reuses an earlier run's base
  byte-for-byte, so a parameter sweep shares one base instead of each arm
  re-deriving its own.
* `--expect_vocab_sha256 <hex>` fails the run unless the vocabulary matches.
* Omit all of them and the flow behaves exactly as before, fine-tuning
  `--model_name` directly.

### What the fingerprint pins

`base_fingerprint` (also written to `prune_fingerprint.json` inside the base
directory) records every input that can change the vocabulary:

* `base_model` and the resolved `base_revision` — an unpinned run still records
  the commit it actually got
* each corpus file's path, SHA-256 and line count
* `min_count`, `keep_scripts`, `keep_top_tokens`
* the resulting `kept` count, the per-source breakdown, and `vocab_sha256`
* versions of `transformers`, `tokenizers`, `torch` and `wordfreq`

That last one matters more than it looks: `--keep-top-tokens` calls
`wordfreq.top_n_list`, and wordfreq's frequency lists change between releases,
so the same arguments on a different wordfreq give a different vocabulary.
`wordfreq` is **not** currently a declared dependency in `pyproject.toml`
(the version used here is 3.1.1) — worth pinning.
