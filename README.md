# Firefox address-autofill model

Training, evaluation, and export for the ML field classifier Firefox uses to
label address-form fields. The shipped model is **v1.0.0** — a worldwide
multilingual triple-encoder, 17.59 MB (int8 encoder + tokenizer + fp32 fusion
head), 91.4% ML-only accuracy in-browser.

This README is the end-to-end path: **clone → data → train → evaluate → export →
validate in Firefox.** Exact arguments for reproducing any shipped release are
in [`docs/retraining.md`](docs/retraining.md).

New here and want to retrain a release? Read **Reproduce a shipped release**
below and skip the rest until you need it.

---

## Reproduce a shipped release

Start here if your goal is "retrain v0.3.4 or v1.0.0 and see the same numbers".
It is four commands. Everything else in this README is the general workflow
that these are an instance of.

**What you need first**

1. This clone, with `uv sync` run (§0) and Outerbounds credentials working.
2. The historical row files in `local-data/runs/` — **these are not in the
   clone** (§1A). Without them you cannot reproduce either release.

You do *not* need a base model, a tokenizer, a Hugging Face account, or
anything in `/tmp` from a previous session. The run builds its own encoder.

**Step 1 — stage** (copies tracked source + the named row files into
`.runstage/`, so Metaflow uploads 80 MB instead of 1.26 GB):

```bash
# v0.3.4
uv run python prepare_run.py --data trainpool-relabel.txt \
    training-weakmulti3hint.txt validation-weakmulti3hint.txt testing-weakmulti3hint.txt

# v1.0.0
uv run python prepare_run.py --data training-world-ja.txt testing-world-ja.txt \
    training-world-ja2.txt testing-world-ja2.txt
```

Two sets of files because the vocabulary and the training data are chosen
separately: `trainpool-relabel.txt` / `training-world-ja.txt` are what the
**vocabulary** is pruned from, the rest is what the model **trains** on.

**Step 2 — run.** Copy the command for your release out of
[`docs/retraining.md`](docs/retraining.md) and run it from `.runstage`. Don't
retype the flags; they are long, and the vocabulary hash in them is what proves
the run is the right one.

```bash
cd .runstage
uv run python autofill_flow.py run  <flags from docs/retraining.md>
```

It orchestrates from your machine, so leave the terminal open: roughly **1
hour** for v1.0.0, **3-4 hours** for v0.3.4 (same data, far more steps — batch
8 for 10 epochs against batch 32 for 6).

**Step 3 — check it is the right model.** Within the first two minutes,
`prepare_base` prints:

```
vocab: 250002 -> 14596 kept (13225 used in corpus, 5 specials/bytes, 1845 lang-top [ja:2000])
Vocabulary fingerprint matches: 8c7ccbe6ef032811
```

That second line is the gate. If the vocabulary drifted — a different corpus
file, a different library version — the run **fails there** instead of training
a differently-shaped model you would only notice much later.

**Step 4 — compare.** The `evaluate` step prints test-set metrics at the end.
Reference points, both fold 0 of 20:

| | accuracy | English | non-English |
|---|---|---|---|
| v1.0.0 reproduction, 2026-12-30 | 0.9146 | 0.9544 | 0.9061 |

**What "reproduces" means here.** The *vocabulary* is bit-exact, and that is
checked automatically. The *weights* are not: the shipped v1.0.0 was trained on
Apple-silicon MPS and this runs on CUDA, and GPU nondeterminism moves the final
accuracy by a tenth of a point either way. Two runs of the same recipe on this
cluster landed 0.9134 and 0.9146 — that spread, about six rows of a 5,400-row
test set, is the noise floor. Expect to land in the same place, not on the same
number.

Also note the published "91.4% ML-only" for v1.0.0 is a *browser* measurement,
not this test-set accuracy. They are close by coincidence; do not compare them.

---

## 0. Setup

```bash
git clone https://github.com/Firefox-AI/form-autofill.git
cd form-autofill
uv sync                       # or: python -m venv .venv && .venv/bin/pip install -e .
```

Metaflow/Outerbounds credentials must already be configured
(`~/.metaflowconfig/config.json`); check with:

```bash
uv run python autofill_flow.py show      # prints the DAG if the config resolves
```

For step 4 you also need a **built Firefox** and the driver harness:

```bash
git clone https://github.com/mozilla/ml_driver.git ../ml_driver
cd ../ml_driver && uv sync
```

---

## 1. Prepare data

A training file is CSV with **no header**, one row per form field:
`src_name,col1,label_id,mlData` — `src_name` groups rows into a form,
`label_id` (column 3) is the target class, and `mlData` is the text the model
reads. Column 2 is the human-readable label name.

**Which path you want depends on what you are doing**, and the two are not
interchangeable:

| | you want | use |
|---|---|---|
| **A** | to retrain a model that already shipped, and compare numbers against it | the **historical row files** — the exact rows that release consumed |
| **B** | to train a *new* model | the **canonical corpus** — current data, current labels |

### A. Historical row files — for reproducing a release

These live in `local-data/runs/` (gitignored, ~101 MB) and are **not in a
clone**. `docs/retraining.md` names the files per release. A fresh clone cannot
reproduce v0.3.4 or v1.0.0 without them; ask whoever owns the backup mirror.

Path B does **not** substitute. The corpus has moved on since both releases —
label corrections were applied and shards were rebuilt — so regenerating
v1.0.0's recipe today yields 98,912 rows against the 103,638 it trained on,
with about 4,000 forms differing and some labels corrected. That is the corpus
being *better*, not broken, but it is a different dataset and will not
reproduce a published number.

### B. The canonical corpus — for a new model

One versioned dataset, 31,206 forms, on Hugging Face as
`Mozilla/form-autofill-corpus` (public; tags `v1.0.0`, `v1.0.1`). A recipe in
`recipes/` says which pools to draw from, the per-language cap and the shuffle
seed:

```bash
uv run python -m corpus.fetch                    # shards -> corpus/data/ (add --revision v1.0.1 to pin)

SHARDS=$(ls corpus/data/*.parquet | grep -v qa_test)   # qa_test is the held-out test shard

uv run python -m corpus.select --recipe recipes/world-ja2.yaml \
    --shards $SHARDS --out forms.txt                   # choose forms  (~2 min)

uv run python -m corpus.materialize --shards $SHARDS \
    --only-forms forms.txt --phonetic-detect --phonetic-other \
    --out training-world-ja2.txt                       # render rows   (~3 min)
```

`$SHARDS` must stay unquoted — these take a list of files, not one string.
Hint tokens are on by default (`--no-hint` turns them off); `--phonetic-detect`
and `--phonetic-other` are required by `recipes/world-ja2.yaml` and are what
make the Japanese furigana classes appear at all.

`corpus/browse.py` opens a local browser for the corpus — filter by class,
language, pool and field count, and see each form rendered with its training
labels. Use it to spot labelling errors before training on them.

### Stage the run directory — do not skip this

Metaflow packages every file under the flow directory matching
`.py,.json,.txt`, and it **does not read `.gitignore`**. Submitted from the repo
root this uploads **1.26 GB** on every run (`output-models/` 463 MB,
`local-data/` 407 MB, tokenizer JSON under `onnx/`). So build a minimal working
directory containing only tracked source plus the datasets the run reads:

```bash
uv run python prepare_run.py --data trainpool-relabel.txt \
    training-weakmulti3hint.txt validation-weakmulti3hint.txt testing-weakmulti3hint.txt
# Staged .runstage
#   source    173 tracked files       1.75 MB
#   data        4 dataset files      29.48 MB
#   staged                           31.23 MB   (from the repo root it would be ~1259 MB)
```

Pass every file the run reads **by bare name**: the training/validation/testing
files for the `--data_variant`, *plus* any prune corpus (step 2).

Re-running it refreshes the stage in place, which is safe while a run is
orchestrating from there. `--clean` deletes it first and refuses while any
`autofill_flow.py` process is working inside it: recreating the directory
gives it a new inode, so a live orchestrator's `os.getcwd()` fails and the run
dies *between* steps, with its remote work already paid for.

---

## 2. Trigger the training run

Run from the stage directory:

```bash
cd .runstage
uv run python autofill_flow.py run \
    --base_model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --base_revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 \
    --prune_corpus trainpool-relabel.txt \
    --prune_min_count 1 \
    --expect_vocab_sha256 0c1f6a0181336c79eea657b3b430b9cd26bac2f8b10f40408fb5318fa7b2317e \
    --data_variant -weakmulti3hint --context_format triple \
    --encoder_layers 4 --head_interactions True --head_concat_current True \
    --num_epochs 10 --learning_rate 7e-5 --weight_decay 0.05 --warmup_ratio 0.0 \
    --train_batch_size 8 --eval_batch_size 8 \
    --pooling cls --window_size 3 --window_fusion attention \
    --model_suffix -repro-v034
```

That is v0.3.4, start to finish, with nothing fetched from a personal Hugging
Face account. `docs/retraining.md` has the same for every shipped release.

The run prints an Outerbounds UI link. `run` orchestrates from your machine, so
the session must stay up; `AUTOFILL_LOCAL=1 METAFLOW_PROFILE=local` runs every
step locally instead.

### The base model is built by the run

The encoder is not a stock checkpoint: it is a **vocab-pruned derivative whose
embedding table is chosen by the training data**. The `prepare_base` step builds
it between `start` and `train`:

| flag | effect |
|---|---|
| `--base_model` + `--prune_corpus` | prune inside the run; the base is stored as the run artifact `base_artifact`, the recipe as `base_fingerprint` |
| `--base_from_run AutofillFlow/<id>` | reuse an earlier run's base byte-for-byte, so a sweep shares one base |
| `--expect_vocab_sha256 <hex>` | **fail the run** unless the vocabulary matches |
| *(none of the above)* | fine-tune `--model_name` directly, as before |

`--expect_vocab_sha256` is the reproducibility lock. The vocabulary depends on
the corpus files, the prune arguments, the base revision *and* library versions
— `--prune_keep_top_tokens` reads `wordfreq`, whose frequency lists change
between releases. The lock turns that drift into a failed run instead of a
differently-shaped model nobody notices.

> **Prune over train (+validation) only.** Including the test file leaves no
> out-of-vocabulary tokens at eval and flatters the result. v1.0.0 shipped with
> the test file included; this is recorded in `docs/retraining.md` rather than
> silently corrected, because changing it would make its numbers
> non-comparable. New models should prune train-only.

#### When a checkpoint has no `tokenizer.json`

`prepare_base` runs in the GPU image, which cannot convert a slow tokenizer:
a checkpoint publishing only `sentencepiece.bpe.model` — notably
`microsoft/Multilingual-MiniLM-L12-H384`, v1.0.0's base — fails with
`ValueError: tiktoken is required to read a tiktoken file`. (`@pypi` is no way
out; it needs `--environment=conda|pypi|fast-bakery`, which this deployment
does not run.)

Weights are not the problem — `AutoModel.from_pretrained` is happy. So borrow
the vocabulary from a checkpoint that publishes the *same* tokenizer already
converted. Multilingual-MiniLM uses XLM-R's tokenizer, and
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ships it as
`tokenizer.json`:

```bash
    --base_model microsoft/Multilingual-MiniLM-L12-H384 \
    --base_revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf \
    --base_tokenizer sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --base_tokenizer_revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 \
    --prune_keep_top_words data_tools/top_words/ja-2000.json \
    --expect_vocab_sha256 8c7ccbe6ef0328110ad7ed9fd68ef9da43ea9b7ad123ebfc032fc1fa030017b4 \
```

`--prune_keep_top_words` handles the image's *other* missing package. The
`ja:2000` fold-in calls `wordfreq`, which is not installed either, so the word
list is frozen into `data_tools/top_words/ja-2000.json` and committed:

```bash
uv run python prune_vocab.py --keep-top-tokens ja:2000 \
    --dump-top-words data_tools/top_words/ja-2000.json --model x --corpus x --out x
```

Worth doing regardless of the image. wordfreq's lists change between releases
and this prune takes 1,845 tokens from them, so the installed version was
silently choosing part of the vocabulary; a committed list is reviewable and
hashed into the fingerprint.

Verified: the two vocabularies are the same 250,002 tokens in the same order,
with identical normalizer, pre-tokenizer, post-processor and decoder, and the
prune reproduces v1.0.0's vocabulary exactly (`8c7ccbe6…`). They differ in one
flag — `<mask>` has `lstrip: true` in the sentence-transformers copy — which
cannot matter for text that never contains `<mask>`.

Two guards make this safe rather than lucky. The borrowed vocabulary must not
be longer than the embedding table (Multilingual-MiniLM pads 250,002 tokens to
250,037 rows, so longer-is-fine is wrong in the other direction), and
`--expect_vocab_sha256` fails the run if the borrowed tokenizer produces a
different kept set. Nothing is staged, and the run stays self-contained.

---

## 3. Evaluate

The flow's `evaluate` step scores the test set automatically and logs to W&B
when `--wandb_project` is set. Beyond that:

```bash
# per-class / per-locale confusion for a run
uv run python confusion_dump.py --run-id <run-id>

# out-of-fold outliers: rows the model disagrees with, i.e. candidate mislabels
uv run python oof_outliers.py --run-id <run-id>

# does input truncation cost accuracy? (sweeps tokenizer max_length)
.venv/bin/python data_tools/eval_truncation.py

# peak encoder memory vs. batch size and token length
.venv/bin/python data_tools/eval_batch_memory.py
```

`data_tools/` holds the per-language and held-out harnesses used for the shipped
evaluations (`eval_matrix_data.py`, `german_holdout_eval.py`, `polish_held_eval.py`,
`score_tail_langs.py`, …). Use `.venv/bin/python` for these.

---

## 4. Export, quantize, and validate in Firefox

### 4a. Split and quantize

The triple model is split into the shared encoder (a plain feature-extraction
model that quantizes normally) and the small fp32 fusion head:

```bash
./onnx/quantize_triple.sh argo-autofillflow-<run-id> production:autofillflow-0-egrc
```

This runs extract → `onnx/export_triple.py` (splits into `encoder/` + `head/`) →
`onnx/export_onnx.py --task feature-extraction --legacy` → transformers.js
quantize. Output lands in `quantization/<name>/`.

- **`--legacy` is required.** torch ≥ 2.9 defaults to the dynamo ONNX exporter,
  which emits a broken BERT graph (runtime shape errors, failed quantizer shape
  inference). `--legacy` forces the TorchScript exporter.
- **`--per_channel` matters.** It gives each weight output-channel its own int8
  scale and recovers most of what per-tensor scaling loses (one model: q8 0.830
  → 0.878). It affects only the 8-bit modes.
- `q8` and `int8` are identical here (no Conv ops). int8 is both *smaller* and
  lossless relative to q4, which skips embeddings — see the quantization notes
  in `docs/`.

Score every variant offline before shipping:

```bash
uv run --with onnxruntime python onnx/eval_triple_quantized.py \
    --split-dir quantization/autofill-tiny-<run-id> \
    --test-file testing-world-ja2.txt
```

### 4b. Validate in a real Firefox

Offline accuracy is not browser accuracy: Firefox builds the input string from
the live DOM. Validate with `ml_driver` against a built Firefox.

```python
import os
from pathlib import Path
os.environ["MOZ_ALLOW_EXTERNAL_ML_HUB"] = "1"
os.environ["PATH"] = os.path.expanduser(
    "~/.cache/selenium/geckodriver/mac-arm64/0.37.1") + ":" + os.environ["PATH"]
from ml_driver.firefox.driver import FirefoxDriver

class Driver(FirefoxDriver):
    # Upstream calls browser/components/aiwindow/models/Tools.sys.mjs, which no
    # longer exists in mozilla-central and is irrelevant to autofill.
    def _after_driver_start(self, driver):
        self._sync_ml_remote_settings()
        super(FirefoxDriver, self)._after_driver_start(driver)

d = Driver(model="", auth_config={}, headless=True,
           firefox_bin=Path("<firefox>/obj-*/dist/Nightly.app/Contents/MacOS/firefox"),
           ml_prefs={
               "extensions.formautofill.useml": True,
               "extensions.formautofill.useml.twoHead": True,
               "extensions.formautofill.useml.modelVersion": "v1.0.0",
               "browser.ml.modelHubRootUrl": "https://huggingface.co/",
               "browser.ml.modelHubUrlTemplate": "{model}/resolve/{revision}",
           })
r = d.detect_form_fields(path="local-data/raw/data/testing/be.html",
                         use_ml=True, use_fathom=False, script_timeout=900)
```

Three things that will otherwise cost you an afternoon:

- **`firefox_bin` must be the app binary**
  (`dist/Nightly.app/Contents/MacOS/firefox`), not `dist/bin/firefox`, or
  Selenium auto-resolves and fails.
- **geckodriver must be on `PATH`**, else Selenium Manager throws
  `cpio archive error: bad magic value`.
- **Silent-fallback trap.** If engine creation fails, `#getEngines` swallows it
  and FormAutofill scores with regex heuristics instead — the run completes,
  reports zero errors, and prints a plausible accuracy. **Always assert that
  `reason == "ml"` appears in the results.** A run containing only
  `regex-heuristic` is invalid.

A ground-truth label for each field is in the test HTML's
`data-moz-autofill-type` attribute; match predictions by `identifier`
(`"{id}/{name}"`).

### 4c. Publish

```bash
git clone https://huggingface.co/rolf-mozilla/form-autofill-embed
cd form-autofill-embed && git lfs install && git lfs pull
# ... replace onnx/model_quantized.onnx + tokenizer.json, tag the release ...
git remote set-url origin https://huggingface.co/Mozilla/form-autofill-embed
git push origin main --tags
```

The encoder and head are versioned **independently but tagged together** —
`extensions.formautofill.useml.modelVersion` pins one revision across both
engines, so the head repo needs the same tag name even when its bytes are
unchanged.

---

## Reference

### The triple-encoder architecture

Each field is classified from three separately-encoded token strings — its own
tokens (`current`) plus its two neighbours (`previous`/`next`, aa/bb prefixes
stripped) — through one shared transformer, then an MLP fusion head. Defined in
`dotraining.py` (`TripleEncoderForSequenceClassification`).

**Inference contract** (`head.json`): run the encoder once per *unique section
string*, attention-mask-mean-pool each `last_hidden_state`, then per field apply
the head to `concat[e_cur, e_prev, e_next, e_cur−e_prev, e_cur−e_next]` (1920
dims) → `Linear → GELU → Linear` → argmax. GELU is the exact (erf) form; the
concat order is `head.json`'s `input_order`. Pooling is a raw attention-masked
mean with **no L2 normalisation** — the head was trained on un-normalised
vectors. An absent neighbour is the empty string, which encodes to a fixed
non-zero `[CLS][SEP]` embedding, not a zero vector.

Because the encoder runs once per unique section rather than three times per
field, triple inference costs about the same as the single-sequence model over a
whole form.

### Layout

| path | what |
|---|---|
| `autofill_flow.py` | Metaflow flow: `start → prepare_base → train → evaluate → end` |
| `dotraining.py` | `Config`, dataset loading, the model, train/eval |
| `prune_vocab.py` | vocabulary pruning + fingerprint (CLI and `prune()`) |
| `prepare_run.py` | builds the minimal `.runstage/` working directory |
| `corpus/` | canonical corpus: fetch, select, materialize, browse |
| `recipes/` | corpus selection recipes |
| `onnx/` | export, split, quantize, quantized eval |
| `data_tools/` | dataset construction, mining, evaluation harnesses |
| `local-data/` | gitignored: run `.txt` files, raw HTML, mined data |
| `docs/retraining.md` | **exact commands for every shipped release** |

### Gotchas

- Use `.venv/bin/python` for `data_tools/` scripts.
- Dataset `.txt` files are read **by bare name from the working directory**, so
  they must be staged next to the flow file (`prepare_run.py` does this).
- Never commit raw mined HTML: it contains third-party secrets. The
  `local-data/mined/` tree is gitignored and its `.html`/`.jsonl`/`.csv` files
  fall outside Metaflow's package suffixes, so they do not ship with a run.
