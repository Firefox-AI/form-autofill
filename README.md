# Firefox address-autofill model

Training, evaluation, and export for the ML field classifier Firefox uses to
label address-form fields. The shipped model is **v1.0.0** — a worldwide
multilingual triple-encoder, 17.59 MB (int8 encoder + tokenizer + fp32 fusion
head), 91.4% ML-only accuracy in-browser.

This README is the end-to-end path: **clone → data → train → evaluate → export →
validate in Firefox.** Exact arguments for reproducing any shipped release are
in [`docs/retraining.md`](docs/retraining.md).

New here? Read the next section, then work down. Most of what follows is
about getting *your* data into the model.

---

## What you are most likely here to do

**Add labeled data and train a model on it.** That is the main path, and it is
sections 1 through 4 below: get the corpus, add your forms to it, train,
evaluate, export to Firefox.

**Retrain v0.3.4 or v1.0.0 exactly.** A narrower job — checking that a shipped
model can still be rebuilt. It needs the specific row files those builds
consumed, which are kept outside the repo as check artifacts, and the exact
flags. Both are in [`docs/retraining.md`](docs/retraining.md).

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

### Get the corpus

One versioned dataset, 31,206 forms, on Hugging Face as
`Mozilla/form-autofill-corpus` (public). A recipe in `recipes/` says which
pools to draw from, the per-language cap and the shuffle seed.

```bash
uv run python -m corpus.fetch                    # shards -> corpus/data/
```

### Add your labeled data

A pool is one Parquet shard. `corpus.ingest` reads either shape the corpus
grew — one JSON object per form with `fields[].label`, or one HTML file per
form labeled with `data-moz-autofill-type` — sanitises it, and writes the
shard:

```bash
uv run python -m corpus.ingest --pool mined_xx \
    --from path/to/labeled.jsonl \
    --label-run mined_xx_2027_01 \
    --out corpus/data/mined_xx.parquet
```

Two things happen for you here, and both are the point of going through the
corpus rather than hand-building a `.txt`:

* **Sanitising is an allow-list.** An attribute not on `KEEP_ATTRS` cannot
  reach the output, so an API key in `data-config` or an inline `<script>` is
  gone by construction rather than by pattern-matching known secret shapes.
  Scraped HTML routinely carries other people's credentials; this is what
  makes a shard safe to publish.
* **The parity gate.** Ingest refuses to write a shard if sanitising changed
  even one training row — field discovery, regex hint and final `mlData`
  string all compared. A corpus that featurises differently from the raw data
  is worse than no corpus, so a failing shard is not written at all.
  (`--parity-sample N` checks only the first N; that is for a dry run, never
  for a shard you intend to use.)

Then add your pool to a recipe's `pools:` list and build the files:

```bash
SHARDS=$(ls corpus/data/*.parquet | grep -v qa_test)   # qa_test is the held-out test shard

uv run python -m corpus.select --recipe recipes/my-recipe.yaml \
    --shards $SHARDS --out forms.txt                   # choose forms  (~2 min)

uv run python -m corpus.materialize --shards $SHARDS \
    --only-forms forms.txt --phonetic-detect --phonetic-other \
    --out training-mine.txt                            # render rows   (~3 min)
```

`$SHARDS` must stay unquoted — these take a list of files, not one string.
Hint tokens are on by default (`--no-hint` turns them off); `--phonetic-detect`
and `--phonetic-other` are what make the Japanese furigana classes appear at
all, and `recipes/world-ja2.yaml` requires them.

Caps are per language and counted in rows, but they drop **whole forms** — the
triple context format feeds each field its previous and next siblings, so
splitting a form corrupts the windows of the rows that survive.

### The historical row files

`local-data/runs/` (gitignored, ~101 MB) holds the exact rows each shipped
release consumed. They were once checked in and were removed from git history
along with the raw HTML; they are kept now as **check artifacts** — enough to
rebuild v0.3.4 and v1.0.0 and confirm the pipeline still produces them.

They are not a starting point for new work, and the corpus is not a substitute
for them. Regenerating v1.0.0's recipe today yields 98,912 rows against the
103,638 it trained on: about 4,000 forms differ and some labels have since
been corrected. That is the corpus being better, not broken — but it is a
different dataset, so it cannot reproduce a published number.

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
uv run python prepare_run.py --data training-mine.txt testing-mine.txt
# Staged .runstage
#   source    177 tracked files       1.83 MB
#   data        2 dataset files      29.48 MB
#   staged                           31.31 MB   (from the repo root it would be ~1259 MB)
```

Pass every file the run reads **by bare name**: the training/validation/testing
files for the `--data_variant`, *plus* any prune corpus (step 2) — the
vocabulary is pruned from a file you name separately, and it is usually the
training file itself.

`--data` looks in `local-data/runs/` by default (`--data-dir` to point
elsewhere), so put the files you built in §1 there or pass absolute paths.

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
    --base_model microsoft/Multilingual-MiniLM-L12-H384 \
    --base_revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf \
    --base_tokenizer sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --base_tokenizer_revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 \
    --prune_corpus training-mine.txt \
    --prune_min_count 30 \
    --data_variant -mine --context_format triple --head_interactions True \
    --encoder_layers 4 --keep_top_layers 2 --num_epochs 6 \
    --learning_rate 5e-5 --weight_decay 0.05 --warmup_ratio 0.1 \
    --train_batch_size 32 --eval_batch_size 32 \
    --num_folds 20 --fold_index 0 --fold_seed 20261106 \
    --model_suffix -mine
```

`--data_variant -mine` is how the flow finds your files: it reads
`training-mine.txt` / `testing-mine.txt` from the stage. Nothing is fetched
from a personal Hugging Face account, and no base model has to exist on your
disk — see below.

Note there is **no `--expect_vocab_sha256`** here. That flag pins a run to a
vocabulary you already know; a new dataset produces a new one. Take the hash
`prepare_base` prints and pass it on later runs of the same recipe, and drift
becomes a failed run instead of a quietly different model.

For a shipped release instead, take the whole command from
[`docs/retraining.md`](docs/retraining.md) rather than editing this one.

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
