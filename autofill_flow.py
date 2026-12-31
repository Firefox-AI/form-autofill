"""Metaflow flow for training and evaluating the Firefox address autofill model.

This wraps the logic in dotraining.py so it runs as a Metaflow job, with
training and evaluation as separate steps. Splitting them means the (expensive)
training step runs once and the evaluation step can be resumed/re-run on its
own against the already-trained model.

Run it locally with:

    python autofill_flow.py run

Override any of the configuration parameters, e.g.:

    python autofill_flow.py run --num_epochs 5 --data_variant -supported

Inspect the metrics produced by the eval step afterwards:

    python autofill_flow.py dump <run-id>/evaluate

Notes on data and artifacts:
  * The dataset files (training<variant>.txt, validation<variant>.txt,
    testing<variant>.txt) are read with paths relative to the working
    directory, so launch the flow from the repository root.
  * The trained model is written to disk under output-models/ and the eval
    step reloads it from there. For local (and --with conda/local-metadata)
    runs the filesystem is shared between steps so this works directly. If you
    move this to a remote/distributed backend (e.g. @kubernetes), persist the
    model directory to a shared store (S3 via the Metaflow S3 datastore, or
    zip it into a self artifact) instead of relying on the local filesystem.
"""

import io
import os
import zipfile

# Ensure the dataset .txt files are packaged with the run. The dotraining code
# reads them from the working directory (no longer downloading them), so remote
# @kubernetes steps only receive them if .txt is in the package suffixes. This
# is set before importing metaflow -- which reads the value at import time --
# and intentionally augments (rather than trusts) any narrower
# METAFLOW_DEFAULT_PACKAGE_SUFFIXES inherited from the shell.
_pkg_suffixes = [
    s for s in os.environ.get("METAFLOW_DEFAULT_PACKAGE_SUFFIXES", ".py,.json").split(",") if s
]
if ".txt" not in _pkg_suffixes:
    _pkg_suffixes.append(".txt")
os.environ["METAFLOW_DEFAULT_PACKAGE_SUFFIXES"] = ",".join(_pkg_suffixes)

from metaflow import FlowSpec, Parameter, step, kubernetes, current

# Set AUTOFILL_LOCAL=1 to run every step as a local process instead of on
# Kubernetes -- this turns the @kubernetes decorators below into no-ops so the
# flow runs entirely on this machine (fastest for quick local iteration). Pair
# it with a local Metaflow profile, e.g.:
#     AUTOFILL_LOCAL=1 METAFLOW_PROFILE=local python autofill_flow.py run ...
_RUN_LOCAL = os.environ.get("AUTOFILL_LOCAL") == "1"


def maybe_kubernetes(**kwargs):
    """@kubernetes(...) normally, but a no-op when AUTOFILL_LOCAL=1."""
    def decorator(func):
        return func if _RUN_LOCAL else kubernetes(**kwargs)(func)
    return decorator

from dotraining import (
    Config,
    DEFAULT_DATA_VARIANT,
    DEFAULT_MODEL_NAME,
    DEFAULT_NUM_EPOCHS,
    train,
    evaluate_model,
    wandb_config,
    ACCURACY,
    CLASSIFICATION_REPORT,
    F1,
    KAPPA,
    PRECISION,
    RECALL,
    FIELD_ACCURACY,
    LOCALE_ACCURACY,
    LOCALE_SUPPORT,
    ENGLISH_ACCURACY,
    NON_ENGLISH_ACCURACY,
    ENGLISH_COUNT,
    NON_ENGLISH_COUNT,
)

# The headline scalar metrics logged to W&B and surfaced in the end step.
# (Everything in the eval result except the nested classification report.)
SUMMARY_METRIC_KEYS = [ACCURACY, F1, PRECISION, RECALL, KAPPA,
                       "totalAccuracy", "closeAccuracy", "blankRate",
                       ENGLISH_ACCURACY, NON_ENGLISH_ACCURACY]

# Image built from ml-services/ml_shared/dockers/metaflow_autofill_generation.
# Swap the tag to your branch name to test a branch build, e.g.
# metaflow_autofill_generation:my-branch-name.
GPU_IMAGE = (
    "us-docker.pkg.dev/moz-fx-mozsoc-ml-nonprod/metaflow-dockers/"
    "metaflow_autofill_generation:autofill_docker"
)


def _zip_dir(path):
    """Return the contents of a directory as the bytes of a zip archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _dirs, files in os.walk(path):
            for name in files:
                filepath = os.path.join(root, name)
                zf.write(filepath, os.path.relpath(filepath, path))
    return buf.getvalue()


def _unzip_to(blob, path):
    """Extract a zip archive (as bytes) into the given directory."""
    os.makedirs(path, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(path)


def _wandb_detail_payload(metrics, wandb):
    """Build per-class and per-locale W&B metrics from an eval result.

    Returns (scalars, tables): scalars are namespaced so each field/locale is a
    chartable metric (e.g. ``per_class_f1/address-line1``,
    ``locale_accuracy/en-US``); tables give a sortable single-run view.
    """
    aggregate_keys = {"accuracy", "macro avg", "weighted avg"}
    report = metrics.get(CLASSIFICATION_REPORT, {}) or {}
    field_acc = metrics.get(FIELD_ACCURACY, {}) or {}
    locale_acc = metrics.get(LOCALE_ACCURACY, {}) or {}
    locale_sup = metrics.get(LOCALE_SUPPORT, {}) or {}

    scalars = {}
    # Per-class scalars -- one chartable series per field type.
    for field, acc in field_acc.items():
        scalars[f"per_class_accuracy/{field}"] = acc
    for field, stats in report.items():
        if field in aggregate_keys or not isinstance(stats, dict):
            continue
        if "precision" in stats:
            scalars[f"per_class_precision/{field}"] = stats["precision"]
        if "recall" in stats:
            scalars[f"per_class_recall/{field}"] = stats["recall"]
        if "f1-score" in stats:
            scalars[f"per_class_f1/{field}"] = stats["f1-score"]
    # Per-locale accuracy + the English split.
    for loc, acc in locale_acc.items():
        scalars[f"locale_accuracy/{loc}"] = acc
    scalars["accuracy_english"] = metrics.get(ENGLISH_ACCURACY, 0.0)
    scalars["accuracy_non_english"] = metrics.get(NON_ENGLISH_ACCURACY, 0.0)

    tables = {}
    pc = wandb.Table(columns=["field", "support", "precision", "recall", "f1", "accuracy"])
    for field in sorted(field_acc):
        stats = report.get(field) if isinstance(report.get(field), dict) else {}
        pc.add_data(field, stats.get("support", ""), stats.get("precision", ""),
                    stats.get("recall", ""), stats.get("f1-score", ""), field_acc[field])
    tables["per_class_metrics"] = pc

    lt = wandb.Table(columns=["locale", "support", "accuracy"])
    for loc in sorted(locale_acc, key=lambda k: locale_sup.get(k, 0), reverse=True):
        lt.add_data(loc, locale_sup.get(loc, ""), locale_acc[loc])
    tables["locale_accuracy_table"] = lt

    return scalars, tables


class AutofillFlow(FlowSpec):
    """Train and evaluate the autofill field-type classifier."""

    model_name = Parameter(
        "model_name",
        help="Source model to fine-tune.",
        default=DEFAULT_MODEL_NAME,
    )
    data_variant = Parameter(
        "data_variant",
        help="Dataset variant suffix: '-supported' for supported mode, '' for all mode.",
        default=DEFAULT_DATA_VARIANT,
    )
    num_epochs = Parameter(
        "num_epochs",
        help="Number of training epochs.",
        default=DEFAULT_NUM_EPOCHS,
        type=int,
    )
    model_suffix = Parameter(
        "model_suffix",
        help="Extra suffix appended to the saved model name to test variations, e.g. '-updated'.",
        default="",
    )
    train_file = Parameter(
        "train_file",
        help="Training dataset filename. Empty uses 'training<data_variant>.txt'; "
             "set e.g. 'training-supported-expanded.txt' to train on a different file.",
        default="",
    )
    english_only = Parameter(
        "english_only",
        help="Train/validate on English-locale rows only. Evaluation still runs on "
             "the full test set so the English vs non-English split stays visible.",
        default=False,
        type=bool,
    )
    num_folds = Parameter(
        "num_folds",
        help="K-fold cross-validation. >0 means no separate validation file: the "
             "training pool is split into K form-grouped folds; this run trains on "
             "all but --fold_index and validates on it. Test set untouched. Run "
             "fold_index 0..K-1 for out-of-fold predictions (oof_outliers.py).",
        default=0,
        type=int,
    )
    fold_index = Parameter(
        "fold_index", help="Which fold (0..num_folds-1) is held out for validation.",
        default=0, type=int,
    )
    fold_seed = Parameter(
        "fold_seed", help="Seed for the deterministic form->fold assignment.",
        default=20261106, type=int,
    )
    train_fraction = Parameter(
        "train_fraction",
        help="Learning-curve subsample: keep this fraction (0-1] of the TRAIN "
             "split, grouped by form. Validation fold and test stay full, so "
             "100/75/50/25%% runs share the same held-out eval. 1.0 = no-op.",
        default=1.0, type=float,
    )
    group_by_domain = Parameter(
        "group_by_domain",
        help="Group folds + the %% subsample BY DOMAIN for forms with a known "
             "domain (de_domain_map.json), else by form. Removes same-domain "
             "near-duplicate leakage from the German validation fold.",
        default=False, type=bool,
    )
    context_format = Parameter(
        "context_format",
        help="How prev/next-field context is encoded at load time: 'bb' keeps the "
             "raw bb/aa per-word prefixes; 'sep' regroups them into [SEP]-delimited "
             "sections; 'symbol' uses distinct single-token markers (• previous, "
             "§ next). 'triple' is a different architecture: current/previous/next "
             "are split into three strings, each run through a shared base "
             "transformer, and the three outputs fused by an MLP head. 'triple' is "
             "supported for train/test only -- not ONNX export, quantization, or "
             "the two-stage form_context flow. Reformatted on the fly; data files "
             "unchanged.",
        default="bb",
    )
    pooling = Parameter(
        "pooling",
        help="Pooling for the single-sequence path (context_format bb/sep/symbol): "
             "'cls' (default) uses the base model's standard [CLS]/pooler "
             "classification head; 'mean' classifies off attention-masked "
             "mean-pooled token embeddings, which matches encoders pretrained with "
             "mean pooling (e.g. sentence-transformers). Ignored for "
             "context_format='triple' (always mean-pools).",
        default="cls",
    )
    gen_to_real_ratio = Parameter(
        "gen_to_real_ratio",
        help="Cap GEN_* (synthetic) training rows at this ratio of real rows to "
             "reduce overfit, e.g. 1.0 = at most 1x as many GEN as real. "
             "<=0 keeps all. Subsamples on the fly; data files unchanged.",
        default=0.0,
        type=float,
    )
    cc_to_real_ratio = Parameter(
        "cc_to_real_ratio",
        help="Cap CC_* (common crawl) training rows at this ratio of real rows. "
             "<=0 keeps all. Subsamples on the fly; data files unchanged.",
        default=0.0,
        type=float,
    )
    gen_cc_to_real_ratio = Parameter(
        "gen_cc_to_real_ratio",
        help="Cap GEN_* forms that contain a cc-* field at this ratio of real rows "
             "(<=0 keeps all). Lets you protect credit-card synthetic while "
             "gen_to_real_ratio cuts the mostly-non-cc rest of GEN.",
        default=0.0,
        type=float,
    )
    subsample_validation = Parameter(
        "subsample_validation",
        help="Apply the gen/cc subsampling ratios to the VALIDATION set too (not "
             "just training), so validation reflects the reduced-synthetic mix and "
             "is a better real-site proxy. Testing is GEN-free, so unaffected.",
        default=False,
        type=bool,
    )
    eval_dataset = Parameter(
        "eval_dataset",
        help="Base name of the dataset to evaluate against (e.g. 'testing' or 'together').",
        default="testing",
    )
    wandb_project = Parameter(
        "wandb_project",
        help="Weights & Biases project to log to. Empty disables W&B logging.",
        default="form_autofill_flow",
    )
    learning_rate = Parameter(
        "learning_rate",
        help="Learning rate. 0 = auto (HF default 5e-5, or 2e-4 with --use_lora).",
        default=0.0,
        type=float,
    )
    head_learning_rate = Parameter(
        "head_learning_rate",
        help="Separate learning rate for the classification head (triple fusion "
             "head / mean pooler+classifier / standard classifier); the encoder "
             "stays on --learning_rate. 0 = single LR for everything. A higher "
             "value (e.g. 0.001) speeds a randomly-initialized head without "
             "disturbing the pretrained encoder; most useful for --context_format "
             "triple.",
        default=0.0,
        type=float,
    )
    encoder_layers = Parameter(
        "encoder_layers",
        help="Shrink the base encoder to this many evenly-spaced transformer "
             "layers before fine-tuning (e.g. 4 of 12). 0 = keep all. Cuts model "
             "size/latency; the reduced depth is saved so eval reloads it. "
             "Combine with prune_vocab.py for a much smaller model.",
        default=0,
        type=int,
    )
    keep_top_layers = Parameter(
        "keep_top_layers",
        help="With encoder_layers>0, force-retain the top N layers and evenly-space "
             "the rest over the lower layers (triple path). 0 = pure evenly-spaced. "
             "E.g. encoder_layers=5 keep_top_layers=2 -> [0,4,9,10,11] (keeps top two).",
        default=0,
        type=int,
    )
    encoder_layer_ids = Parameter(
        "encoder_layer_ids",
        help="Explicit comma-separated base-layer indices to keep (e.g. '0,1,4,7,11'), "
             "overriding encoder_layers/keep_top_layers (triple path). Empty = off.",
        default="",
        type=str,
    )
    head_interactions = Parameter(
        "head_interactions",
        help="Triple head only: also feed neighbor difference features "
             "(cur-prev, cur-next) to the fusion (5 sections instead of 3). "
             "Adds an explicit 'how does this field differ from its neighbors' "
             "signal. Default off.",
        default=False,
        type=bool,
    )
    hint_embed = Parameter(
        "hint_embed",
        help="Triple head only: concatenate per-section regex-hint one-hots "
             "(current/previous/next) to the fused vector just before the "
             "classifier, reading the hint from the '**hint<class>' token in a "
             "-relabelhint dataset and stripping it from the text. Default off.",
        default=False,
        type=bool,
    )
    head_proj_dim = Parameter(
        "head_proj_dim",
        help="Triple head only: insert a shared Linear(H->d) that projects each "
             "pooled section to this many dims before fusion (a regularizing "
             "bottleneck; smaller cached per-field vectors at serving). 0 = off.",
        default=0,
        type=int,
    )
    window_size = Parameter(
        "window_size",
        help="Attention head only (context_format='attention'): number of "
             "neighbor fields per side in the window. Must be <= the window the "
             "data was exported at; smaller values drop farther neighbors.",
        default=3,
        type=int,
    )
    num_heads = Parameter(
        "num_heads",
        help="Attention head only: number of attention heads (1 = single-head). "
             "hidden size must be divisible by this.",
        default=1,
        type=int,
    )
    pos_encoding = Parameter(
        "pos_encoding",
        help="Attention head only: positional encoding over the window -- "
             "'learned' (absolute per-slot embedding), 'rope' (rotary, relative "
             "offset), or 'none'.",
        default="learned",
    )
    window_fusion = Parameter(
        "window_fusion",
        help="context_format='attention' only: 'attention' (learned attention "
             "over the window) or 'concat' (the triple add/subtract MLP "
             "generalized to +-window_size; uses head_interactions/head_proj_dim).",
        default="attention",
    )
    head_full_current = Parameter(
        "head_full_current",
        help="Attention head with a bottleneck (head_proj_dim>0): keep the "
             "current field at full hidden width into the fusion; only the "
             "neighbor attention is bottlenecked. No effect without head_proj_dim.",
        default=False,
        type=bool,
    )
    head_concat_current = Parameter(
        "head_concat_current",
        help="Attention head: if False, classify from the attention context "
             "only (the current field still participates as a key/value via "
             "self-attention); no explicit concat of the current embedding.",
        default=True,
        type=bool,
    )
    train_batch_size = Parameter(
        "train_batch_size",
        help="Per-device training batch size.",
        default=8,
        type=int,
    )
    eval_batch_size = Parameter(
        "eval_batch_size",
        help="Per-device eval batch size.",
        default=8,
        type=int,
    )
    weight_decay = Parameter(
        "weight_decay",
        help="Weight decay.",
        default=0.0,
        type=float,
    )
    warmup_ratio = Parameter(
        "warmup_ratio",
        help="Fraction of total training steps to linearly warm the learning "
             "rate up from 0 (e.g. 0.1). 0 = no warmup. Helps ease in a "
             "randomly-initialized head such as the context_format='triple' "
             "fusion head.",
        default=0.0,
        type=float,
    )
    use_lora = Parameter(
        "use_lora",
        help="Enable LoRA (parameter-efficient) fine-tuning.",
        default=False,
        type=bool,
    )
    lora_r = Parameter(
        "lora_r",
        help="LoRA rank.",
        default=8,
        type=int,
    )
    lora_alpha = Parameter(
        "lora_alpha",
        help="LoRA alpha (scaling).",
        default=16,
        type=int,
    )
    lora_dropout = Parameter(
        "lora_dropout",
        help="LoRA dropout.",
        default=0.1,
        type=float,
    )
    close_label_eps = Parameter(
        "close_label_eps",
        help="Close Label EPS",
        default=0,
        type=float,
    )

    # --- base-model construction -----------------------------------------
    # The encoder these runs fine-tune is not a stock checkpoint: it is a
    # vocab-pruned derivative whose embedding table is chosen BY THE TRAINING
    # DATA. Historically that derivative was built by hand and passed in via
    # `model_name`, which is how the v1.0.0 base came to live at
    # /tmp/minilm-pruned-worldja and then vanish. Setting `base_model` below
    # makes the flow build it as a step of the run, so the base is an artifact
    # of the run that used it and the recipe is recorded with the result.
    base_model = Parameter(
        "base_model",
        help="Upstream model to vocab-prune into this run's base, e.g. "
             "'microsoft/Multilingual-MiniLM-L12-H384'. Empty (default) keeps the "
             "old behaviour: fine-tune `model_name` directly.",
        default="",
    )
    base_tokenizer = Parameter(
        "base_tokenizer",
        help="Take the vocabulary from this model instead of `base_model`'s "
             "own, for a checkpoint that publishes no tokenizer.json and "
             "cannot be converted in this image. It must index the same "
             "embedding table; --expect_vocab_sha256 proves it did.",
        default="",
    )
    base_tokenizer_revision = Parameter(
        "base_tokenizer_revision",
        help="Pin `base_tokenizer` to a hub commit sha or tag.",
        default="",
    )
    base_revision = Parameter(
        "base_revision",
        help="Pin `base_model` to a hub commit sha or tag. Recorded in the "
             "fingerprint either way, so an unpinned run still says what it got.",
        default="",
    )
    prune_corpus = Parameter(
        "prune_corpus",
        help="Comma-separated dataset files whose tokens the pruned vocabulary "
             "keeps. Prune over TRAIN (+validation) only to keep honest OOV on "
             "the test set -- see docs/retraining.md.",
        default="",
    )
    prune_min_count = Parameter(
        "prune_min_count",
        help="Keep base tokens occurring at least this many times in the corpus.",
        default=1,
        type=int,
    )
    prune_keep_scripts = Parameter(
        "prune_keep_scripts",
        help="Comma list of Unicode scripts to retain in full regardless of the "
             "corpus (cjk,hangul,devanagari,arabic,cyrillic,malayalam).",
        default="",
    )
    prune_keep_top_tokens = Parameter(
        "prune_keep_top_tokens",
        help="Fold in each language's top-N frequent words via wordfreq, e.g. "
             "'en:8000,de:8000'. Corpus-independent, so a held-out slice still "
             "sees realistic OOV.",
        default="",
    )
    prune_keep_top_words = Parameter(
        "prune_keep_top_words",
        help="Read `prune_keep_top_tokens`' word lists from this frozen JSON "
             "(prune_vocab.py --dump-top-words) instead of calling wordfreq. "
             "The training image has no wordfreq, and pinning the words makes "
             "the vocabulary independent of which release would be installed.",
        default="",
    )
    base_from_run = Parameter(
        "base_from_run",
        help="Reuse the pruned base built by an earlier run, e.g. "
             "'AutofillFlow/12345'. Skips pruning and takes that run's exact "
             "base artifact, so a sweep shares one base instead of rebuilding "
             "(and possibly re-deriving) it per run.",
        default="",
    )
    expect_vocab_sha256 = Parameter(
        "expect_vocab_sha256",
        help="Fail the run unless the pruned vocabulary hashes to this value. "
             "This is the reproducibility lock: it turns silent drift in a "
             "corpus file, a library version or an argument into a failed run "
             "rather than a differently-shaped model nobody notices.",
        default="",
    )

    strip_type_marker = Parameter(
        "strip_type_marker",
        help="Strip the '**'<type> marker from context text (train/val/test) so a "
             "retrained model matches Firefox inference, which drops the '**' "
             "(keeping only the type word). See dotraining.strip_type_marker.",
        default=False,
        type=bool,
    )


    def _restore_base(self):
        """Unpack this run's pruned base and return its path (None if unused).

        Both train AND evaluate need it: evaluate_model() builds its tokenizer
        from cfg.modelName (dotraining.py), so an evaluate step that fell back
        to the default model_name would tokenize with the wrong vocabulary and
        index past the pruned embedding table -- a CUDA device-side assert.
        """
        if not self.base_artifact:
            return None
        base_dir = os.path.abspath("pruned-base")
        if not os.path.isdir(base_dir):
            # Remote @kubernetes steps don't share a filesystem, so the base
            # comes through the datastore the same way the trained model does.
            _unzip_to(self.base_artifact, base_dir)
        return base_dir

    def _config(self, model_name=None):
        cfg = Config(
            modelName=model_name or self.model_name,
            dataVariant=self.data_variant,
            numEpochs=self.num_epochs,
            modelSuffix=self.model_suffix,
            trainFile=self.train_file,
            englishOnly=self.english_only,
            numFolds=self.num_folds,
            foldIndex=self.fold_index,
            foldSeed=self.fold_seed,
            trainFraction=self.train_fraction,
            groupByDomain=self.group_by_domain,
            contextFormat=self.context_format,
            pooling=self.pooling,
            encoderLayers=self.encoder_layers,
            keepTopLayers=self.keep_top_layers,
            encoderLayerIds=self.encoder_layer_ids,
            headLearningRate=self.head_learning_rate,
            headInteractions=self.head_interactions,
            headProjDim=self.head_proj_dim,
            hintEmbed=self.hint_embed,
            windowSize=self.window_size,
            numHeads=self.num_heads,
            posEncoding=self.pos_encoding,
            windowFusion=self.window_fusion,
            headFullCurrent=self.head_full_current,
            headConcatCurrent=self.head_concat_current,
            genToRealRatio=self.gen_to_real_ratio,
            ccToRealRatio=self.cc_to_real_ratio,
            genCcToRealRatio=self.gen_cc_to_real_ratio,
            subsampleValidation=self.subsample_validation,
            learningRate=self.learning_rate,
            trainBatchSize=self.train_batch_size,
            evalBatchSize=self.eval_batch_size,
            weightDecay=self.weight_decay,
            warmupRatio=self.warmup_ratio,
            useLora=self.use_lora,
            loraR=self.lora_r,
            loraAlpha=self.lora_alpha,
            loraDropout=self.lora_dropout,
            closeLabelEps=self.close_label_eps,
            stripTypeMarker=self.strip_type_marker,
        )
        if self.wandb_project:
            # One W&B run per Metaflow run, shared across the train and eval
            # steps so training curves and final metrics land together -- this
            # is what parameter sweeps compare across.
            cfg.wandbProject = self.wandb_project
            cfg.wandbRunId = f"{current.flow_name}-{current.run_id}"
            cfg.wandbRunName = f"{cfg.saveModelName}-{current.run_id}"
        return cfg

    @maybe_kubernetes(image=GPU_IMAGE)
    @step
    def start(self):
        """Resolve configuration and record where the model will be saved."""
        cfg = self._config()
        self.save_model_dir = cfg.saveModelDir
        self.save_model_name = cfg.saveModelName
        train_file = self.train_file or f"training{self.data_variant}.txt"
        # Name the encoder this run will ACTUALLY fine-tune. Reporting
        # model_name while --base_model is set describes a checkpoint the run
        # never touches.
        if self.base_from_run:
            source = f"base reused from {self.base_from_run}"
        elif self.base_model:
            source = f"{self.base_model} (vocab-pruned in prepare_base)"
        else:
            source = self.model_name
        print(f"Training {source} -> {self.save_model_dir} "
              f"({self.num_epochs} epochs, variant '{self.data_variant}', "
              f"train_file '{train_file}', english_only={self.english_only}, "
              f"context_format={self.context_format}, "
              f"gen_ratio={self.gen_to_real_ratio}, cc_ratio={self.cc_to_real_ratio}, "
              f"lora={self.use_lora}, lr={self.learning_rate or 'auto'}, "
              f"train_batch={self.train_batch_size})")
        self.next(self.prepare_base)

    # NOTE: some upstream bases ship only `sentencepiece.bpe.model` and no
    # `tokenizer.json` (microsoft/Multilingual-MiniLM-L12-H384, v1.0.0's base),
    # so loading them forces a slow->fast tokenizer conversion the GPU image
    # cannot do -- it lacks tiktoken. Layering it with @pypi would require
    # --environment=fast-bakery for EVERY step, rebuilding the GPU environment
    # too. Until the image carries tiktoken, build such a base out-of-band with
    # prune_vocab.py and pass the directory as --model_name together with
    # --expect_vocab_sha256, which verifies it just as strictly.
    @maybe_kubernetes(image=GPU_IMAGE)
    @step
    def prepare_base(self):
        """Build (or fetch) the vocab-pruned encoder this run fine-tunes.

        Three paths, in order of precedence:

        * ``base_from_run`` -- take an earlier run's base artifact verbatim.
          Nothing is recomputed, so a parameter sweep is guaranteed to share one
          base rather than each arm re-deriving a slightly different vocabulary.
        * ``base_model`` -- prune it here. The result is stored as a run
          artifact, so the base can never again be a directory in /tmp that
          outlives nothing.
        * neither -- fine-tune ``model_name`` directly, as before.
        """
        self.base_artifact = None
        self.base_fingerprint = None

        if self.base_from_run:
            from metaflow import Run
            prior = Run(self.base_from_run)
            self.base_artifact = prior.data.base_artifact
            self.base_fingerprint = prior.data.base_fingerprint
            if self.base_artifact is None:
                raise RuntimeError(
                    f"{self.base_from_run} has no pruned base to reuse "
                    "(it was run without --base_model).")
            print(f"Reusing base from {self.base_from_run}: "
                  f"{self.base_fingerprint['kept']} tokens, "
                  f"vocab sha256 {self.base_fingerprint['vocab_sha256'][:16]}")

        elif self.base_model:
            from prune_vocab import prune
            corpus = [c.strip() for c in self.prune_corpus.split(",") if c.strip()]
            if not corpus:
                raise RuntimeError("--base_model needs --prune_corpus: the pruned "
                                   "vocabulary is chosen by the data.")
            missing = [c for c in corpus if not os.path.exists(c)]
            if missing:
                raise RuntimeError(f"prune corpus file(s) not found: {missing}")
            out = os.path.abspath("output-models/pruned-base")
            self.base_fingerprint = prune(
                model=self.base_model, corpus=corpus, out=out,
                min_count=self.prune_min_count,
                keep_scripts=self.prune_keep_scripts,
                keep_top_tokens=self.prune_keep_top_tokens,
                revision=self.base_revision or None,
                tokenizer=self.base_tokenizer or None,
                tokenizer_revision=self.base_tokenizer_revision or None,
                keep_top_words=self.prune_keep_top_words or None)
            self.base_artifact = _zip_dir(out)
            print(f"Built pruned base: {self.base_fingerprint['kept']} tokens "
                  f"from {self.base_fingerprint['base_vocab']}, "
                  f"vocab sha256 {self.base_fingerprint['vocab_sha256'][:16]} "
                  f"({len(self.base_artifact)} bytes archived)")

        else:
            print(f"No base_model given; fine-tuning {self.model_name} directly.")
            # A staged local base needs its weights to have survived packaging,
            # and Metaflow packages by SUFFIX: the default .py,.json,.txt takes
            # config.json and tokenizer.json but leaves model.safetensors
            # behind, so the directory arrives looking complete and train dies
            # half an hour later. Check it here, while the message is cheap.
            if os.path.isdir(self.model_name):
                weights = ("model.safetensors", "pytorch_model.bin")
                if not any(os.path.exists(os.path.join(self.model_name, w))
                           for w in weights):
                    raise RuntimeError(
                        f"staged base '{self.model_name}' has no weights "
                        f"({' or '.join(weights)}); it contains only "
                        f"{sorted(os.listdir(self.model_name))}.\n"
                        "Metaflow packages by suffix and the default list has "
                        "no .safetensors. Re-submit with:\n"
                        "  METAFLOW_DEFAULT_PACKAGE_SUFFIXES=.py,.json,.txt,"
                        ".safetensors python autofill_flow.py run ...")

        # The lock. Checked whichever way the base arrived -- freshly pruned,
        # reused from another run, or handed in as --model_name. "I reused run
        # X" is only a guarantee if X built what you think it did, and a base
        # someone staged by hand is exactly the case worth checking.
        if self.expect_vocab_sha256:
            if self.base_fingerprint is not None:
                got = self.base_fingerprint["vocab_sha256"]
            else:
                # No prune this run: verify the vocabulary of --model_name
                # itself. This is the route for a base whose upstream tokenizer
                # cannot be converted in this image (see docs/retraining.md).
                from prune_vocab import vocab_digest
                got = vocab_digest(self.model_name)
                print(f"Verifying the vocabulary of {self.model_name} directly "
                      "(no prune this run)")
            if got != self.expect_vocab_sha256:
                raise RuntimeError(
                    "pruned vocabulary does not match the expected fingerprint.\n"
                    f"  expected {self.expect_vocab_sha256}\n"
                    f"  got      {got}\n"
                    "Something that feeds the vocabulary changed: a corpus file, "
                    "a library version, the base revision, or a prune argument. "
                    "The full fingerprint is this run's `base_fingerprint`.")
            print(f"Vocabulary fingerprint matches: {got[:16]}")

        self.next(self.train)

    @maybe_kubernetes(image=GPU_IMAGE,
                gpu_vendor="nvidia",
                gpu=1,
              )
    @step
    def train(self):
        """Fine-tune the model and save it to the output-models directory."""
        if self.wandb_project:
            # Loads WANDB_API_KEY (and other job secrets) into the environment.
            # Imported lazily so the deploy-time flow import doesn't require the
            # GCP secret-manager deps that common.secrets pulls in.
            from common.secrets import load_env
            load_env()
        base_dir = self._restore_base()
        if base_dir:
            print(f"Fine-tuning the pruned base from {base_dir} "
                  f"({self.base_fingerprint['kept']} tokens)")
        cfg = self._config(model_name=base_dir)
        self.save_model_dir = train(cfg)
        # Persist the trained model as a Metaflow artifact so the separate
        # evaluate step can reload it. Remote @kubernetes steps don't share a
        # filesystem, so we ship the model through the datastore rather than
        # relying on output-models/ being present in the next pod.
        self.model_artifact = _zip_dir(self.save_model_dir)
        print(f"Saved trained model to {self.save_model_dir} "
              f"({len(self.model_artifact)} bytes archived)")
        self.next(self.evaluate)

    @maybe_kubernetes(image=GPU_IMAGE,
                gpu_vendor="nvidia",
                gpu=1
                )
    @step
    def evaluate(self):
        """Evaluate the trained model, store metrics, and log them to W&B."""
        if self.wandb_project:
            # Loads WANDB_API_KEY before we resume the run to log metrics.
            from common.secrets import load_env
            load_env()
        cfg = self._config(model_name=self._restore_base())
        # Restore the model packaged by the train step into the directory the
        # classifier pipeline expects to load from.
        _unzip_to(self.model_artifact, cfg.saveModelDir)
        self.metrics = evaluate_model(cfg, self.eval_dataset)
        self.classification_report = self.metrics[CLASSIFICATION_REPORT]
        # Headline scalars, stored as their own artifacts and logged to W&B.
        self.summary_metrics = {k: self.metrics[k] for k in SUMMARY_METRIC_KEYS}
        # Per-class and per-locale breakdowns, also kept as artifacts for `dump`.
        self.field_accuracy = self.metrics[FIELD_ACCURACY]
        self.locale_accuracy = self.metrics[LOCALE_ACCURACY]
        self.locale_support = self.metrics[LOCALE_SUPPORT]

        if self.wandb_project:
            import wandb
            # Resume the run started in train so the eval metrics attach to the
            # same run (and the same hyperparameter config) for sweeps.
            wandb.init(
                project=cfg.wandbProject,
                id=cfg.wandbRunId,
                name=cfg.wandbRunName,
                resume="allow",
                config=wandb_config(cfg),
            )
            wandb.log(self.summary_metrics)
            wandb.summary.update(self.summary_metrics)
            # Per-class (incl. address-line1) and per-locale metrics as chartable
            # scalars + sortable tables.
            detail_scalars, detail_tables = _wandb_detail_payload(self.metrics, wandb)
            wandb.log({**detail_scalars, **detail_tables})
            wandb.summary.update(detail_scalars)
            wandb.finish()

        print(f"Accuracy: {self.metrics[ACCURACY]:.4f}  F1: {self.metrics[F1]:.4f}  "
              f"English: {self.metrics[ENGLISH_ACCURACY]:.4f} "
              f"({self.metrics[ENGLISH_COUNT]})  "
              f"Non-English: {self.metrics[NON_ENGLISH_ACCURACY]:.4f} "
              f"({self.metrics[NON_ENGLISH_COUNT]})")
        self.next(self.end)

    @step
    def end(self):
        """Done. Print the headline metrics (also stored as artifacts / in W&B)."""
        print("Flow complete. Headline metrics:")
        for key in SUMMARY_METRIC_KEYS:
            print(f"  {key}: {self.summary_metrics[key]:.4f}")


if __name__ == "__main__":
    AutofillFlow()
