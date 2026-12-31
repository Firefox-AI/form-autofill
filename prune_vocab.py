#!/usr/bin/env python
"""Shrink a model's token-embedding table to the vocabulary its data uses.

The multilingual encoders (e.g. sentence-transformers/paraphrase-multilingual-
MiniLM-L12-v2) spend the vast majority of their parameters on a ~250k-token
embedding matrix covering 100+ languages -- ~82% of the model. We only support a
handful of locales, so most of that table is dead weight. This tool keeps only
the tokens that actually appear when tokenizing the datasets (plus all special
and byte-fallback tokens), slices the embedding rows accordingly, rebuilds the
tokenizer over the reduced vocabulary, and writes a smaller base checkpoint.

Point training at the result:

    python prune_vocab.py \
        --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
        --corpus processed_datasets/training-supported.txt \
                 processed_datasets/validation-supported.txt \
                 processed_datasets/testing-supported.txt \
        --out output-models/minilm-pruned
    # then: ... --model_name output-models/minilm-pruned

Notes / assumptions:
- Works with a *fast* Unigram tokenizer (XLM-R / SentencePiece family) where the
  backend vocab index equals the token id (verified for MiniLM-L12). It remaps
  every id reference (vocab, unk_id, added_tokens, post-processor specials).
- Every context_format is covered: each dataset row's text is tokenized raw, as
  the sep/symbol re-encodings, and as the three triple sections (aa/bb stripped),
  so the kept vocab is a superset of what any format feeds the model.
- Only the input embeddings shrink; layers/hidden size are unchanged. Combine
  with fewer layers and int8 quantization for further reductions.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re

import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from dotraining import reformat_context, split_context, ignoreLineCount

# Byte-fallback tokens (<0x00>..<0xFF>): always kept so byte_fallback still works
# for characters unseen in the corpus.
_BYTE_TOKEN = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def iter_texts(paths):
  """Yield every string worth tokenizing from the dataset files.

  Dataset rows are CSV: filename, fieldname, index, text. We yield the text in
  all the forms a model might see it: raw (bb), the sep/symbol re-encodings, and
  the three triple sections. Lines that aren't CSV are treated as raw text.
  """
  for path in paths:
    with open(path, encoding="utf-8") as fh:
      for line in fh:
        line = line.strip()
        if not line:
          continue
        parts = line.split(",", ignoreLineCount + 1)
        text = parts[ignoreLineCount + 1] if len(parts) > ignoreLineCount + 1 else line
        yield text                                   # bb (raw prefixes)
        yield reformat_context(text, "sep")
        yield reformat_context(text, "symbol")
        for section in split_context(text):          # triple sections
          yield section


def collect_used_ids(tokenizer, texts, min_count):
  """Token ids that occur at least `min_count` times across `texts`."""
  from collections import Counter
  counts = Counter()
  batch = []
  def flush():
    if not batch:
      return
    for ids in tokenizer(batch, add_special_tokens=True)["input_ids"]:
      counts.update(ids)
    batch.clear()
  for t in texts:
    batch.append(t)
    if len(batch) >= 1000:
      flush()
  flush()
  return {tok_id for tok_id, c in counts.items() if c >= min_count}


# Unicode blocks for --keep-scripts: force-retain every base-vocab token whose
# characters fall here (plus its pretrained embedding), so coverage of a script
# is complete and independent of how much of that language is in the corpus.
_SCRIPT_RANGES = {
  "cjk": [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
          (0x3040, 0x309F), (0x30A0, 0x30FF)],   # kanji/kana too (ja)
  "hangul": [(0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xAC00, 0xD7A3)],
  "devanagari": [(0x0900, 0x097F)],
  "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
  "cyrillic": [(0x0400, 0x04FF), (0x0500, 0x052F)],
  "malayalam": [(0x0D00, 0x0D7F)],
}


def collect_script_ids(vocab, script_names):
  """Vocab ids whose piece contains a char in any requested script block."""
  ranges = [r for name in script_names for r in _SCRIPT_RANGES.get(name, [])]
  if not ranges:
    return set()
  def in_script(ch):
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in ranges)
  return {i for i, (piece, _s) in enumerate(vocab)
          if any(in_script(c) for c in piece)}


def resolve_top_words(spec):
  """Expand 'lang:N,lang:N' into {lang: [word, ...]} using wordfreq."""
  from wordfreq import top_n_list
  words = {}
  for part in (spec or "").split(","):
    if not part.strip():
      continue
    lang, n = part.split(":")
    words[lang.strip()] = list(top_n_list(lang.strip(), int(n)))
  return words


def dump_top_words(spec, path):
  """Freeze a --keep-top-tokens spec to a file, so the prune no longer needs
  wordfreq installed -- and no longer depends on WHICH wordfreq is installed.

  wordfreq's lists change between releases, which silently changes the
  vocabulary. Writing the words down turns a library version into data that
  can be committed, reviewed and hashed. It also lets the prune run in an
  image without wordfreq, which is the immediate reason this exists.
  """
  payload = {"spec": spec,
             "wordfreq_version": _pkg_version("wordfreq"),
             "words": resolve_top_words(spec)}
  with open(path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=1)
  n = sum(len(v) for v in payload["words"].values())
  print(f"wrote {n} words for '{spec}' (wordfreq "
        f"{payload['wordfreq_version']}) -> {path}")


def collect_top_lang_ids(tokenizer, spec, words_file=None):
  """Token ids composing each language's top-N frequent words, so common
  language subwords survive pruning regardless of the corpus. `spec` is
  'lang:N,lang:N' (e.g. 'en:8000,de:8000'); empty -> no-op.

  The words come from `words_file` when given (see dump_top_words) and from
  wordfreq otherwise. Ids are always resolved here, against the tokenizer
  actually being pruned.
  """
  spec = (spec or "").strip()
  if not spec:
    return set()
  if words_file:
    payload = json.load(open(words_file, encoding="utf-8"))
    if payload.get("spec") != spec:
      raise SystemExit(
          f"{words_file} was frozen for spec '{payload.get('spec')}' but this "
          f"run asks for '{spec}'. Re-dump it, or fix the spec.")
    words = payload["words"]
  else:
    words = resolve_top_words(spec)
  ids = set()
  for lang_words in words.values():
    for word in lang_words:
      ids.update(tokenizer(word, add_special_tokens=False)["input_ids"])
  return ids


def remap_post_processor(pp, old2new):
  """Rewrite special-token id references inside a (possibly nested) post-processor."""
  if not pp:
    return
  if pp.get("type") == "Sequence":
    for sub in pp.get("processors", []):
      remap_post_processor(sub, old2new)
  for entry in (pp.get("special_tokens") or {}).values():
    entry["ids"] = [old2new[i] for i in entry["ids"]]


def _find_metaspace(pre_tokenizer):
  """Return the Metaspace pre-tokenizer dict (top-level or nested in a
  Sequence), or None if the tokenizer isn't a Metaspace/SentencePiece one."""
  if not pre_tokenizer:
    return None
  if pre_tokenizer.get("type") == "Metaspace":
    return pre_tokenizer
  if pre_tokenizer.get("type") == "Sequence":
    for pt in pre_tokenizer.get("pretokenizers", []):
      if pt.get("type") == "Metaspace":
        return pt
  return None


def make_transformersjs_compatible(spec):
  """Rewrite a Metaspace/SentencePiece pre-tokenizer into the single-`Metaspace`
  form that transformers.js reproduces correctly, in place on `spec`.

  Newer `tokenizers` serialize the XLM-R/SentencePiece pre-tokenizer as
  `Sequence[WhitespaceSplit, Metaspace(prepend_scheme="always")]` WITHOUT
  `add_prefix_space`. transformers.js (as of 3.5.1, vendored in Firefox) only
  prepends the leading `▁` metaspace marker when `add_prefix_space` is truthy,
  and the WhitespaceSplit strips the spaces that would otherwise produce the
  internal `▁`. The result: transformers.js tokenizes word-initial tokens to the
  bare (`name`) vocab entry instead of the word-initial (`▁name`) one, so the
  encoder -- indexed to the `▁`-prefixed ids -- gets the wrong embeddings.

  Collapsing to a single `Metaspace` with `add_prefix_space: true` makes
  transformers.js match the HF (Python) tokenization exactly, and leaves the HF
  tokenization itself unchanged (verified byte-identical), so training/offline
  ids are unaffected. No-op for non-Metaspace tokenizers (e.g. WordPiece)."""
  ms = _find_metaspace(spec.get("pre_tokenizer"))
  if ms is None:
    return
  fixed = {
      "type": "Metaspace",
      "replacement": ms.get("replacement", "▁"),
      "prepend_scheme": ms.get("prepend_scheme", "always"),
      "split": ms.get("split", True),
      "add_prefix_space": True,
  }
  spec["pre_tokenizer"] = fixed
  # Keep the decoder consistent with the pre-tokenizer.
  if (spec.get("decoder") or {}).get("type") == "Metaspace":
    spec["decoder"] = {**fixed, "type": "Metaspace"}


def build_pruned_tokenizer(tokenizer, kept, old2new):
  """Rebuild the fast tokenizer over the reduced, reindexed vocabulary."""
  from tokenizers import Tokenizer
  spec = json.loads(tokenizer.backend_tokenizer.to_str())
  model = spec["model"]
  model["vocab"] = [model["vocab"][i] for i in kept]
  if model.get("unk_id") is not None:
    model["unk_id"] = old2new[model["unk_id"]]
  for added in spec.get("added_tokens", []):
    added["id"] = old2new[added["id"]]
  remap_post_processor(spec.get("post_processor"), old2new)
  # Ensure the pruned tokenizer.json tokenizes identically under transformers.js
  # (Firefox) and HF Python -- see make_transformersjs_compatible.
  make_transformersjs_compatible(spec)

  new_backend = Tokenizer.from_str(json.dumps(spec))
  # Carry over the special-token strings so the wrapper resolves them by name.
  specials = {k: v for k, v in {
      "bos_token": tokenizer.bos_token, "eos_token": tokenizer.eos_token,
      "unk_token": tokenizer.unk_token, "sep_token": tokenizer.sep_token,
      "cls_token": tokenizer.cls_token, "pad_token": tokenizer.pad_token,
      "mask_token": tokenizer.mask_token,
  }.items() if v is not None}
  return PreTrainedTokenizerFast(
      tokenizer_object=new_backend,
      model_max_length=tokenizer.model_max_length,
      **specials,
  )


def remap_config_ids(config, old2new):
  """Update token-id fields on the model config to the new ids."""
  for attr in ("pad_token_id", "bos_token_id", "eos_token_id",
               "unk_token_id", "sep_token_id", "cls_token_id", "mask_token_id"):
    val = getattr(config, attr, None)
    if val is not None and val in old2new:
      setattr(config, attr, old2new[val])


def vocab_digest(model_or_dir, revision=None):
  """sha256 over a tokenizer's vocabulary pieces, in order.

  The same value `prune()` reports as `vocab_sha256`, computed from a saved
  model instead of from a prune, so a base handed to the flow by any route can
  be checked against the recipe that was supposed to produce it.
  """
  kw = {"revision": revision} if revision else {}
  tok = AutoTokenizer.from_pretrained(model_or_dir, **kw)
  pieces = [v[0] if isinstance(v, (list, tuple)) else v
            for v in json.loads(tok.backend_tokenizer.to_str())["model"]["vocab"]]
  return hashlib.sha256("\x00".join(pieces).encode()).hexdigest()


def _file_digest(path):
  h = hashlib.sha256()
  with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def _pkg_version(name):
  try:
    return importlib.metadata.version(name)
  except Exception:
    return None


def _resolve_revision(model):
  """The hub commit a model name resolves to, or None for a local path."""
  if os.path.isdir(model):
    return None
  try:
    from huggingface_hub import model_info
    return model_info(model).sha
  except Exception:
    return None


def prune(model, corpus, out, min_count=1, keep_scripts="", keep_top_tokens="",
          revision=None, tokenizer=None, tokenizer_revision=None,
          keep_top_words=None, verbose=True):
  """Prune `model`'s embedding table to the vocabulary `corpus` uses.

  This is what the CLI runs, exposed so the training flow can build the base
  model as a step of the run instead of depending on a checkpoint someone
  produced by hand. Returns a fingerprint dict identifying every input that
  can change the result, so two runs can be compared without diffing weights.

  `tokenizer` takes the vocabulary from somewhere other than `model` itself.
  That is for checkpoints publishing only `sentencepiece.bpe.model`, where
  converting slow->fast needs packages a training image may not have:
  `microsoft/Multilingual-MiniLM-L12-H384` is XLM-R's tokenizer, and
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` publishes that
  same tokenizer already converted. Weights still come from `model`. The two
  vocabularies must be the same size as the embedding table, which is checked
  below, and `vocab_sha256` proves after the fact that the right one was used.
  """
  kw = {"revision": revision} if revision else {}
  tok_src = tokenizer or model
  tok_kw = ({"revision": tokenizer_revision} if tokenizer_revision
            else (kw if tok_src == model else {}))
  tokenizer = AutoTokenizer.from_pretrained(tok_src, **tok_kw)
  mdl = AutoModel.from_pretrained(model, **kw)
  if not tokenizer.is_fast:
    raise SystemExit("This tool requires a fast tokenizer.")

  # The table may be LONGER than the vocabulary -- Multilingual-MiniLM pads to
  # 250037 rows for 250002 tokens -- but never shorter, or ids index off the
  # end. Equal size is not proof the tokenizer is the right one; the
  # vocab_sha256 lock downstream is what proves that.
  rows = mdl.get_input_embeddings().weight.shape[0]
  if len(tokenizer) > rows:
    raise SystemExit(
        f"tokenizer '{tok_src}' has {len(tokenizer)} tokens but '{model}' has "
        f"only {rows} embedding rows, so its ids index past the table.")
  if tok_src != model and verbose:
    print(f"tokenizer from {tok_src}: {len(tokenizer)} tokens "
          f"into {model}'s {rows} embedding rows")

  vocab = json.loads(tokenizer.backend_tokenizer.to_str())["model"]["vocab"]
  old_size = len(vocab)

  used = collect_used_ids(tokenizer, iter_texts(corpus), min_count)
  always = set(tokenizer.all_special_ids)
  always |= set(tokenizer.added_tokens_decoder.keys())
  always |= {i for i, (piece, _score) in enumerate(vocab) if _BYTE_TOKEN.match(piece)}
  scripts = [s.strip() for s in (keep_scripts or "").split(",") if s.strip()]
  script_ids = collect_script_ids(vocab, scripts)
  top_ids = collect_top_lang_ids(tokenizer, keep_top_tokens, keep_top_words)
  kept = sorted((used | always | script_ids | top_ids) & set(range(old_size)))
  old2new = {old: new for new, old in enumerate(kept)}

  if verbose:
    print(f"vocab: {old_size} -> {len(kept)} kept "
          f"({len(used)} used in corpus, {len(always)} specials/bytes, "
          f"{len(script_ids)} script-block [{','.join(scripts) or 'none'}], "
          f"{len(top_ids)} lang-top [{keep_top_tokens or 'none'}])")

  emb = mdl.get_input_embeddings()
  index = torch.tensor(kept)
  pad = emb.padding_idx
  new_emb = torch.nn.Embedding(
      len(kept), emb.embedding_dim,
      padding_idx=old2new[pad] if pad is not None and pad in old2new else None)
  with torch.no_grad():
    new_emb.weight.copy_(emb.weight.data[index])
  mdl.set_input_embeddings(new_emb)
  mdl.config.vocab_size = len(kept)
  remap_config_ids(mdl.config, old2new)

  new_tokenizer = build_pruned_tokenizer(tokenizer, kept, old2new)

  total = sum(p.numel() for p in mdl.parameters())
  if verbose:
    print(f"pruned model params: {total/1e6:.1f}M  (~{total/1e6:.0f}MB int8)")

  mdl.save_pretrained(out)
  new_tokenizer.save_pretrained(out)
  if verbose:
    print(f"wrote pruned model + tokenizer -> {out}")

  # The vocabulary digest is the thing worth comparing: it is the part of the
  # base model the data chooses, and it is what silently drifts when a corpus
  # file, a library version or an argument changes.
  pieces = [vocab[i][0] for i in kept]
  fingerprint = {
      "base_model": model,
      "base_revision": revision or _resolve_revision(model),
      "tokenizer_source": tok_src,
      "tokenizer_revision": (tokenizer_revision or _resolve_revision(tok_src)
                             if tok_src != model else None),
      "base_vocab": old_size,
      "corpus": [{"path": c, "sha256": _file_digest(c),
                  "lines": sum(1 for _ in open(c, encoding="utf-8", errors="replace"))}
                 for c in corpus],
      "min_count": min_count,
      "keep_scripts": keep_scripts or "",
      "keep_top_tokens": keep_top_tokens or "",
      "keep_top_words_file": ({"path": keep_top_words,
                               "sha256": _file_digest(keep_top_words)}
                              if keep_top_words else None),
      "kept": len(kept),
      "used_in_corpus": len(used),
      "specials_and_bytes": len(always),
      "script_block": len(script_ids),
      "lang_top": len(top_ids),
      "vocab_sha256": hashlib.sha256("\x00".join(pieces).encode()).hexdigest(),
      "params": total,
      "versions": {name: _pkg_version(name) for name in
                   ("transformers", "tokenizers", "torch", "wordfreq")},
  }
  with open(os.path.join(out, "prune_fingerprint.json"), "w", encoding="utf-8") as fh:
    json.dump(fingerprint, fh, indent=2, sort_keys=True)
  return fingerprint


def main():
  ap = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--model", required=True, help="Base model name or path to prune.")
  ap.add_argument("--corpus", required=True, nargs="+",
                  help="Dataset file(s) whose tokens to keep (pass train+val+test).")
  ap.add_argument("--out", required=True, help="Directory to write the pruned model + tokenizer.")
  ap.add_argument("--min-count", type=int, default=1,
                  help="Keep tokens occurring at least this many times (default 1 = all seen).")
  ap.add_argument("--keep-scripts", default="",
                  help="Comma list of Unicode scripts to fully retain regardless of corpus "
                       "(cjk,hangul,devanagari,arabic,cyrillic,malayalam) -- gives complete "
                       "coverage + pretrained embeddings for those scripts.")
  ap.add_argument("--keep-top-tokens", default="",
                  help="Fold in the subword tokens of each language's top-N frequent words "
                       "(via wordfreq), e.g. 'en:8000,de:8000'. Keeps common language subwords "
                       "even if absent/rare in the corpus -> better generalization to unseen "
                       "forms and realistic OOV only on genuinely rare tokens.")
  ap.add_argument("--keep-top-words", default=None,
                  help="Read --keep-top-tokens' word lists from this frozen "
                       "JSON (see --dump-top-words) instead of calling "
                       "wordfreq. Lets the prune run where wordfreq is not "
                       "installed, and pins which word list was used.")
  ap.add_argument("--dump-top-words", default=None, metavar="PATH",
                  help="Write --keep-top-tokens' word lists to PATH and exit.")
  ap.add_argument("--tokenizer", default=None,
                  help="Take the vocabulary from this model/dir instead of "
                       "--model, for checkpoints whose own tokenizer cannot be "
                       "converted here. Must index the same embedding table.")
  ap.add_argument("--tokenizer-revision", default=None,
                  help="Pin --tokenizer to a hub revision.")
  ap.add_argument("--revision", default=None,
                  help="Pin the source model to a hub revision (commit sha or tag). "
                       "Recorded in the fingerprint either way.")
  args = ap.parse_args()

  if args.dump_top_words:
    dump_top_words(args.keep_top_tokens, args.dump_top_words)
    return

  prune(model=args.model, corpus=args.corpus, out=args.out,
        min_count=args.min_count, keep_scripts=args.keep_scripts,
        keep_top_tokens=args.keep_top_tokens, revision=args.revision,
        tokenizer=args.tokenizer, tokenizer_revision=args.tokenizer_revision,
        keep_top_words=args.keep_top_words)


if __name__ == "__main__":
  main()
