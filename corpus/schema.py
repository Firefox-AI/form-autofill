"""The one record format. See docs/corpus-consolidation-plan.md section 3."""
from __future__ import annotations

import pyarrow as pa

FIELD = pa.struct([
    ("index",          pa.int32()),   # position among fillable_fields, the join key
    ("id",             pa.string()),
    ("name",           pa.string()),
    ("type",           pa.string()),
    ("label_raw",      pa.string()),  # pre-normalisation, e.g. "phonetic-given-name"
    # after adjusted_field_name. Three states, and the difference matters:
    #   "email" -> emit a row with that class
    #   ""      -> emit a row as the negative class ("other" / "--NONE--")
    #   null    -> NO ROW. The consensus labeller had no trusted label for this
    #              field (both signals silent, or low confidence). The field
    #              still supplies bb/aa neighbour context to its siblings.
    ("label_adjusted", pa.string()),
])

SCHEMA = pa.schema([
    ("form_id",       pa.string()),   # "<pool>/<hash>", globally unique
    ("src_name",      pa.string()),   # EXACT column-0 value in training-*.txt
    ("pool",          pa.string()),
    ("lang",          pa.string()),
    ("locale",        pa.string()),   # generated pool only
    ("source_url",    pa.string()),
    ("source_domain", pa.string()),
    ("form_html",     pa.string()),   # SANITIZED (corpus.sanitize)
    ("fields",        pa.list_(FIELD)),
    ("label_method",  pa.string()),   # constructed | consensus | llm_terra | hand
    ("label_run_id",  pa.string()),   # -> data/provenance.yaml
    ("mined_run_id",  pa.string()),
    # mined_jsonl : wrapped soup, column 1 = field name   (build_german_dataset.py)
    # html_file   : bare soup,    column 1 = label name    (build_dataset.py)
    # cc_weak     : wrapped soup, column 1 = label name    (build_weak_dataset.py)
    ("row_style",     pa.string()),
    ("split_hint",    pa.string()),   # train | test | holdout
    ("content_hash",  pa.string()),
])

# Pools whose training rows come from build_german_dataset.py (wrapped soup,
# column 1 = field name) rather than build_dataset.py (bare soup, column 1 =
# the adjusted label). This is the only behavioural fork in materialisation.
MINED_POOLS = {"mined_de", "mined_pl", "mined_ja", "mined_en", "mined_fr"}
