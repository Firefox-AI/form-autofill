"""Assert that sanitizing a form cannot change a single training row.

This is the gate the whole plan rests on: if `sanitize_form_html` perturbs the
featurizer at all, the published corpus is not the corpus the shipped models
were trained on. It therefore checks the complete row pipeline that
build_german_dataset.py runs -- field discovery, the regex hint, and the final
mlData string -- not merely tokenization.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data_tools"))
sys.path.insert(0, os.path.join(HERE, ".."))

from bs4 import BeautifulSoup                                    # noqa: E402
from ff_preprocess import fillable_fields, tokenize_elements, hint_token  # noqa: E402
from heuristics_regexp import regex_hint                         # noqa: E402
from build_dataset import (load_field_types, adjusted_field_name,  # noqa: E402
                           DEFAULT_HINT_SUPPRESS)

from corpus.sanitize import sanitize_form_html                   # noqa: E402

FT = load_field_types(os.path.join(HERE, "..", "dotraining.py"))


def _norm(raw):
    a = adjusted_field_name(raw) if raw else ""
    return a if a and a in FT else ""


def soup_of(form_html: str, wrap: bool = True) -> BeautifulSoup:
    """`wrap` reproduces build_german_dataset.py's <html><body> wrapper, which the
    mined-JSONL path applies and the HTML-file path (build_dataset.py) does not.
    It changes findNearbyText's walk, so it is part of the contract, per pool."""
    html = f"<html><body>{form_html}</body></html>" if wrap else form_html
    return BeautifulSoup(html, "html.parser")


def featurize(form_html: str, wrap: bool = True):
    """(n_fields, regex_labels, mlData rows) for one form, the training way."""
    soup = soup_of(form_html, wrap)
    fields = fillable_fields(soup)
    regex_labels = [_norm(regex_hint(el, soup)) for el in fields]
    hints = [hint_token(r if (r and r not in DEFAULT_HINT_SUPPRESS) else "")
             for r in regex_labels]
    return len(fields), regex_labels, tokenize_elements(soup, type_marker="training",
                                                        hints=hints)


def check_form(form_html: str, wrap: bool = True, keep_text_tags: bool = False):
    """Return (ok, reason). ok=True means the sanitized form is featurized
    identically to the original."""
    try:
        a = featurize(form_html, wrap)
        b = featurize(sanitize_form_html(form_html, keep_text_tags), wrap)
    except Exception as e:                                   # noqa: BLE001
        return False, f"exception: {type(e).__name__}: {e}"
    if a[0] != b[0]:
        return False, f"field count {a[0]} -> {b[0]}"
    if a[1] != b[1]:
        i = next(i for i, (x, y) in enumerate(zip(a[1], b[1])) if x != y)
        return False, f"regex hint[{i}] {a[1][i]!r} -> {b[1][i]!r}"
    if a[2] != b[2]:
        i = next(i for i, (x, y) in enumerate(zip(a[2], b[2])) if x != y)
        return False, f"mlData[{i}] differs"
    return True, ""
