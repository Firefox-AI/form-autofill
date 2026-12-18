"""Canonical training-corpus layer for the Firefox autofill models.

Layer 1 (this package) holds one sanitized, provenance-stamped record per form.
Layer 2 (the training-*.txt files dotraining consumes) is derived from it and is
never the system of record. See docs/corpus-consolidation-plan.md.
"""
