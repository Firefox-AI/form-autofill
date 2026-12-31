# dataset v4_window3

Wide ±3 neighbor window ('~<offset>' notation), NO popup tokens. train+gen+cc.
- Generator: build_dataset_ff.py, Firefox contextWindow=3 (branch select-option-range-mldata @ obj-25.6.0).
- context_format='attention'; parse at windowSize<=3. Labels 1-62 (getAdjustedFieldName).
- Split: frozen manifest seed 20260824. Test = data/testing.

training=40635 validation=4537 testing=4753  train_sources={'real': 8229, 'gen': 28274, 'cc': 8669}
