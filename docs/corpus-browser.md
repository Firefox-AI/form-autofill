# Corpus browser

Browse every form in the corpus and see it rendered with the label the model
actually trains on.

```bash
PYTHONPATH=. python -m corpus.browse          # http://127.0.0.1:8765, opens a tab
PYTHONPATH=. python -m corpus.browse --port 9000 --no-open
```

Needs the shards. If `corpus/data/` is empty:

```bash
PYTHONPATH=. python -m corpus.fetch --revision v1.0.1
```

No extra dependencies — stdlib `http.server` plus the pyarrow/bs4 the pipeline
already uses. Binds loopback only.

## Filtering

Dropdowns for **split** (train / test / validation), **pool**, **language**,
**label method**, and **contains field type**, plus a free-text search over
form name and source domain.

**Field count** has its own control, because form size is the main axis of
variety and it is invisible in a flat list:

- a live histogram of the current filter set — click a bar to pin that count,
  shift-click to extend the range
- a dual slider for min/max
- presets: `small 1–3`, `mid 4–7`, `large 8+`, `any`

The histogram is computed over everything the *other* filters matched, so the
unselected bars show what widening the range would buy you. The split across
the whole corpus:

| | forms | share |
|---|---|---|
| small (1–3) | 6,759 | 21.8% |
| mid (4–7) | 14,564 | 46.9% |
| large (8+) | 9,712 | 31.3% |

and it varies a lot by pool — `non_address` is 65.4% small, `generated` is
57.1% large.

## The form view

Each fillable field is outlined and badged with its index. Hover for the raw
label, `name`, `id` and type. The right-hand list mirrors the fields; clicking
a row scrolls the iframe to that field and flashes it.

Three colours, matching the three label states:

| | meaning |
|---|---|
| blue | a real class — a training row with that label |
| grey | the negative class (`other` / `--NONE--`) — still a row |
| amber | `null` — **no row is emitted**; the field only gives its neighbours context |

3,332 forms contain at least one null field; filter to them with
**contains field type → ⚠ has a null label**.

## Why the label is not just `label_adjusted`

It would be wrong. `corpus.materialize` resolves the trained class differently
per pool: for the mined pools it comes from `label_raw` and then passes through
the Japanese phonetic gate, so a field whose `label_adjusted` says `name` can
train as `other`. The browser calls `materialize.rows_for()` directly and reads
the label back out of the emitted row, so it cannot drift from training. Where
the shard's `label_adjusted` disagrees with the trained label, the hover says so
explicitly rather than hiding it.

Field alignment uses the same wrap rule as `materialize`
(`wrap = row_style == "mined_jsonl"`), which changes `findNearbyText`'s walk —
so position *i* in the viewer is position *i* in the training file.

Verified against `training-world-ja2.txt`: 150 forms sampled across six pools,
every field label exact.
