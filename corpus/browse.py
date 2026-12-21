"""Browse the corpus: filter forms, then view them annotated with their labels.

    PYTHONPATH=. python -m corpus.browse            # http://localhost:8765
    PYTHONPATH=. python -m corpus.browse --port 9000 --no-open

Why this exists: the shards are the thing models actually train on, but nobody
can eyeball a parquet file. This serves the forms back as rendered HTML with
every fillable field outlined and its TRAINING label on hover, so you can see
what is really in there and spot labels that are wrong.

The label shown is the corpus's `label_adjusted`, NOT the HTML's
`data-moz-autofill-type`. They disagree -- on 390 CommonCrawl forms the
attribute holds a raw weak label that was never trained on, and post-hoc
corrections live only in the shard. The three states are distinct and all
three are rendered differently:

    "email"  a real class -> a row with that label
    ""       the negative class ("other" / "--NONE--") -> a row, labelled other
    null     NO ROW is emitted; the field still gives its neighbours context

Fields are aligned to the shard by re-running `fillable_fields` with the same
wrap rule `corpus.materialize` uses, so position i here is position i there.
"""
from __future__ import annotations

import argparse
import html as _html
import json
import os
import random
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data_tools"))

from ff_preprocess import fillable_fields          # noqa: E402
from corpus.parity import FT, soup_of              # noqa: E402
from corpus.materialize import rows_for            # noqa: E402

ID2LABEL = {v: k for k, v in FT.items()}

# Match recipes/world-ja2.yaml, the recipe behind the shipped v1.0.0 model.
MATERIALIZE_FLAGS = dict(hint=True, phonetic_detect=True, phonetic_other=True)


def training_labels(rec):
    """The label the model ACTUALLY trains on, per field index.

    Not simply `label_adjusted`: for the mined pools `materialize` resolves the
    class from `label_raw` and then applies the Japanese phonetic gate, so the
    two disagree. Delegating to rows_for() keeps this exact instead of
    re-implementing a fork that will drift.

    Returns a list as long as rec["fields"]; None means NO ROW is emitted.
    """
    fields = rec["fields"]
    out = [None] * len(fields)
    live = [i for i, f in enumerate(fields) if f["label_adjusted"] is not None]
    rows = list(rows_for(rec, **MATERIALIZE_FLAGS))
    if len(rows) != len(live):
        # rows_for bails when fillable_fields disagrees with the shard. Say so
        # loudly: silently showing every field as unlabelled looks like data.
        print(f"  WARN {rec['src_name']}: rows_for gave {len(rows)}, "
              f"expected {len(live)} -- labels not shown", file=sys.stderr)
        return out
    for i, line in zip(live, rows):
        try:
            out[i] = ID2LABEL[int(line.split(",", 3)[2])]
        except (ValueError, KeyError, IndexError):
            pass
    return out

SPLIT_LABEL = {"train": "train", "test": "test", "holdout": "validation"}

# ----------------------------------------------------------------- corpus ---


class Corpus:
    def __init__(self, shard_dir):
        self.tables, self.index = {}, []
        shards = sorted(f for f in os.listdir(shard_dir) if f.endswith(".parquet"))
        if not shards:
            raise SystemExit(f"no shards in {shard_dir}; run: python -m corpus.fetch")
        for fn in shards:
            name = fn[:-8]
            t = pq.read_table(os.path.join(shard_dir, fn))
            self.tables[name] = t
            cols = {c: t.column(c).to_pylist() for c in
                    ("form_id", "src_name", "pool", "lang", "locale", "split_hint",
                     "label_method", "row_style", "source_domain")}
            flds = t.column("fields").to_pylist()
            for i in range(t.num_rows):
                f = flds[i]
                labels, n_null, n_neg = set(), 0, 0
                for x in f:
                    la = x["label_adjusted"]
                    if la is None:
                        n_null += 1
                    elif la == "":
                        n_neg += 1
                    else:
                        labels.add(la)
                self.index.append({
                    "shard": name, "row": i,
                    "form_id": cols["form_id"][i], "src_name": cols["src_name"][i],
                    "pool": cols["pool"][i], "lang": cols["lang"][i] or "",
                    "locale": cols["locale"][i] or "",
                    "split": cols["split_hint"][i],
                    "method": cols["label_method"][i] or "",
                    "row_style": cols["row_style"][i],
                    "domain": cols["source_domain"][i] or "",
                    "n": len(f), "n_null": n_null, "n_neg": n_neg,
                    "labels": sorted(labels),
                })
        self.index.sort(key=lambda r: (r["pool"], r["src_name"]))

    def record(self, form_id):
        for r in self.index:
            if r["form_id"] == form_id:
                t = self.tables[r["shard"]]
                # the full row: rows_for() needs row_style and src_name as well
                return r, {c: t.column(c)[r["row"]].as_py() for c in t.schema.names}
        return None, None

    def facets(self):
        def tally(key):
            d = {}
            for r in self.index:
                d[r[key]] = d.get(r[key], 0) + 1
            return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
        lab = {}
        for r in self.index:
            for l in r["labels"]:
                lab[l] = lab.get(l, 0) + 1
        return {
            "split": [{"v": k, "n": v, "label": SPLIT_LABEL.get(k, k)} for k, v in tally("split")],
            "pool": [{"v": k, "n": v} for k, v in tally("pool")],
            "lang": [{"v": k, "n": v} for k, v in tally("lang") if k],
            "method": [{"v": k, "n": v} for k, v in tally("method") if k],
            "label": [{"v": k, "n": v} for k, v in
                      sorted(lab.items(), key=lambda kv: (-kv[1], kv[0]))],
            "maxn": max((r["n"] for r in self.index), default=0),
            "total": len(self.index),
        }

    def search(self, q):
        rows = self.index
        for key in ("split", "pool", "lang", "method"):
            v = q.get(key, [""])[0]
            if v:
                rows = [r for r in rows if r[key] == v]
        lab = q.get("label", [""])[0]
        if lab:
            rows = ([r for r in rows if r["n_null"]] if lab == "__null__" else
                    [r for r in rows if lab in r["labels"]])
        txt = q.get("q", [""])[0].strip().lower()
        if txt:
            rows = [r for r in rows if txt in r["src_name"].lower()
                    or txt in r["domain"].lower() or txt in r["form_id"].lower()]
        if q.get("sort", [""])[0] == "random":
            rows = list(rows)
            random.Random(int(q.get("seed", ["0"])[0])).shuffle(rows)
        return rows

    @staticmethod
    def apply_n(rows, q):
        lo = int(q.get("nmin", ["0"])[0] or 0)
        hi = int(q.get("nmax", ["0"])[0] or 0)
        if lo:
            rows = [r for r in rows if r["n"] >= lo]
        if hi:
            rows = [r for r in rows if r["n"] <= hi]
        return rows

    @staticmethod
    def hist(rows, cap=40):
        """Counts by field count, everything >= cap folded into the last bin."""
        h = [0] * (cap + 1)
        for r in rows:
            h[min(r["n"], cap)] += 1
        return h


# ------------------------------------------------------------- annotation ---

FORM_CSS = """
* { box-sizing: border-box; }
body { font: 14px system-ui, -apple-system, sans-serif; margin: 18px; color: #111;
  background: #fff; }
form, fieldset { max-width: 860px; }
fieldset { border: 1px solid #eee; margin: 10px 0; padding: 10px 12px; }
label { display: block; margin: 10px 0 2px; font-weight: 600; color: #333; }
span, td, th, p, li, div { color: #222; }
input, select, textarea { display: inline-block; min-width: 230px; max-width: 100%;
  padding: 4px 6px; margin: 2px 0; border: 1px solid #bbb; border-radius: 4px;
  font: inherit; background: #fff; }
button { margin: 6px 0; padding: 4px 10px; }
h1, h2, h3, h4 { font-size: 15px; margin: 12px 0 4px; }
img { max-width: 120px; height: auto; }

.af { position: relative; display: inline-block; max-width: 100%; }
.af > input, .af > select, .af > textarea { outline: 2px solid var(--c);
  outline-offset: 1px; }
.af::before { content: attr(data-i); position: absolute; left: -7px; top: -8px;
  z-index: 9; background: var(--c); color: #fff; font: 700 10px/1.5 system-ui;
  min-width: 16px; height: 16px; padding: 0 3px; border-radius: 8px;
  text-align: center; }
.af::after { content: attr(data-af); position: absolute; left: 0;
  top: calc(100% + 4px); z-index: 20; background: #111827; color: #fff;
  font: 500 11px/1.55 ui-monospace, Menlo, monospace; padding: 6px 9px;
  border-radius: 6px; white-space: pre; opacity: 0; pointer-events: none;
  transition: opacity .08s; box-shadow: 0 4px 14px rgba(0,0,0,.25); }
.af:hover::after { opacity: 1; }
.af:hover { z-index: 50; }
.af-cls  { --c: #2563eb; }   /* a real class            */
.af-neg  { --c: #9ca3af; }   /* "" -> negative row      */
.af-null { --c: #d97706; }   /* null -> no row emitted  */
.flash { animation: fl 1.4s ease; }
@keyframes fl { 25% { box-shadow: 0 0 0 10px rgba(37,99,235,.35); } }
"""

STRIP = ("script", "style", "noscript", "iframe", "svg", "object", "embed", "link", "meta")


def annotate(form_html: str, fields: list, row_style: str,
             train: list | None = None) -> tuple[str, list]:
    """Render the form with each fillable field outlined and labelled.

    Alignment matters: `corpus.materialize` wraps ONLY mined_jsonl, and the
    wrapper changes findNearbyText's walk. Use the same rule so the element at
    position i is the field at position i in the shard.
    """
    soup = soup_of(form_html, wrap=(row_style == "mined_jsonl"))
    for t in soup.find_all(STRIP):
        t.decompose()
    # Reveal CSS-hidden fields; drop pure-noise hidden inputs.
    for el in soup.find_all("input"):
        if (el.get("type") or "text").lower() == "hidden":
            el.decompose()
    for el in soup.find_all(True):
        for a in ("style", "hidden"):
            if el.has_attr(a):
                del el[a]
        if el.get("aria-hidden") == "true":
            del el["aria-hidden"]

    els = fillable_fields(soup)
    detail = []
    for i, el in enumerate(els):
        f = fields[i] if i < len(fields) else None
        la = f["label_adjusted"] if f else None
        tl = train[i] if (train and i < len(train)) else None
        if la is None:
            cls, shown = "af-null", "null — NO ROW emitted"
        elif tl in (None, "other", ""):
            cls, shown = "af-neg", "other — negative row"
        else:
            cls, shown = "af-cls", tl
        raw = (f or {}).get("label_raw") or ""
        # Surface the disagreement rather than hiding it: for mined pools the
        # trained class comes from label_raw + the phonetic gate, so a shard
        # whose label_adjusted says something else is exactly what you are here
        # to find.
        adj_note = ""
        if la not in (None, "") and tl is not None and la != tl:
            adj_note = f"\nshard  {la}   <-- differs from trained label"
        tip = (f"#{i}  {shown}{adj_note}\n"
               f"raw   {raw or '—'}\n"
               f"name  {(f or {}).get('name') or el.get('name') or '—'}\n"
               f"id    {(f or {}).get('id') or el.get('id') or '—'}\n"
               f"type  {(f or {}).get('type') or el.get('type') or el.name}")
        w = soup.new_tag("span")
        w["class"] = ["af", cls]
        w["data-af"] = tip
        w["data-i"] = str(i)
        w["id"] = f"af{i}"
        el.wrap(w)
        detail.append({"i": i, "label": tl, "adjusted": la, "differs":
                       bool(adj_note), "shown": shown, "raw": raw, "cls": cls,
                       "name": (f or {}).get("name") or "",
                       "id": (f or {}).get("id") or "",
                       "type": (f or {}).get("type") or el.name})
    body = soup.body or soup
    inner = body.decode_contents() if soup.body else str(soup)
    page = ("<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>{FORM_CSS}</style></head><body>{inner}"
            "<script>addEventListener('message',e=>{"
            "const n=document.getElementById('af'+e.data.i);if(!n)return;"
            "n.scrollIntoView({block:'center',behavior:'smooth'});"
            "n.classList.remove('flash');void n.offsetWidth;n.classList.add('flash');"
            "});</script></body></html>")
    return page, detail


# -------------------------------------------------------------------- page ---

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Corpus browser — form-autofill</title>
<style>
 *{box-sizing:border-box} html,body{height:100%;margin:0}
 body{font:14px system-ui,-apple-system,sans-serif;color:#111;display:flex;
   background:#fff}
 a{color:inherit}
 #side{width:390px;min-width:330px;border-right:1px solid #e4e4e7;display:flex;
   flex-direction:column;height:100vh}
 #hd{padding:12px 14px 10px;border-bottom:1px solid #e4e4e7}
 #hd h1{font-size:14px;margin:0 0 2px} #hd p{margin:0;font-size:12px;color:#71717a}
 #filters{padding:10px 14px;border-bottom:1px solid #e4e4e7;display:grid;
   grid-template-columns:1fr 1fr;gap:7px}
 #filters label{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;
   color:#71717a;display:block;margin-bottom:2px}
 select,input[type=search]{width:100%;font:12.5px system-ui;padding:4px 5px;
   border:1px solid #d4d4d8;border-radius:5px;background:#fff}
 .wide{grid-column:1/-1}
 #nbox{grid-column:1/-1;border-top:1px solid #f4f4f5;padding-top:8px;margin-top:1px}
 #nhead{display:flex;align-items:baseline;gap:6px;margin-bottom:4px}
 #nhead .v{font:600 12px ui-monospace,Menlo,monospace;color:#111}
 #nhead .hint{font-size:10.5px;color:#a1a1aa;margin-left:auto}
 #hist{display:flex;align-items:flex-end;gap:1px;height:42px;margin-bottom:3px;
   cursor:crosshair;user-select:none}
 #hist .b{flex:1;min-width:2px;background:#dbeafe;border-radius:1px 1px 0 0;
   position:relative;transition:background .08s}
 #hist .b.on{background:#2563eb}
 #hist .b.zero{background:#f4f4f5}
 #hist .b:hover{background:#1d4ed8}
 #sliders{position:relative;height:16px}
 #sliders input{position:absolute;left:0;top:0;width:100%;margin:0;
   -webkit-appearance:none;appearance:none;background:none;pointer-events:none;
   height:16px}
 #sliders input::-webkit-slider-thumb{-webkit-appearance:none;pointer-events:auto;
   width:13px;height:13px;border-radius:50%;background:#2563eb;cursor:grab;
   border:2px solid #fff;box-shadow:0 0 0 1px #2563eb}
 #sliders input::-moz-range-thumb{pointer-events:auto;width:13px;height:13px;
   border-radius:50%;background:#2563eb;cursor:grab;border:2px solid #fff;
   box-shadow:0 0 0 1px #2563eb}
 #track{position:absolute;left:0;right:0;top:6px;height:3px;background:#e4e4e7;
   border-radius:2px}
 #trackin{position:absolute;top:6px;height:3px;background:#2563eb;border-radius:2px}
 #presets{display:flex;gap:4px;margin-top:6px}
 #presets button{flex:1;font:10.5px system-ui;padding:3px 0;border:1px solid #d4d4d8;
   border-radius:5px;background:#fafafa;cursor:pointer;color:#52525b}
 #presets button:hover{background:#f4f4f5;color:#111}
 #bar{padding:7px 14px;border-bottom:1px solid #e4e4e7;font-size:12px;
   color:#52525b;display:flex;gap:8px;align-items:center}
 #bar button{font:11.5px system-ui;padding:3px 8px;border:1px solid #d4d4d8;
   border-radius:5px;background:#fafafa;cursor:pointer}
 #bar button:hover{background:#f4f4f5}
 #list{flex:1;overflow:auto}
 .it{padding:7px 14px;border-bottom:1px solid #f4f4f5;cursor:pointer}
 .it:hover{background:#fafafa} .it.sel{background:#eff6ff;
   box-shadow:inset 3px 0 0 #2563eb}
 .it .nm{font:12.5px ui-monospace,Menlo,monospace;word-break:break-all}
 .it .mt{font-size:11px;color:#71717a;margin-top:2px;display:flex;gap:6px;
   flex-wrap:wrap}
 .pill{background:#f4f4f5;border-radius:9px;padding:0 6px;font-size:10.5px}
 .pill.w{background:#fef3c7;color:#92400e}
 #main{flex:1;display:flex;flex-direction:column;height:100vh;min-width:0}
 #mhd{padding:10px 16px;border-bottom:1px solid #e4e4e7;display:flex;
   justify-content:space-between;align-items:center;gap:12px}
 #mhd .t{font:13px ui-monospace,Menlo,monospace;word-break:break-all}
 #mhd .s{font-size:11.5px;color:#71717a;margin-top:3px}
 #split{flex:1;display:flex;min-height:0}
 #frame{flex:1;border:0;min-width:0}
 #fields{width:310px;min-width:260px;border-left:1px solid #e4e4e7;overflow:auto;
   font-size:12px}
 #fields h3{font-size:11px;text-transform:uppercase;letter-spacing:.05em;
   color:#71717a;margin:0;padding:9px 12px;border-bottom:1px solid #e4e4e7;
   position:sticky;top:0;background:#fff}
 .fr{padding:6px 12px;border-bottom:1px solid #f4f4f5;cursor:pointer;
   display:flex;gap:7px;align-items:baseline}
 .fr:hover{background:#fafafa}
 .fr .ix{font:700 10px/1.6 system-ui;color:#fff;border-radius:8px;min-width:17px;
   height:17px;text-align:center;padding:0 3px;flex:none}
 .af-cls .ix{background:#2563eb} .af-neg .ix{background:#9ca3af}
 .af-null .ix{background:#d97706}
 .fr .lb{font:12px ui-monospace,Menlo,monospace;word-break:break-all}
 .fr .sb{font-size:10.5px;color:#a1a1aa}
 .empty{padding:40px 20px;text-align:center;color:#a1a1aa;font-size:13px}
 .lg{display:flex;gap:10px;font-size:10.5px;color:#71717a;padding:6px 16px;
   border-top:1px solid #e4e4e7}
 .lg b{display:inline-block;width:9px;height:9px;border-radius:5px;
   margin-right:3px;vertical-align:middle}
</style></head><body>
<div id="side">
 <div id="hd"><h1>Corpus browser</h1><p id="sub">loading…</p></div>
 <div id="filters">
  <div><label>Split</label><select id="f-split"></select></div>
  <div><label>Pool</label><select id="f-pool"></select></div>
  <div><label>Language</label><select id="f-lang"></select></div>
  <div><label>Label method</label><select id="f-method"></select></div>
  <div class="wide"><label>Contains field type</label><select id="f-label"></select></div>
  <div class="wide"><label>Search name / domain</label>
    <input type="search" id="f-q" placeholder="e.g. zooplus, CC_, jp.html"></div>
  <div id="nbox">
   <div id="nhead"><label style="margin:0">Fields</label>
     <span class="v" id="nval">any</span>
     <span class="hint" id="nhint"></span></div>
   <div id="hist"></div>
   <div id="sliders"><div id="track"></div><div id="trackin"></div>
     <input type="range" id="n-lo" min="1" value="1">
     <input type="range" id="n-hi" min="1" value="1"></div>
   <div id="presets">
     <button data-lo="1" data-hi="3">small 1–3</button>
     <button data-lo="4" data-hi="7">mid 4–7</button>
     <button data-lo="8" data-hi="0">large 8+</button>
     <button data-lo="0" data-hi="0">any</button></div>
  </div>
 </div>
 <div id="bar"><span id="count">—</span>
   <span style="flex:1"></span>
   <button id="shuffle">shuffle</button><button id="reset">reset</button></div>
 <div id="list"></div>
</div>
<div id="main">
 <div id="mhd"><div><div class="t" id="m-name">Pick a form</div>
   <div class="s" id="m-meta">Filter on the left, then choose a form.</div></div></div>
 <div id="split"><iframe id="frame" sandbox="allow-scripts"></iframe>
  <div id="fields"><h3>Fields</h3><div id="frows"></div></div></div>
 <div class="lg"><span><b style="background:#2563eb"></b>trained class</span>
  <span><b style="background:#9ca3af"></b>negative (other)</span>
  <span><b style="background:#d97706"></b>null — no row</span>
  <span style="flex:1"></span><span>hover a field for details</span></div>
</div>
<script>
const $=s=>document.querySelector(s);
const F=['split','pool','lang','method','label'];
let facets=null, rows=[], sel=null, seed=0;
let CAP=40, lo=0, hi=0;          // 0 = unbounded

function nlabel(){
  if(!lo&&!hi)return 'any';
  if(lo&&hi)return lo===hi?lo+'':lo+'–'+hi;
  return lo?lo+'+':'≤'+hi;
}
function syncRange(){
  $('#nval').textContent=nlabel();
  const L=$('#n-lo'), H=$('#n-hi');
  L.value=lo||1; H.value=hi||CAP;
  const a=((L.value-1)/(CAP-1))*100, b=((H.value-1)/(CAP-1))*100;
  const t=$('#trackin'); t.style.left=a+'%'; t.style.width=Math.max(0,b-a)+'%';
  document.querySelectorAll('#hist .b').forEach(el=>{
    const n=+el.dataset.n;
    el.classList.toggle('on',(!lo||n>=lo)&&(!hi||n<=hi));
  });
}
function drawHist(h){
  const H=$('#hist'); H.innerHTML='';
  const mx=Math.max(...h.slice(1),1);
  for(let n=1;n<=CAP;n++){
    const c=h[n]||0;
    const b=document.createElement('div');
    b.className='b'+(c?'':' zero'); b.dataset.n=n;
    b.style.height=Math.max(c?2:1,Math.round((c/mx)*42))+'px';
    b.title=(n===CAP?n+'+':n)+' fields — '+c.toLocaleString()+' forms';
    b.onclick=e=>{ if(e.shiftKey){ if(n<(lo||1)){lo=n;} else {hi=n;} }
      else { lo=n; hi=n; } syncRange(); load(); };
    H.appendChild(b);
  }
  syncRange();
}

function opt(sel_, items, any){
  const e=$(sel_); e.innerHTML='';
  const a=document.createElement('option'); a.value=''; a.textContent=any; e.appendChild(a);
  for(const it of items){const o=document.createElement('option');
    o.value=it.v; o.textContent=(it.label||it.v)+'  ('+it.n.toLocaleString()+')';
    e.appendChild(o);}
}
async function boot(){
  facets=await (await fetch('/api/facets')).json();
  opt('#f-split',facets.split,'all splits');
  opt('#f-pool',facets.pool,'all pools');
  opt('#f-lang',facets.lang,'all languages');
  opt('#f-method',facets.method,'all methods');
  const lab=$('#f-label'); opt('#f-label',facets.label,'any field type');
  const n=document.createElement('option'); n.value='__null__';
  n.textContent='⚠ has a null label (no row)'; lab.insertBefore(n,lab.children[1]);
  $('#sub').textContent=facets.total.toLocaleString()+' forms across '+facets.pool.length+' pools';
  F.forEach(k=>$('#f-'+k).addEventListener('change',load));
  $('#f-q').addEventListener('input',()=>{clearTimeout(window._t);
    window._t=setTimeout(load,220);});
  CAP=Math.min(40,Math.max(5,facets.maxn||40));
  $('#n-lo').max=CAP; $('#n-hi').max=CAP;
  const L=$('#n-lo'), H=$('#n-hi');
  const onSlide=()=>{
    let a=+L.value, b=+H.value;
    if(a>b){ if(document.activeElement===L) b=a; else a=b; }
    lo=(a<=1)?0:a; hi=(b>=CAP)?0:b;
    syncRange();
  };
  L.addEventListener('input',onSlide); H.addEventListener('input',onSlide);
  L.addEventListener('change',load);  H.addEventListener('change',load);
  document.querySelectorAll('#presets button').forEach(b=>{
    b.onclick=()=>{lo=+b.dataset.lo; hi=+b.dataset.hi; syncRange(); load();};
  });
  $('#shuffle').onclick=()=>{seed=Math.floor(Math.random()*1e9);load(true);};
  $('#reset').onclick=()=>{F.forEach(k=>$('#f-'+k).value='');$('#f-q').value='';
    lo=0;hi=0;seed=0;syncRange();load();};
  load();
}
function params(rand){
  const p=new URLSearchParams();
  F.forEach(k=>{const v=$('#f-'+k).value; if(v)p.set(k,v);});
  const q=$('#f-q').value.trim(); if(q)p.set('q',q);
  if(lo)p.set('nmin',lo); if(hi)p.set('nmax',hi);
  if(rand||seed){p.set('sort','random');p.set('seed',seed);}
  return p;
}
async function load(rand){
  const p=params(rand);
  const d=await (await fetch('/api/forms?'+p)).json();
  rows=d.rows;
  drawHist(d.hist);
  $('#count').textContent=d.total.toLocaleString()+' form'+(d.total===1?'':'s')+
    (d.total>d.rows.length?' · showing '+d.rows.length:'');
  $('#nhint').textContent=(lo||hi)
    ? d.total.toLocaleString()+' of '+d.base_total.toLocaleString()
    : 'click or drag to filter';
  const L=$('#list'); L.innerHTML='';
  if(!rows.length){L.innerHTML='<div class="empty">No forms match these filters.</div>';
    return;}
  for(const r of rows){
    const el=document.createElement('div'); el.className='it';
    el.dataset.id=r.form_id;
    el.innerHTML='<div class="nm"></div><div class="mt"></div>';
    el.querySelector('.nm').textContent=r.src_name;
    const m=el.querySelector('.mt');
    const add=(t,w)=>{const s=document.createElement('span');
      s.className='pill'+(w?' w':''); s.textContent=t; m.appendChild(s);};
    add(r.pool); if(r.lang)add(r.lang); add(r.n+' fields');
    if(r.n_null)add(r.n_null+' null',true);
    el.onclick=()=>open_(r.form_id,el);
    L.appendChild(el);
  }
}
async function open_(id,el){
  document.querySelectorAll('.it.sel').forEach(n=>n.classList.remove('sel'));
  if(el)el.classList.add('sel');
  sel=id;
  const d=await (await fetch('/api/form?id='+encodeURIComponent(id))).json();
  $('#m-name').textContent=d.meta.src_name;
  const b=[]; b.push(d.meta.pool); if(d.meta.lang)b.push(d.meta.lang);
  if(d.meta.locale)b.push(d.meta.locale);
  b.push(d.meta.split_label); b.push(d.meta.method||'—');
  b.push(d.meta.n+' fields'); if(d.meta.n_null)b.push(d.meta.n_null+' null');
  if(d.meta.source_url)b.push(d.meta.source_url);
  $('#m-meta').textContent=b.join('  ·  ');
  $('#frame').src='/form?id='+encodeURIComponent(id);
  const R=$('#frows'); R.innerHTML='';
  for(const f of d.fields){
    const r=document.createElement('div'); r.className='fr '+f.cls;
    r.innerHTML='<span class="ix"></span><span><span class="lb"></span>'+
      '<span class="sb"></span></span>';
    r.querySelector('.ix').textContent=f.i;
    r.querySelector('.lb').textContent=f.shown;
    const sub=[f.name,f.id,f.type].filter(Boolean).join(' · ');
    r.querySelector('.sb').textContent=sub?' '+sub:'';
    r.onclick=()=>$('#frame').contentWindow.postMessage({i:f.i},'*');
    R.appendChild(r);
  }
}
boot();
</script></body></html>
"""


# ------------------------------------------------------------------ server ---


def make_handler(corpus):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):            # quiet
            pass

        def _send(self, body, ctype="application/json; charset=utf-8", code=200):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):                     # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/":
                    return self._send(PAGE, "text/html; charset=utf-8")
                if u.path == "/api/facets":
                    return self._send(json.dumps(corpus.facets()))
                if u.path == "/api/forms":
                    base = corpus.search(q)
                    # Histogram over everything the OTHER filters matched, so the
                    # bars show what widening the range would buy you.
                    hist = corpus.hist(base)
                    rows = corpus.apply_n(base, q)
                    cap = int(q.get("limit", ["400"])[0])
                    out = [{k: r[k] for k in
                            ("form_id", "src_name", "pool", "lang", "n", "n_null")}
                           for r in rows[:cap]]
                    return self._send(json.dumps({
                        "total": len(rows), "base_total": len(base),
                        "hist": hist, "rows": out}))
                if u.path in ("/api/form", "/form"):
                    fid = q.get("id", [""])[0]
                    meta, rec = corpus.record(fid)
                    if not meta:
                        return self._send("not found", "text/plain", 404)
                    train = training_labels(rec)
                    page, detail = annotate(rec["form_html"], rec["fields"],
                                            meta["row_style"], train)
                    if u.path == "/form":
                        return self._send(page, "text/html; charset=utf-8")
                    m = dict(meta)
                    m.pop("labels", None)
                    m["split_label"] = SPLIT_LABEL.get(meta["split"], meta["split"])
                    m["source_url"] = rec["source_url"] or ""
                    return self._send(json.dumps({"meta": m, "fields": detail}))
                return self._send("not found", "text/plain", 404)
            except BrokenPipeError:
                pass
            except Exception as e:            # noqa: BLE001
                import traceback
                traceback.print_exc()
                self._send(json.dumps({"error": f"{type(e).__name__}: {e}"}),
                           code=500)
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", default=os.path.join(HERE, "data"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)

    print(f"loading shards from {a.shards} ...")
    corpus = Corpus(a.shards)
    pools = {}
    for r in corpus.index:
        pools[r["pool"]] = pools.get(r["pool"], 0) + 1
    print(f"  {len(corpus.index):,} forms  |  " +
          "  ".join(f"{k} {v:,}" for k, v in sorted(pools.items())))

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(corpus))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"\n  {url}\n  ctrl-c to stop")
    if not a.no_open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
