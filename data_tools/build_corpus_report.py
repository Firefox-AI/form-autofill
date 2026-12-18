"""Self-contained HTML report: what the v1.0.0 model was trained on, and how a
raw form field becomes model input.

Reads data_tools/corpus_report.json (written by corpus_report_data.py).
Single-series magnitude charts use ONE hue; the only two-series chart (fertility
vs UNK) uses categorical slots 1-2, validated via the dataviz skill's
scripts/validate_palette.js in both light and dark.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "corpus_report.json"), encoding="utf-8"))

LANG_NAMES = {"pl":"Polish","en":"English","de":"German","ja":"Japanese","es":"Spanish",
 "it":"Italian","fr":"French","nl":"Dutch","pt":"Portuguese","hu":"Hungarian","ro":"Romanian",
 "da":"Danish","tr":"Turkish","fi":"Finnish","uk":"Ukrainian","ru":"Russian","el":"Greek",
 "sv":"Swedish","nb":"Norwegian","cs":"Czech","und":"Undetermined (CC)","ca":"Catalan",
 "bg":"Bulgarian","ko":"Korean","ar":"Arabic","zh":"Chinese","vi":"Vietnamese",
 "hi":"Hindi","he":"Hebrew","gr":"Greek (locale)","nb":"Norwegian","sk":"Slovak"}
d["langNames"] = LANG_NAMES

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>v1.0.0 training corpus & tokenization — Firefox autofill</title>
<style>
:root{
  color-scheme:light;
  --surface-1:#ffffff; --page:#f7f7f5;
  --text-primary:#191919; --text-secondary:#666666; --muted:#8c8c8c;
  --grid:#e6e6e3; --baseline:#c9c9c4; --border:rgba(25,25,25,0.11);
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --dim:#c8d8ef;
  --ok:#008a17; --bad:#ec4647;
  --codebg:#f3f3f0;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --surface-1:#191919; --page:#0f0f0f;
    --text-primary:#efefef; --text-secondary:#9c9c9c; --muted:#808080;
    --grid:#2b2b2b; --baseline:#3a3a3a; --border:rgba(255,255,255,0.12);
    --s1:#338ced; --s2:#e76624; --s3:#00a888;
    --dim:#28405e; --ok:#0aac23; --bad:#eb6263; --codebg:#232323;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --surface-1:#191919; --page:#0f0f0f;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --muted:#808080;
  --grid:#2b2b2b; --baseline:#3a3a3a; --border:rgba(255,255,255,0.12);
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --dim:#28405e;
  --ok:#0aac23; --bad:#eb6263; --codebg:#232323;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--page);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary)}
.wrap{max-width:1020px;margin:0 auto;padding:30px 22px 72px}
h1{font-size:25px;line-height:1.22;margin:0 0 8px;letter-spacing:-.01em}
.sub{color:var(--text-secondary);font-size:14.5px;line-height:1.55;margin:0;max-width:80ch}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:20px 22px;margin:18px 0}
h2{font-size:15.5px;margin:0 0 3px}
.cap{color:var(--muted);font-size:12.5px;margin:0 0 16px;line-height:1.5;max-width:84ch}
.topbar{display:flex;justify-content:space-between;align-items:flex-start;gap:16px}
.toggle{flex:none;font:inherit;font-size:12.5px;color:var(--text-secondary);background:var(--surface-1);
  border:1px solid var(--border);border-radius:8px;padding:6px 11px;cursor:pointer}
.hero{display:flex;gap:26px;flex-wrap:wrap}
.hstat{flex:1;min-width:185px}
.hnum{font-size:35px;font-weight:650;letter-spacing:-.015em;line-height:1;font-variant-numeric:tabular-nums}
.hsm{font-size:19px;color:var(--muted);font-weight:500}
.hlbl{color:var(--text-secondary);font-size:13.5px;margin-top:8px;line-height:1.5}
/* horizontal bars */
.hb{display:grid;grid-template-columns:200px 1fr 92px;gap:9px 12px;align-items:center;font-size:13px}
.hb .nm{text-align:right;color:var(--text-secondary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hb .tr{background:transparent;height:19px;position:relative}
.hb .fl{height:100%;border-radius:0 4px 4px 0;background:var(--s1)}
.hb .vl{font-variant-numeric:tabular-nums;color:var(--text-secondary);font-size:12.5px}
.hb .row:hover .fl{filter:brightness(1.1)}
/* two-series grouped */
.g2{display:grid;grid-template-columns:150px 1fr 70px 1fr 66px;gap:7px 11px;align-items:center;font-size:13px}
.g2 .nm{text-align:right;color:var(--text-secondary)}
.g2 .tr{height:15px}
.g2 .fl{height:100%;border-radius:0 4px 4px 0}
.g2 .vl{font-variant-numeric:tabular-nums;color:var(--text-secondary);font-size:12.5px}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:0 0 14px;font-size:12.5px;color:var(--text-secondary)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.swatch{width:11px;height:11px;border-radius:3px;display:inline-block}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.3px}
code{background:var(--codebg);padding:1px 5px;border-radius:4px}
.note{border-left:3px solid var(--s2);padding:2px 0 2px 14px;margin:16px 0 0;
  color:var(--text-secondary);font-size:13.5px;line-height:1.55}
.note b{color:var(--text-primary)}
.pipe{display:flex;flex-direction:column;gap:10px;margin:4px 0 0}
.step{border:1px solid var(--border);border-radius:9px;padding:11px 13px;background:var(--codebg)}
.step .lbl{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin-bottom:6px}
.arrow{color:var(--muted);font-size:17px;text-align:center;line-height:1;margin:-4px 0}
.tk{display:inline-block;border:1px solid var(--border);border-radius:4px;padding:1px 6px;margin:2px 3px 2px 0;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;background:var(--surface-1)}
.tk.h{border-color:var(--s2);color:var(--s2)}
.pill{display:inline-block;font-size:10.5px;color:var(--muted);border:1px solid var(--border);
  border-radius:4px;padding:1px 6px;margin-left:6px}
.seg{display:flex;gap:2px;height:30px;margin:6px 0 10px}
.seg>div{height:100%;display:flex;align-items:center;justify-content:center;font-size:11.5px;
  color:#fff;font-variant-numeric:tabular-nums;overflow:hidden;white-space:nowrap}
.seg>div:first-child{border-radius:4px 0 0 4px}
.seg>div:last-child{border-radius:0 4px 4px 0}
.rules{margin:0;padding-left:19px;font-size:13.5px;line-height:1.65;color:var(--text-secondary)}
.rules li{margin:5px 0}
.rules b{color:var(--text-primary)}
.cmd{background:var(--codebg);border:1px solid var(--border);border-radius:8px;padding:11px 13px;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.6;
  overflow-x:auto;white-space:pre;color:var(--text-secondary);margin:12px 0 0}
.foot{color:var(--muted);font-size:12px;line-height:1.6;margin:22px 0 0;max-width:88ch}
#tip{position:fixed;pointer-events:none;opacity:0;transition:opacity .1s;background:var(--surface-1);
  color:var(--text-primary);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12.5px;
  box-shadow:0 4px 14px rgba(0,0,0,.14);z-index:9;max-width:280px;line-height:1.45}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>v1.0.0 — training corpus &amp; tokenization</h1>
      <p class="sub">What the shipping worldwide autofill model actually learned from, and what happens
      to a form field on its way into the encoder.</p>
    </div>
    <button class="toggle" id="themeBtn">Theme</button>
  </div>

  <div class="card"><div class="hero" id="hero"></div></div>

  <div class="card">
    <h2>Where the rows come from</h2>
    <p class="cap">Each row is one form field. “Forms” counts distinct source documents — k-folds group by
    form, so a form never straddles the train/test split.</p>
    <div class="hb" id="pools"></div>
  </div>

  <div class="card">
    <h2>Languages</h2>
    <p class="cap">Top 14 by row count. The weak-labeled CommonCrawl pool carries no language tag in its
    filename, so its language comes from a langdetect pass; rows it could not resolve are “Undetermined”.</p>
    <div class="hb" id="langs"></div>
    <p class="note" id="langNote"></p>
  </div>

  <div class="card">
    <h2>Label distribution</h2>
    <p class="cap">All classes with at least one training row, largest first. <code>other</code> is the
    negative class — every field the model must leave alone.</p>
    <div class="hb" id="labels"></div>
    <p class="note" id="missNote"></p>
  </div>

  <div class="card">
    <h2>How a field becomes model input</h2>
    <p class="cap">A real row from the corpus, traced end to end.</p>
    <div class="pipe" id="pipe"></div>
    <p class="note" id="featNote"></p>
  </div>

  <div class="card">
    <h2>What the regex hint costs</h2>
    <p class="cap">The heuristic’s guess is injected as a bare <code>**hint&lt;class&gt;</code> word. It is not a
    single vocabulary entry, so sentencepiece shreds it.</p>
    <div style="overflow-x:auto"><table id="hints"><thead></thead><tbody></tbody></table></div>
  </div>

  <div class="card">
    <h2>Tokenizer fertility by language</h2>
    <p class="cap">Wordpieces per field, and how often the tokenizer falls back to <code>&lt;unk&gt;</code>.
    Higher fertility means the same field costs more sequence length. Languages with at least 500 fields.</p>
    <div class="legend">
      <span><i class="swatch" style="background:var(--s1)"></i>wordpieces per field</span>
      <span><i class="swatch" style="background:var(--s2)"></i>UNK per 1,000 tokens</span>
    </div>
    <div class="g2" id="fert"></div>
    <p class="note" id="fertNote"></p>
  </div>

  <div class="card">
    <h2>How the vocabulary was chosen</h2>
    <p class="cap">The base encoder ships a 250,002-token multilingual table — about 82% of the model’s
    parameters — covering 100+ languages. <code>prune_vocab.py</code> keeps the union of four sets and
    deletes the rest, slicing the matching embedding rows.</p>
    <ol class="rules">
      <li><b>Tokens the corpus actually produces</b>, at least <code>--min-count 30</code> times. Every row is
      tokenized in all the shapes a model might see it — raw <code>bb</code>, the <code>sep</code> and
      <code>symbol</code> re-encodings, and each of the three <code>triple</code> sections — so the kept set is a
      superset of what any context format feeds the encoder. <em>This is the language-selection rule: a
      language is in the vocabulary because forms in that language are in the training data, not because
      anyone listed it.</em></li>
      <li><b>Special and byte-fallback tokens</b>, always.</li>
      <li><b>Whole Unicode scripts</b> via <code>--keep-scripts</code> — complete, corpus-independent coverage
      of e.g. CJK or Cyrillic. <b>Not used for v1.0.0.</b></li>
      <li><b>The subwords of a language’s N most frequent words</b> via <code>--keep-top-tokens</code>
      (wordfreq). This is corpus-independent: it buys generalization to words the training forms never
      contained. v1.0.0 used <code>ja:2000</code> — the Japanese fix.</li>
    </ol>
    <div class="cmd" id="cmd"></div>
    <p class="cap" style="margin:18px 0 0">Reproducing that selection on the corpus it was built from lands
    on exactly 14,596 tokens, so this split is measured rather than estimated:</p>
    <div class="seg" id="seg"></div>
    <div class="legend" id="segLegend"></div>
    <p class="note" id="buildNote"></p>
  </div>

  <div class="card">
    <h2>Which languages the vocabulary covers</h2>
    <p class="cap">Each language’s 2,000 most frequent words, tokenized with the shipped vocabulary.
    “Clean” means the word encodes with no <code>&lt;unk&gt;</code>. This is what the selection rules above
    bought, measured from the outside.</p>
    <div class="hb" id="cov"></div>
    <p class="note" id="covNote"></p>
  </div>

  <div class="card">
    <h2>What is in the 14,596-token vocabulary</h2>
    <p class="cap">Pruned from the 250,002-token multilingual MiniLM table by dropping every token the
    corpus never produces (min count 30), then adding back the top 2,000 Japanese tokens.</p>
    <div class="hb" id="scripts"></div>
  </div>

  <p class="foot" id="foot"></p>
</div>
<div id="tip"></div>
<script>
const D = /*__DATA__*/;
const LN = D.langNames;
const fmt = n => n.toLocaleString('en-US');
const tip = document.getElementById('tip');
function hover(el, html){
  el.onmousemove = e => { tip.style.opacity=1;
    tip.style.left = Math.min(e.clientX+14, innerWidth-292)+'px';
    tip.style.top  = Math.min(e.clientY+16, innerHeight-92)+'px';
    tip.innerHTML = html; };
  el.onmouseleave = () => tip.style.opacity=0;
}
function hbars(mount, items){
  const max = Math.max(...items.map(i => i.v));
  const el = document.getElementById(mount);
  items.forEach(it => {
    const nm = document.createElement('div'); nm.className='nm'; nm.textContent = it.name;
    const tr = document.createElement('div'); tr.className='tr';
    const fl = document.createElement('div'); fl.className='fl';
    fl.style.width = (100*it.v/max)+'%';
    if (it.dim) fl.style.background='var(--dim)';
    tr.appendChild(fl);
    const vl = document.createElement('div'); vl.className='vl'; vl.textContent = it.label;
    [nm,tr,vl].forEach(x => { x.classList.add('row'); el.appendChild(x); });
    hover(tr, it.tip);
  });
}

/* hero */
const M = D.meta;
const cut = (100*(1 - M.vocab/M.base_vocab)).toFixed(1);
const hintShare = (100*M.hint_tokens_total /
  D.fertility.reduce((a,f)=>a+f.fields*f.tokens_per_field,0)).toFixed(0);
[[fmt(M.rows), `<span class="hsm">fields</span>`,
  `from <b>${fmt(M.forms)}</b> distinct forms. Each row is one field plus its two neighbours.`],
 [fmt(M.vocab), `<span class="hsm">tokens</span>`,
  `vocabulary, pruned from ${fmt(M.base_vocab)} — a <b>${cut}%</b> cut. The embedding table was ~82% of the base model.`],
 [`${hintShare}%`, ``,
  `of every field’s wordpieces are spent on the <code>**hint</code> token alone, at ${M.hint_tokens_mean} pieces each.`]
].forEach(([a,b,l]) => {
  const x = document.createElement('div'); x.className='hstat';
  x.innerHTML = `<div class="hnum">${a} ${b}</div><div class="hlbl">${l}</div>`;
  document.getElementById('hero').appendChild(x);
});

/* pools */
hbars('pools', D.pools.map(p => ({
  name: p.name, v: p.rows, label: fmt(p.rows),
  tip: `<b>${p.name}</b><br>${fmt(p.rows)} fields · ${fmt(p.forms)} forms<br>` +
       `${(100*p.rows/D.meta.rows).toFixed(1)}% of the corpus`
})));

/* languages */
const TOPL = D.langs.slice(0,14);
hbars('langs', TOPL.map(l => ({
  name: (LN[l.lang] || l.lang) , v: l.rows, label: fmt(l.rows), dim: l.lang==='und',
  tip: `<b>${LN[l.lang]||l.lang}</b><br>${fmt(l.rows)} fields · ${fmt(l.forms)} forms<br>` +
       `${l.labeled_pct}% carry a fillable label (rest are the <code>other</code> negative class)`
})));
const tail = D.langs.slice(14);
document.getElementById('langNote').innerHTML =
  `<b>${D.langs.length} languages in total.</b> Beyond the top 14 there is a long tail of ` +
  `${tail.length} more (${fmt(tail.reduce((a,l)=>a+l.rows,0))} fields) — Hungarian, Romanian, Danish, ` +
  `Turkish, Finnish, Ukrainian, Greek and others, each a few hundred fields. Polish, English and German ` +
  `are deliberately balanced at ~20k fields apiece; Japanese sits at ${fmt(D.langs.find(l=>l.lang==='ja').rows)} ` +
  `after the targeted mining round.`;

/* labels */
hbars('labels', D.labels.map(l => ({
  name: l.label, v: l.rows, label: fmt(l.rows), dim: l.label==='other',
  tip: `<b>${l.label}</b><br>${fmt(l.rows)} fields · ${(100*l.rows/D.meta.rows).toFixed(2)}% of rows`
})));
document.getElementById('missNote').innerHTML =
  `<b>${M.classes_present} of ${M.classes_total} supported classes appear at all.</b> The other ` +
  `${D.missing_labels.length} have <em>zero</em> training rows, so the model can never emit them: ` +
  `<code>` + D.missing_labels.join('</code> <code>') + `</code>. Most are collapsed into a canonical ` +
  `class by the label map before training (<code>floor</code>/<code>apartment</code> → ` +
  `<code>address-line2</code>, <code>country-name</code> → <code>country</code>). ` +
  `<b>The three <code>phonetic-*</code> classes are in this list</b> — which is exactly why the model ` +
  `fills Japanese furigana fields with kanji names instead of declining them.`;

/* worked example */
const ex = D.example, pipe = document.getElementById('pipe');
function step(lbl, body){
  const s = document.createElement('div'); s.className='step';
  s.innerHTML = `<div class="lbl">${lbl}</div>${body}`; pipe.appendChild(s);
}
function arrow(t){ const a=document.createElement('div'); a.className='arrow'; a.textContent='↓ '+t; pipe.appendChild(a); }
step(`Stored row — source <code>${ex.src}</code>, label <code>${ex.label}</code>`,
     `<div class="mono" style="line-height:1.6;word-break:break-word">${ex.raw}</div>`);
arrow('split on the bb / aa neighbour prefixes');
step('Three independent sections, each encoded separately',
  ['current','previous','next'].map(k =>
    `<div style="margin:3px 0"><span class="pill">${k}</span> <span class="mono">${ex.sections[k] || '—'}</span></div>`
  ).join(''));
arrow('sentencepiece');
step('Wordpieces fed to the encoder (current section)',
  ex.tokens.current.map((t,i) => `<span class="tk${i < ex.hint_pieces ? ' h':''}">${t.replace(/</g,'&lt;')}</span>`).join(''));
document.getElementById('featNote').innerHTML =
  `<b>Highlighted pieces are the regex hint</b> — <code>${ex.hint_word}</code> alone costs ` +
  `${ex.hint_pieces} of this field’s ${ex.tokens.current.length} wordpieces. ` +
  `The other optional feature tokens in the corpus: ` +
  Object.entries(M.feature_tokens).map(([k,v]) => `<code>${k}</code> ×${fmt(v.n)}`).join(', ') +
  `. A <code>&lt;select&gt;</code> contributes a <code>first…last</code> option-range token.`;

/* hints */
document.querySelector('#hints thead').innerHTML =
  `<tr><th>Hint</th><th class="num">Fields</th><th class="num">Pieces</th><th>Tokenized as</th></tr>`;
const hb = document.querySelector('#hints tbody');
D.hints.forEach(h => {
  const tr = document.createElement('tr');
  tr.innerHTML = `<td><code>**hint${h.hint==='(none)'?'none':h.hint}</code></td>` +
    `<td class="num">${fmt(h.n)}</td>` +
    `<td class="num"${h.pieces>=6?' style="color:var(--bad);font-weight:600"':''}>${h.pieces}</td>` +
    `<td>${h.example_pieces.map(t=>`<span class="tk">${t}</span>`).join('')}</td>`;
  hb.appendChild(tr);
});

/* fertility */
const F = D.fertility.filter(f => f.fields >= 500);
const maxT = Math.max(...F.map(f=>f.tokens_per_field)), maxU = Math.max(...F.map(f=>f.unk_per_1k));
const fe = document.getElementById('fert');
F.forEach(f => {
  const nm = document.createElement('div'); nm.className='nm';
  nm.innerHTML = `${LN[f.lang]||f.lang} <span style="color:var(--muted);font-size:11px">${fmt(f.fields)}</span>`;
  const t1 = document.createElement('div'); t1.className='tr';
  t1.innerHTML = `<div class="fl" style="width:${100*f.tokens_per_field/maxT}%;background:var(--s1)"></div>`;
  const v1 = document.createElement('div'); v1.className='vl'; v1.textContent = f.tokens_per_field.toFixed(1);
  const t2 = document.createElement('div'); t2.className='tr';
  t2.innerHTML = `<div class="fl" style="width:${Math.max(100*f.unk_per_1k/maxU,0.6)}%;background:var(--s2)"></div>`;
  const v2 = document.createElement('div'); v2.className='vl'; v2.textContent = f.unk_per_1k.toFixed(2);
  [nm,t1,v1,t2,v2].forEach(x => fe.appendChild(x));
  hover(t1, `<b>${LN[f.lang]||f.lang}</b><br>${f.tokens_per_field} wordpieces per field<br>${f.tokens_per_100_chars} per 100 chars`);
  hover(t2, `<b>${LN[f.lang]||f.lang}</b><br>${f.unk_per_1k} UNK per 1,000 tokens`);
});
const ja = D.fertility.find(f=>f.lang==='ja'), en = D.fertility.find(f=>f.lang==='en');
document.getElementById('fertNote').innerHTML =
  `<b>Japanese is the tokenizer’s weak point.</b> It runs ${ja.unk_per_1k} UNK per 1,000 tokens against ` +
  `English’s ${en.unk_per_1k} — the highest of any well-represented language — even after 2,000 Japanese ` +
  `tokens were added back during pruning. Fertility itself is even across languages ` +
  `(~15–18 wordpieces per field), so no language is paying a large sequence-length penalty.`;

/* how the vocab was chosen */
const B = D.tokenizer_build;
document.getElementById('cmd').textContent =
  `python prune_vocab.py \\\n  --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \\\n` +
  `  --corpus ${B.corpus_files.join(' ')} \\\n  --min-count ${B.min_count} ` +
  `--keep-top-tokens ${B.top_spec} \\\n  --out /tmp/minilm-pruned-worldja`;
const SEGS = [
  {k:'corpus only',        v:B.only_corpus,    c:'var(--s1)'},
  {k:'corpus + ja top-2k', v:B.corpus_and_top, c:'var(--s3, #00b894)'},
  {k:'ja top-2k only',     v:B.only_top,       c:'var(--s2)'},
];
const segEl = document.getElementById('seg'), segTot = SEGS.reduce((a,x)=>a+x.v,0);
SEGS.forEach(sg => {
  const el = document.createElement('div');
  el.style.width = (100*sg.v/segTot)+'%'; el.style.background = sg.c;
  // No number inside the fill: white text on the light-mode aqua/orange runs
  // ~2.5:1. The legend below carries the values instead.
  hover(el, `<b>${sg.k}</b><br>${fmt(sg.v)} tokens · ${(100*sg.v/segTot).toFixed(1)}% of the vocabulary`);
  segEl.appendChild(el);
});
document.getElementById('segLegend').innerHTML = SEGS.map(sg =>
  `<span><i class="swatch" style="background:${sg.c}"></i>${sg.k} — ${fmt(sg.v)}</span>`).join('') +
  `<span><i class="swatch" style="background:var(--muted)"></i>specials — ${B.only_always}</span>`;
document.getElementById('buildNote').innerHTML =
  `<b>${fmt(B.base_vocab - B.kept)} tokens were deleted</b> (${(100*(B.base_vocab-B.kept)/B.base_vocab).toFixed(1)}% ` +
  `of the base table). The <code>ja:2000</code> injection is responsible for <b>${fmt(B.only_top)}</b> tokens ` +
  `the corpus alone would never have kept — ${(100*B.only_top/B.kept).toFixed(1)}% of the final vocabulary, ` +
  `and the reason Japanese accuracy moved 79% → 94%. ` +
  `<b>Note there is no byte fallback</b>: this tokenizer has ${B.byte_fallback} <code>&lt;0x..&gt;</code> ` +
  `tokens, so a character the vocabulary does not cover becomes <code>&lt;unk&gt;</code> outright rather than ` +
  `being rebuilt from bytes.`;

/* language coverage */
hbars('cov', D.lang_coverage.map(c => ({
  name: (LN[c.lang] || c.lang) + (c.in_corpus ? '' : ' ·'),
  v: c.clean_pct, label: c.clean_pct.toFixed(1) + '%',
  dim: !c.in_corpus,
  tip: `<b>${LN[c.lang]||c.lang}</b><br>${c.clean_pct}% of its top ${fmt(c.words)} words encode with no UNK` +
       `<br>${c.pieces_per_word} wordpieces per word` +
       `<br>${c.in_corpus ? 'present in the training corpus' : '<em>not in the training corpus</em>'}`
})));
const notIn = D.lang_coverage.filter(c=>!c.in_corpus).map(c=>LN[c.lang]||c.lang);
document.getElementById('covNote').innerHTML =
  `Faded bars (·) are languages with no training data at all, shown for contrast: ${notIn.join(', ')}. ` +
  `<b>The cliff is the story.</b> Latin-script European languages sit at 95–100%; Cyrillic ` +
  `(Russian, Ukrainian, Bulgarian) drops to ~72% and Greek to 88% — they survive only on whatever the ` +
  `tail of the corpus happened to contain. Below that, Arabic (12%), Korean (3.6%) and Hebrew (0.8%) are ` +
  `effectively uncovered: with no byte fallback those scripts largely become <code>&lt;unk&gt;</code>. ` +
  `Japanese scores 100% here only because <code>ja:2000</code> targeted exactly these frequent words — its ` +
  `in-corpus UNK rate is still the highest of any major language, since real form text reaches past the ` +
  `top 2,000.`;

/* vocab scripts */
hbars('scripts', D.vocab_scripts.map(s => ({
  name: s.script, v: s.n, label: fmt(s.n),
  tip: `<b>${s.script}</b><br>${fmt(s.n)} tokens · ${(100*s.n/D.meta.vocab).toFixed(1)}% of the vocabulary`
})));

document.getElementById('foot').innerHTML =
  `Source: <code>${M.train_file}</code> (${fmt(M.rows)} rows) and the tokenizer shipped in ` +
  `<code>${M.checkpoint}</code>. Fertility and UNK are measured on each field’s own “current” section only, ` +
  `excluding neighbour context. Row counts are fields, not forms: a 12-field checkout page is 12 rows. ` +
  `Generated by <code>data_tools/corpus_report_data.py</code> + <code>data_tools/build_corpus_report.py</code>.`;

const root = document.documentElement;
document.getElementById('themeBtn').onclick = () => {
  const dark = getComputedStyle(document.body).backgroundColor === 'rgb(15, 15, 15)';
  root.setAttribute('data-theme', dark ? 'light' : 'dark');
};
</script>
</body></html>
"""

html = TEMPLATE.replace("/*__DATA__*/", json.dumps(d, ensure_ascii=False))
out = os.path.join(HERE, "corpus_report.html")
open(out, "w", encoding="utf-8").write(html)
print("wrote", out, f"({len(html):,} bytes)")
