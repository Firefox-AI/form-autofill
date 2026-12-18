"""Generate a self-contained HTML report from probe_report.json.

Scope: 4 models x 6 languages (en/de/fr/es/pl/ja) on synthetic single-field
probes. Two measures are reported SIDE BY SIDE on purpose:

  distractor %  -- "Pet Name"/"Numer zamowienia"/"商品名" must come back `other`
  real-field %  -- "First Name"/"Kod pocztowy"/"郵便番号" must come back right

Reading distractor % alone is misleading: a model that cannot read a language
answers `other` to everything and scores 100% on its distractors while failing
its real fields (English v0.3.6 on Japanese: 100% distractor / 18.2% real). The
report therefore always shows the pair.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "probe_report.json"), encoding="utf-8"))

LANG_NAMES = {"en": "English", "de": "German", "fr": "French",
              "es": "Spanish", "pl": "Polish", "ja": "Japanese"}
# Fixed entity colors, assigned in this order and never cycled. Validated with
# scripts/validate_palette.js: light + dark both PASS (light carries a contrast
# WARN -> relief supplied by visible bar labels AND the table views below).
ORDER = ["worldja2", "tlt5d", "fzlng", "p6vn4"]
data["order"] = [r for r in ORDER if any(m["rid"] == r for m in data["models"])]
data["langNames"] = LANG_NAMES

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Distractor robustness across six languages — Firefox autofill models</title>
<style>
:root{
  color-scheme:light;
  --surface-1:#ffffff; --page:#f7f7f5;
  --text-primary:#191919; --text-secondary:#666666; --muted:#8c8c8c;
  --grid:#e6e6e3; --baseline:#c9c9c4; --border:rgba(25,25,25,0.11);
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --s4:#f2a600;
  --ok:#008a17; --bad:#ec4647;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --surface-1:#191919; --page:#0f0f0f;
    --text-primary:#efefef; --text-secondary:#9c9c9c; --muted:#808080;
    --grid:#2b2b2b; --baseline:#3a3a3a; --border:rgba(255,255,255,0.12);
    --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05;
    --ok:#0aac23; --bad:#eb6263;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --surface-1:#191919; --page:#0f0f0f;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --muted:#808080;
  --grid:#2b2b2b; --baseline:#3a3a3a; --border:rgba(255,255,255,0.12);
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05;
  --ok:#0aac23; --bad:#eb6263;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--page);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary)}
.viz-root{max-width:1020px;margin:0 auto;padding:30px 22px 72px}
h1{font-size:25px;line-height:1.22;margin:0 0 8px;letter-spacing:-.01em}
.sub{color:var(--text-secondary);font-size:14.5px;line-height:1.55;margin:0 0 4px;max-width:78ch}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:20px 22px;margin:18px 0}
h2{font-size:15.5px;margin:0 0 3px}
.cap{color:var(--muted);font-size:12.5px;margin:0 0 16px;line-height:1.5;max-width:82ch}
.topbar{display:flex;justify-content:space-between;align-items:flex-start;gap:16px}
.toggle{flex:none;font:inherit;font-size:12.5px;color:var(--text-secondary);background:var(--surface-1);
  border:1px solid var(--border);border-radius:8px;padding:6px 11px;cursor:pointer}
.hero{display:flex;gap:26px;flex-wrap:wrap}
.hstat{flex:1;min-width:190px}
.hnum{font-size:37px;font-weight:650;letter-spacing:-.015em;line-height:1;font-variant-numeric:tabular-nums}
.hsm{font-size:20px;color:var(--muted);font-weight:500}
.hlbl{color:var(--text-secondary);font-size:13.5px;margin-top:8px;line-height:1.5}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:2px 0 14px;font-size:12.5px;color:var(--text-secondary)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.swatch{width:11px;height:11px;border-radius:3px;display:inline-block;flex:none}
/* Bars are absolutely positioned from the baseline, NOT flex children.
   As flex items they inherited flex-shrink:1 and the value label squeezed them,
   so every value above ~92% rendered at an identical clamped height. Keeping the
   fill, the label and the gridlines in ONE coordinate system (the chart box, no
   padding) also makes the gridlines line up with the bar tops. */
.chart{display:flex;gap:16px;align-items:flex-end;height:230px;padding:0;
  border-bottom:1px solid var(--baseline);position:relative;margin:24px 0 0 26px}
.gridline{position:absolute;left:0;right:0;border-top:1px solid var(--grid);z-index:0}
.gridlbl{position:absolute;left:-26px;transform:translateY(-50%);font-size:10.5px;color:var(--muted);
  font-variant-numeric:tabular-nums;width:22px;text-align:right}
.group{flex:1;display:flex;gap:2px;align-items:flex-end;justify-content:center;height:100%;z-index:1}
.bar{flex:1;max-width:30px;height:100%;position:relative;cursor:default}
.barfill{position:absolute;left:0;right:0;bottom:0;border-radius:4px 4px 0 0}
.bar:hover .barfill{filter:brightness(1.1)}
.barval{position:absolute;left:-4px;right:-4px;text-align:center;margin-bottom:3px;
  font-size:10px;color:var(--text-secondary);font-variant-numeric:tabular-nums}
.xlabels{display:flex;gap:16px;margin:9px 0 0 26px}
.xlabels>div{flex:1;text-align:center;font-size:12.5px;font-weight:600}
.xsub{display:block;font-weight:400;color:var(--muted);font-size:11px;margin-top:2px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.hero-row td{background:color-mix(in srgb, var(--s1) 7%, transparent)}
.langtag{display:inline-block;font-size:10px;color:var(--muted);border:1px solid var(--border);
  border-radius:4px;padding:1px 5px;margin-left:6px;vertical-align:1px}
.dot{width:9px;height:9px;border-radius:3px;display:inline-block;margin-right:7px;vertical-align:0px}
.mark{font-weight:700}
.ok{color:var(--ok)} .no{color:var(--bad)}
.pred{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:var(--text-secondary)}
#filters{display:flex;gap:7px;flex-wrap:wrap;margin:0 0 14px}
#filters button{font:inherit;font-size:12.5px;padding:5px 11px;border-radius:7px;cursor:pointer;
  border:1px solid var(--border);background:var(--surface-1);color:var(--text-secondary)}
#filters button[aria-pressed="true"]{background:var(--s1);border-color:var(--s1);color:#fff}
.note{border-left:3px solid var(--s2);padding:2px 0 2px 14px;margin:14px 0 0;
  color:var(--text-secondary);font-size:13.5px;line-height:1.55}
.note b{color:var(--text-primary)}
.foot{color:var(--muted);font-size:12px;line-height:1.6;margin:22px 0 0;max-width:86ch}
#tip{position:fixed;pointer-events:none;opacity:0;transition:opacity .1s;background:var(--surface-1);
  color:var(--text-primary);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12.5px;
  box-shadow:0 4px 14px rgba(0,0,0,.14);z-index:9;max-width:260px;line-height:1.45}
</style>
</head>
<body>
<div class="viz-root">
  <div class="topbar">
    <div>
      <h1>Distractor robustness across six languages</h1>
      <p class="sub">Does the model keep its hands off fields that merely <em>look</em> fillable —
      “Pet Name”, “Numer zamówienia”, “商品名” — while still filling the real ones correctly?
      Four Firefox autofill models, 154 synthetic single-field probes.</p>
    </div>
    <button class="toggle" id="themeBtn">Theme</button>
  </div>

  <div class="card">
    <div class="hero" id="hero"></div>
    <p class="note" id="heroNote"></p>
  </div>

  <div class="card">
    <h2>Distractor fields — correct answer is <code>other</code></h2>
    <p class="cap">Higher is better, but read this chart together with the next one:
    refusing an entire language also scores 100% here. Bars are % correct.</p>
    <div class="legend" id="legend"></div>
    <div class="chart" id="chartD"></div>
    <div class="xlabels" id="xlabD"></div>
  </div>

  <div class="card">
    <h2>Real fields — correct answer is a specific autofill type</h2>
    <p class="cap">Same models, same languages, same colors. This is the axis that exposes a model
    that is “robust” only because it does not understand the language. Bars are % correct.</p>
    <div class="chart" id="chartR"></div>
    <div class="xlabels" id="xlabR"></div>
  </div>

  <div class="card">
    <h2>Both measures, every model and language</h2>
    <p class="cap">distractor % / real % — the pair that matters. Shaded row is the shipping model.</p>
    <div style="overflow-x:auto"><table id="matrix"><thead></thead><tbody></tbody></table></div>
    <p class="note" id="furigana"></p>
  </div>

  <div class="card">
    <h2>Every probe</h2>
    <p class="cap">Top-1 prediction per model. ✓ = matches the expected type.</p>
    <div id="filters"></div>
    <div style="overflow-x:auto"><table id="detail"><thead></thead><tbody></tbody></table></div>
  </div>

  <p class="foot" id="foot"></p>
</div>
<div id="tip"></div>
<script>
const DATA = /*__DATA__*/;
const byRid = Object.fromEntries(DATA.models.map(m => [m.rid, m]));
const ORDER = DATA.order, LANGS = DATA.langs, LN = DATA.langNames;
const SERIES = ORDER.map((rid, i) => ({rid, m: byRid[rid], css: `var(--s${i+1})`}));
const pct = x => x == null ? "–" : (Math.round(x * 10) / 10) + "%";
const tip = document.getElementById('tip');
function hover(el, html){
  el.onmousemove = e => { tip.style.opacity = 1;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - 272) + 'px';
    tip.style.top  = Math.min(e.clientY + 16, innerHeight - 90) + 'px';
    tip.innerHTML = html; };
  el.onmouseleave = () => tip.style.opacity = 0;
}
const macro = (m, cat) => {
  let c = 0, n = 0;
  LANGS.forEach(l => { c += m.agg[`${l}_${cat}`].correct; n += m.agg[`${l}_${cat}`].n; });
  return {correct: c, n, pct: n ? 100 * c / n : null};
};

/* ---------- hero ---------- */
const hero = document.getElementById('hero');
const ship = byRid[ORDER[0]], prev = byRid['tlt5d'];
const shipR = macro(ship, 'real'), prevR = macro(prev, 'real');
const shipD = macro(ship, 'distractor'), prevD = macro(prev, 'distractor');
[[`${pct(shipR.pct)}`, `<span class="hsm">vs ${pct(prevR.pct)}</span>`,
  `<b>${ship.name}</b> real-field accuracy across all six languages, against ${prev.name}. Best of the four.`],
 [`${pct(shipD.pct)}`, `<span class="hsm">vs ${pct(prevD.pct)}</span>`,
  `Distractor accuracy over the same six languages — also up on the model it replaces.`],
 [`${pct(byRid['p6vn4'].agg.ja_distractor.pct)}`, `<span class="hsm">/ ${pct(byRid['p6vn4'].agg.ja_real.pct)}</span>`,
  `English v0.3.6 on Japanese: a near-perfect distractor score next to a collapsed real-field score. Refusal, not robustness.`]
].forEach(([a, b, lbl], i) => {
  const d = document.createElement('div'); d.className = 'hstat';
  // Text wears text tokens, never a series color (the yellow slot is 2.05:1 on
  // the light surface). Identity, where it matters, comes from the swatch.
  d.innerHTML = `<div class="hnum">${a} ${b}</div><div class="hlbl">${lbl}</div>`;
  hero.appendChild(d);
});
document.getElementById('heroNote').innerHTML =
  `<b>Read the two measures together.</b> Distractor accuracy on its own rewards a model for not ` +
  `understanding a language: answering <code>other</code> to every Japanese field scores 100% on Japanese ` +
  `distractors and 18.2% on Japanese real fields. The shipping worldwide model is the only one of the four ` +
  `that is at or near the top on <em>both</em> axes in every language.`;

/* ---------- legend ---------- */
const legend = document.getElementById('legend');
SERIES.forEach(s => {
  const el = document.createElement('span');
  el.innerHTML = `<i class="swatch" style="background:${s.css}"></i>${s.m.name}`;
  legend.appendChild(el);
});

/* ---------- grouped bars ---------- */
function drawChart(elId, xId, cat){
  const chart = document.getElementById(elId), xl = document.getElementById(xId);
  [0,25,50,75,100].forEach(v => {
    const y = 100 - v;
    const gl = document.createElement('div'); gl.className = 'gridline'; gl.style.top = y + '%';
    const lb = document.createElement('div'); lb.className = 'gridlbl'; lb.style.top = y + '%'; lb.textContent = v;
    chart.append(gl, lb);
  });
  LANGS.forEach(lang => {
    const g = document.createElement('div'); g.className = 'group';
    SERIES.forEach(s => {
      const o = s.m.agg[`${lang}_${cat}`];
      const b = document.createElement('div'); b.className = 'bar';
      const v = document.createElement('div'); v.className = 'barval';
      v.textContent = o.pct == null ? '' : Math.round(o.pct);
      v.style.bottom = (o.pct || 0) + '%';
      const f = document.createElement('div'); f.className = 'barfill';
      f.style.height = (o.pct || 0) + '%'; f.style.background = s.css;
      b.append(v, f);
      hover(b, `<b>${s.m.name}</b><br>${LN[lang]} ${cat === 'real' ? 'real fields' : 'distractors'}: ` +
               `${o.correct}/${o.n} (${pct(o.pct)})`);
      g.appendChild(b);
    });
    chart.appendChild(g);
    const x = document.createElement('div');
    x.innerHTML = `${LN[lang]}<span class="xsub">n=${SERIES[0].m.agg[`${lang}_${cat}`].n}</span>`;
    xl.appendChild(x);
  });
}
drawChart('chartD', 'xlabD', 'distractor');
drawChart('chartR', 'xlabR', 'real');

/* ---------- matrix ---------- */
const mh = document.querySelector('#matrix thead'), mb = document.querySelector('#matrix tbody');
mh.innerHTML = `<tr><th>Model</th>` + LANGS.map(l => `<th class="num">${LN[l]}</th>`).join('') +
               `<th class="num">All</th></tr>`;
SERIES.forEach((s, i) => {
  const tr = document.createElement('tr');
  if (i === 0) tr.className = 'hero-row';
  const cells = LANGS.map(l => {
    const d = s.m.agg[`${l}_distractor`], r = s.m.agg[`${l}_real`];
    const weak = (r.pct != null && r.pct < 50) ? ' style="color:var(--bad);font-weight:600"' : '';
    return `<td class="num">${pct(d.pct)} <span style="color:var(--muted)">/</span> <span${weak}>${pct(r.pct)}</span></td>`;
  }).join('');
  const D = macro(s.m, 'distractor'), R = macro(s.m, 'real');
  tr.innerHTML = `<td><i class="dot" style="background:${s.css}"></i>${s.m.name}` +
    `<span class="langtag">${s.m.kind}</span></td>` + cells +
    `<td class="num"><b>${pct(D.pct)}</b> <span style="color:var(--muted)">/</span> <b>${pct(R.pct)}</b></td>`;
  mb.appendChild(tr);
});
const fg = SERIES.map(s => `${s.m.name} ${s.m.agg.ja_furigana.correct}/${s.m.agg.ja_furigana.n}`).join(' · ');
document.getElementById('furigana').innerHTML =
  `<b>Furigana is scored separately</b> (not in the Japanese distractor column). The worldwide model is ` +
  `<em>trained</em> to answer <code>other</code> for furigana — Firefox has no slot for a name reading — but ` +
  `that is an objective, not a guarantee, and it does not hold reliably: ${fg}. ` +
  `<code>フリガナ</code> is suppressed; <code>お名前（カナ）</code> is still read as a name by three of the four models.`;

/* ---------- detail ---------- */
const dh = document.querySelector('#detail thead'), dtb = document.querySelector('#detail tbody');
dh.innerHTML = `<tr><th>Probe</th><th>Expected</th>` +
  SERIES.map(s => `<th><i class="dot" style="background:${s.css}"></i>${s.m.name}</th>`).join('') + `</tr>`;
const FILTERS = [{k: 'dist', t: 'All distractors'}, {k: 'real', t: 'All real fields'}]
  .concat(LANGS.map(l => ({k: 'L' + l, t: LN[l]})))
  .concat([{k: 'furigana', t: 'Furigana'}, {k: 'all', t: 'Everything'}]);
const fbox = document.getElementById('filters');
function match(pr, f){
  if (f === 'all') return true;
  if (f === 'dist') return pr.category === 'distractor';
  if (f === 'real') return pr.category === 'real';
  if (f === 'furigana') return pr.category === 'furigana';
  return pr.lang === f.slice(1);
}
function render(f){
  dtb.innerHTML = '';
  DATA.probes.forEach((pr, idx) => {
    if (!match(pr, f)) return;
    const tr = document.createElement('tr');
    const cells = SERIES.map(s => {
      const p = s.m.preds[idx];
      return `<td><span class="mark ${p.correct ? 'ok' : 'no'}">${p.correct ? '✓' : '✗'}</span> ` +
             `<span class="pred">${p.top1}</span></td>`;
    }).join('');
    tr.innerHTML = `<td>${pr.label}<span class="langtag">${pr.lang.toUpperCase()}</span></td>` +
                   `<td class="pred">${pr.expect}</td>` + cells;
    dtb.appendChild(tr);
  });
}
FILTERS.forEach((f, i) => {
  const b = document.createElement('button');
  b.textContent = f.t; b.dataset.f = f.k; b.setAttribute('aria-pressed', i === 0);
  b.onclick = () => { [...fbox.children].forEach(x => x.setAttribute('aria-pressed', x === b)); render(f.k); };
  fbox.appendChild(b);
});
render('dist');

/* ---------- footer ---------- */
const nd = DATA.probes.filter(p => p.category === 'distractor').length;
const nr = DATA.probes.filter(p => p.category === 'real').length;
const nf = DATA.probes.filter(p => p.category === 'furigana').length;
document.getElementById('foot').innerHTML =
  `Method: ${DATA.probes.length} synthetic single-field probes (${nd} distractors, ${nr} real, ${nf} furigana) ` +
  `across ${LANGS.length} languages. Each is rendered as a minimal HTML form with matching ` +
  `<code>label</code>/<code>id</code>/<code>name</code>/<code>placeholder</code>, tokenized through the shipping ` +
  `preprocessing pipeline (including the regex hint token), and the top-1 prediction taken. ` +
  `Models: ` + SERIES.map(s => `${s.m.name} (${s.m.rid}, ${s.m.kind})`).join(', ') + `. ` +
  `Single-field probes are a deliberately hard, context-free case — a real form gives the classifier ` +
  `neighbouring fields — so absolute numbers run below in-browser form accuracy; the comparison between ` +
  `models is the point. English v0.3.6 and German v0.3.5 have no training data for most of these languages.`;

const root = document.documentElement;
document.getElementById('themeBtn').onclick = () => {
  const dark = getComputedStyle(document.body).backgroundColor === 'rgb(15, 15, 15)';
  root.setAttribute('data-theme', dark ? 'light' : 'dark');
};
</script>
</body></html>
"""

html = TEMPLATE.replace("/*__DATA__*/", json.dumps(data, ensure_ascii=False))
out = os.path.join(HERE, "distractor_report.html")
open(out, "w", encoding="utf-8").write(html)
print("wrote", out, f"({len(html):,} bytes)")
