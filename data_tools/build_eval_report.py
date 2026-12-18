"""Self-contained HTML report: v1.0.0 results across every held-out slice and
every shipped model, plus the per-language tail check.

Reads data_tools/eval_matrix.json + data_tools/tail_lang_breakdown.json.
Diverging bars use the blue<->red pair with a gray midpoint; the two-series
comparison uses categorical slots 1-2. Both validated via the dataviz skill's
scripts/validate_palette.js in light and dark.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, "eval_matrix.json"), encoding="utf-8"))
T = json.load(open(os.path.join(HERE, "tail_lang_breakdown.json"), encoding="utf-8"))

# Cells that must not be read as a clean comparison, with the reason shown inline.
M["flags"] = {
  "German/EN-DE v0.3.5|DE holdout":
    "Contaminated. This holdout is domain-disjoint from training-world, but v0.3.5 trained on "
    "training-ende with domain grouping OFF, so its own training domains appear here.",
  "Worldwide v1.0.0|IN-DIST (k-fold)":
    "Vocabulary contamination. 380 tokens entered v1.0.0's vocab via this file during pruning, "
    "so it sees no OOV here that it otherwise would.",
}
LANG_NAMES = {"es":"Spanish","it":"Italian","gr":"Greece","be":"Belgium","hu":"Hungarian",
 "fr":"French","fi":"Finnish","bg":"Bulgarian","eg":"Egypt","ro":"Romanian","rs":"Serbia",
 "ru":"Russian","sk":"Slovak","dk":"Denmark","ua":"Ukraine","ae":"UAE","cz":"Czechia",
 "br":"Brazil","sa":"Saudi Arabia","tr":"Turkish","jp":"Japan","ke":"Kenya","id":"Indonesia",
 "pt":"Portuguese","se":"Sweden","ar":"Arabic","zh":"Chinese","ko":"Korean","hi":"Hindi",
 "pl":"Polish","fa":"Persian","other":"other","www":"(unparsed)"}
M["langNames"] = LANG_NAMES
DATA = {"matrix": M, "tail": T}

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>v1.0.0 results across test sets and models — Firefox autofill</title>
<style>
:root{
  color-scheme:light;
  --surface-1:#ffffff; --page:#f7f7f5;
  --text-primary:#191919; --text-secondary:#666666; --muted:#8c8c8c;
  --grid:#e6e6e3; --baseline:#c9c9c4; --border:rgba(25,25,25,0.11);
  --s1:#257de0; --s2:#f47230;
  --pos:#257de0; --neg:#dc3c3d; --mid:#efefef;
  --good:#0aac23; --crit:#dc3c3d; --warn:#fbb315;
  --codebg:#f3f3f0;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --surface-1:#191919; --page:#0f0f0f;
    --text-primary:#efefef; --text-secondary:#9c9c9c; --muted:#808080;
    --grid:#2b2b2b; --baseline:#3a3a3a; --border:rgba(255,255,255,0.12);
    --s1:#338ced; --s2:#e76624;
    --pos:#338ced; --neg:#eb6263; --mid:#383838;
    --good:#0aac23; --crit:#eb6263; --codebg:#232323;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --surface-1:#191919; --page:#0f0f0f;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --muted:#808080;
  --grid:#2b2b2b; --baseline:#3a3a3a; --border:rgba(255,255,255,0.12);
  --s1:#338ced; --s2:#e76624;
  --pos:#338ced; --neg:#eb6263; --mid:#383838;
  --good:#0aac23; --crit:#eb6263; --codebg:#232323;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--page);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary)}
.wrap{max-width:1080px;margin:0 auto;padding:30px 22px 72px}
h1{font-size:25px;line-height:1.22;margin:0 0 8px;letter-spacing:-.01em}
.sub{color:var(--text-secondary);font-size:14.5px;line-height:1.55;margin:0;max-width:80ch}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:20px 22px;margin:18px 0}
h2{font-size:15.5px;margin:0 0 3px}
.cap{color:var(--muted);font-size:12.5px;margin:0 0 16px;line-height:1.5;max-width:86ch}
.topbar{display:flex;justify-content:space-between;align-items:flex-start;gap:16px}
.toggle{flex:none;font:inherit;font-size:12.5px;color:var(--text-secondary);background:var(--surface-1);
  border:1px solid var(--border);border-radius:8px;padding:6px 11px;cursor:pointer}
.hero{display:flex;gap:26px;flex-wrap:wrap}
.hstat{flex:1;min-width:190px}
.hnum{font-size:35px;font-weight:650;letter-spacing:-.015em;line-height:1;font-variant-numeric:tabular-nums}
.hsm{font-size:19px;color:var(--muted);font-weight:500}
.hlbl{color:var(--text-secondary);font-size:13.5px;margin-top:8px;line-height:1.5}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:0 0 14px;font-size:12.5px;color:var(--text-secondary)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.swatch{width:11px;height:11px;border-radius:3px;display:inline-block}
/* Bars are absolutely positioned from the baseline, NOT flex children.
   As flex items they inherited flex-shrink:1 and the value label squeezed them,
   so every value above ~92% rendered at an identical clamped height. Keeping the
   fill, the label and the gridlines in ONE coordinate system (the chart box, no
   padding) also makes the gridlines line up with the bar tops. */
.chart{display:flex;gap:14px;align-items:flex-end;height:220px;padding:0;
  border-bottom:1px solid var(--baseline);position:relative;margin:24px 0 0 26px}
.gridline{position:absolute;left:0;right:0;border-top:1px solid var(--grid);z-index:0}
.gridlbl{position:absolute;left:-26px;transform:translateY(-50%);font-size:10.5px;color:var(--muted);
  font-variant-numeric:tabular-nums;width:22px;text-align:right}
.group{flex:1;display:flex;gap:2px;align-items:flex-end;justify-content:center;height:100%;z-index:1}
.bar{flex:1;max-width:38px;height:100%;position:relative}
.barfill{position:absolute;left:0;right:0;bottom:0;border-radius:4px 4px 0 0}
.bar:hover .barfill{filter:brightness(1.1)}
.barval{position:absolute;left:-4px;right:-4px;text-align:center;margin-bottom:3px;
  font-size:10px;color:var(--text-secondary);font-variant-numeric:tabular-nums}
.xlabels{display:flex;gap:14px;margin:9px 0 0 26px}
.xlabels>div{flex:1;text-align:center;font-size:12px;font-weight:600;line-height:1.3}
.xsub{display:block;font-weight:400;color:var(--muted);font-size:10.5px;margin-top:2px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--grid);vertical-align:top}
th{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td.best{font-weight:700}
.flagged{color:var(--warn);cursor:help;font-weight:700}
.dot{width:9px;height:9px;border-radius:3px;display:inline-block;margin-right:7px}
/* diverging */
.dv{display:grid;grid-template-columns:132px 1fr 150px;gap:5px 11px;align-items:center;font-size:12.5px}
.dv .nm{text-align:right;color:var(--text-secondary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dv .tr{position:relative;height:17px;background:linear-gradient(var(--grid),var(--grid)) no-repeat center/1px 100%}
.dv .fl{position:absolute;top:2px;height:13px;border-radius:3px}
.dv .ci{position:absolute;top:8px;height:1px;background:var(--text-secondary);opacity:.55}
.dv .vl{font-variant-numeric:tabular-nums;color:var(--text-secondary);font-size:12px;white-space:nowrap}
.tag{display:inline-block;font-size:10px;border-radius:4px;padding:1px 6px;margin-left:6px;
  border:1px solid var(--border);color:var(--muted)}
.tag.win{color:var(--good);border-color:var(--good)}
.tag.reg{color:var(--crit);border-color:var(--crit)}
.note{border-left:3px solid var(--s2);padding:2px 0 2px 14px;margin:16px 0 0;
  color:var(--text-secondary);font-size:13.5px;line-height:1.55}
.note.crit{border-left-color:var(--crit)}
.note b{color:var(--text-primary)}
code{background:var(--codebg);padding:1px 5px;border-radius:4px;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.foot{color:var(--muted);font-size:12px;line-height:1.6;margin:22px 0 0;max-width:88ch}
#tip{position:fixed;pointer-events:none;opacity:0;transition:opacity .1s;background:var(--surface-1);
  color:var(--text-primary);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font-size:12.5px;
  box-shadow:0 4px 14px rgba(0,0,0,.14);z-index:9;max-width:300px;line-height:1.45}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>v1.0.0 — results across test sets and models</h1>
      <p class="sub">Every shipped and candidate model scored on every held-out slice, with
      form-clustered confidence intervals, and a per-language check of the long tail.</p>
    </div>
    <button class="toggle" id="themeBtn">Theme</button>
  </div>

  <div class="card"><div class="hero" id="hero"></div></div>

  <div class="card">
    <h2>The headline comparison</h2>
    <p class="cap">v1.0.0 against the model it replaces, by slice. Bars are accuracy; the number under
    each pair is the gap with its 95% form-clustered interval.</p>
    <div class="legend" id="legend2"></div>
    <div class="chart" id="chartMain"></div>
    <div class="xlabels" id="xlabMain"></div>
  </div>

  <div class="card">
    <h2>All models, all slices</h2>
    <p class="cap">Accuracy, with close-accuracy and macro-F1 on hover. Bold is the best model in each row.
    An amber marker means the cell is not a clean comparison — hover it for why.</p>
    <div style="overflow-x:auto"><table id="matrix"><thead></thead><tbody></tbody></table></div>
    <p class="note" id="flagNote"></p>
  </div>

  <div class="card">
    <h2>Long tail by language — does anything regress?</h2>
    <p class="cap">v1.0.0 minus v0.3.4, per locale. Bars right of the line are improvements. Thin
    whiskers are the 95% form-clustered interval; a language only counts as a regression when the
    whole interval sits left of zero.</p>
    <div class="legend">
      <span><i class="swatch" style="background:var(--pos)"></i>v1.0.0 better</span>
      <span><i class="swatch" style="background:var(--neg)"></i>v0.3.4 better</span>
      <span>— 95% CI (form-clustered)</span>
    </div>
    <h3 style="font-size:13px;margin:16px 0 8px;color:var(--text-secondary)">TAIL-GOLD — 1,092 forms, hand-checked, no leakage</h3>
    <div class="dv" id="dvGold"></div>
    <h3 style="font-size:13px;margin:22px 0 8px;color:var(--text-secondary)">World test set — 29 locales, leaked forms removed</h3>
    <div class="dv" id="dvWorld"></div>
    <p class="note crit" id="koNote"></p>
    <p class="note" id="tailNote"></p>
  </div>

  <p class="foot" id="foot"></p>
</div>
<div id="tip"></div>
<script>
const D = /*__DATA__*/;
const M = D.matrix, T = D.tail, LN = M.langNames;
const BASE = M.base, MODELS = M.models;
const tip = document.getElementById('tip');
function hover(el, html){
  el.onmousemove = e => { tip.style.opacity=1;
    tip.style.left = Math.min(e.clientX+14, innerWidth-312)+'px';
    tip.style.top  = Math.min(e.clientY+16, innerHeight-110)+'px';
    tip.innerHTML = html; };
  el.onmouseleave = () => tip.style.opacity=0;
}
const sgn = x => (x>0?'+':'') + x.toFixed(1);

/* hero */
const g = s => M.sets.find(x => x.name === s);
const jp = g('JP holdout'), pl = g('PL held-out'), tg = g('TAIL-GOLD');
[[`+${jp.cells['Multilingual v0.3.4'].delta.toFixed(1)}pp`, '',
  `<b>Japanese</b> — the biggest move. ${jp.cells[BASE].acc.toFixed(1)}% vs ${jp.cells['Multilingual v0.3.4'].acc.toFixed(1)}% on a domain-disjoint holdout of ${jp.forms} forms.`],
 [`+${pl.cells['Multilingual v0.3.4'].delta.toFixed(1)}pp`, '',
  `<b>Polish</b> — ${pl.cells[BASE].acc.toFixed(1)}% vs ${pl.cells['Multilingual v0.3.4'].acc.toFixed(1)}% over ${pl.rows.toLocaleString()} held-out rows.`],
 [`1`, `<span class="hsm">regression</span>`,
  `one locale regresses significantly out of 36 tested — Korean on TAIL-GOLD — and it does not survive inspection. See below.`]
].forEach(([a,b,l]) => {
  const x = document.createElement('div'); x.className='hstat';
  x.innerHTML = `<div class="hnum">${a} ${b}</div><div class="hlbl">${l}</div>`;
  document.getElementById('hero').appendChild(x);
});

/* headline chart: v1.0.0 vs v0.3.4 */
const PAIR = [{label: BASE, css:'var(--s1)'}, {label:'Multilingual v0.3.4', css:'var(--s2)'}];
document.getElementById('legend2').innerHTML = PAIR.map(p =>
  `<span><i class="swatch" style="background:${p.css}"></i>${p.label}</span>`).join('');
const chart = document.getElementById('chartMain'), xl = document.getElementById('xlabMain');
[0,25,50,75,100].forEach(v => {
  const y = 100-v;
  const gl=document.createElement('div'); gl.className='gridline'; gl.style.top=y+'%';
  const lb=document.createElement('div'); lb.className='gridlbl'; lb.style.top=y+'%'; lb.textContent=v;
  chart.append(gl, lb);
});
M.sets.forEach(s => {
  const grp = document.createElement('div'); grp.className='group';
  PAIR.forEach(p => {
    const c = s.cells[p.label];
    const b = document.createElement('div'); b.className='bar';
    const v = document.createElement('div'); v.className='barval'; v.textContent = c.acc.toFixed(0);
    v.style.bottom = c.acc+'%';
    const f = document.createElement('div'); f.className='barfill';
    f.style.height = c.acc+'%'; f.style.background = p.css;
    b.append(v,f);
    hover(b, `<b>${p.label}</b><br>${s.name}: ${c.acc}% acc · ${c.close}% close · ${c.macro_f1} macro-F1` +
             `<br>${s.rows.toLocaleString()} rows / ${s.forms.toLocaleString()} forms`);
    grp.appendChild(b);
  });
  chart.appendChild(grp);
  const d = s.cells['Multilingual v0.3.4'];
  const col = d.verdict==='win' ? 'var(--good)' : (d.verdict==='loss' ? 'var(--crit)' : 'var(--muted)');
  const x = document.createElement('div');
  x.innerHTML = `${s.name}<span class="xsub" style="color:${col}">${sgn(d.delta)}pp [${sgn(d.ci[0])},${sgn(d.ci[1])}]</span>`;
  xl.appendChild(x);
});

/* full matrix */
document.querySelector('#matrix thead').innerHTML =
  `<tr><th>Slice</th><th class="num">rows</th><th class="num">forms</th>` +
  MODELS.map(m => `<th class="num">${m.label}<br><span style="font-weight:400;text-transform:none">${m.release} · ${m.vocab.toLocaleString()} tok</span></th>`).join('') + `</tr>`;
const mb = document.querySelector('#matrix tbody');
M.sets.forEach(s => {
  const vals = MODELS.map(m => s.cells[m.label].acc);
  const best = Math.max(...vals.filter((v,i) => !M.flags[`${MODELS[i].label}|${s.name}`]));
  const tr = document.createElement('tr');
  let html = `<td>${s.name}</td><td class="num">${s.rows.toLocaleString()}</td><td class="num">${s.forms.toLocaleString()}</td>`;
  MODELS.forEach(m => {
    const c = s.cells[m.label], flag = M.flags[`${m.label}|${s.name}`];
    html += `<td class="num${c.acc===best?' best':''}" data-k="${m.label}|${s.name}">${c.acc.toFixed(1)}` +
            (flag ? ' <span class="flagged">&#9888;</span>' : '') + `</td>`;
  });
  tr.innerHTML = html; mb.appendChild(tr);
  tr.querySelectorAll('td[data-k]').forEach(td => {
    const [ml, sn] = td.dataset.k.split('|');
    const c = M.sets.find(x=>x.name===sn).cells[ml], flag = M.flags[td.dataset.k];
    hover(td, `<b>${ml}</b><br>${sn}<br>${c.acc}% acc · ${c.close}% close · ${c.macro_f1} macro-F1` +
      (c.delta!==undefined ? `<br>vs ${BASE}: ${sgn(-c.delta)}pp [${sgn(-c.ci[1])},${sgn(-c.ci[0])}] ${c.verdict}` : '') +
      (flag ? `<br><br>&#9888; ${flag}` : ''));
  });
});
document.getElementById('flagNote').innerHTML = Object.entries(M.flags)
  .map(([k,v]) => `<b>${k.split('|')[1]} / ${k.split('|')[0]}</b> — ${v}`).join('<br><br>');

/* diverging tail bars */
function diverge(mount, langs){
  const el = document.getElementById(mount);
  const lim = Math.max(...langs.map(l => Math.max(Math.abs(l.delta),
    Math.abs(l.ci[0]??0), Math.abs(l.ci[1]??0)))) || 1;
  langs.forEach(l => {
    const nm = document.createElement('div'); nm.className='nm';
    nm.textContent = (LN[l.lang]||l.lang);
    const tr = document.createElement('div'); tr.className='tr';
    const mid = 50;
    const w = Math.abs(l.delta)/lim*50;
    const f = document.createElement('div'); f.className='fl';
    f.style.background = l.delta>=0 ? 'var(--pos)' : 'var(--neg)';
    f.style.left = (l.delta>=0 ? mid : mid-w)+'%'; f.style.width = Math.max(w,0.4)+'%';
    tr.appendChild(f);
    if (l.ci[0]!==null){
      const c = document.createElement('div'); c.className='ci';
      const a = mid + l.ci[0]/lim*50, b = mid + l.ci[1]/lim*50;
      c.style.left = Math.min(a,b)+'%'; c.style.width = Math.abs(b-a)+'%';
      tr.appendChild(c);
    }
    const tag = l.verdict==='win' ? '<span class="tag win">win</span>'
      : (l.verdict==='REGRESSION' ? '<span class="tag reg">regression</span>'
      : (l.verdict==='underpowered' ? '<span class="tag">n/a</span>' : ''));
    const vl = document.createElement('div'); vl.className='vl';
    vl.innerHTML = `${sgn(l.delta)}pp <span style="color:var(--muted)">(${l.rows}r/${l.forms}f)</span>${tag}`;
    [nm,tr,vl].forEach(x => el.appendChild(x));
    hover(tr, `<b>${LN[l.lang]||l.lang}</b><br>v1.0.0 ${l.new}% · v0.3.4 ${l.old}%<br>` +
      `${sgn(l.delta)}pp` + (l.ci[0]!==null?` [${sgn(l.ci[0])},${sgn(l.ci[1])}]`:' (too few forms for an interval)') +
      `<br>${l.rows} rows / ${l.forms} forms`);
  });
}
diverge('dvGold', T.sets.tailgold);
diverge('dvWorld', T.sets.world);

document.getElementById('koNote').innerHTML =
  `<b>The one significant regression does not survive inspection.</b> Korean on TAIL-GOLD reads ` +
  `&minus;13.9pp [&minus;21.5, &minus;5.7], but the slice is mislabelled and duplicated: of its 72 rows only ` +
  `<b>29 contain any Hangul</b>, while <b>40 contain Chinese/Japanese ideographs</b>, and 72 rows carry only ` +
  `55 distinct texts across 45 “forms”, so the form-clustered bootstrap treats near-duplicates as ` +
  `independent evidence. Seven of the differing rows are the same Chinese province dropdown ` +
  `(<code>請選擇您所在的省份</code>). The real behaviour underneath is worth fixing though: on that ` +
  `dropdown v1.0.0 answers <code>other</code> while the regex hint correctly says ` +
  `<code>address-level1</code> and v0.3.4 follows the hint — v1.0.0 is discarding a correct hint on ` +
  `CJK <code>&lt;select&gt;</code> elements.`;
document.getElementById('tailNote').innerHTML =
  `<b>No other locale regresses significantly</b> — in either set. Every remaining negative point ` +
  `estimate sits on a slice too small to read, and they are listed here rather than left to the chart ` +
  `so nothing is quietly skipped: Korean &minus;13.9pp (see above), Arabic &minus;10.3pp on 29 rows / ` +
  `3 forms [&minus;20.0, +0.0], <b>Hindi &minus;9.1pp on just 11 rows — literally one field, 7 correct ` +
  `against 8</b> [&minus;27.3, +0.0], then Denmark &minus;2.8, Hungarian &minus;2.1, Greece &minus;2.0, ` +
  `Spanish &minus;1.2. The positives on equally thin slices (Polish +12.5pp, Turkish +9.1pp) are just as ` +
  `unreadable and are not evidence of a win. Most of these slices are 3&ndash;11 forms: the honest ` +
  `reading is “no evidence of harm”, not “proven equivalent”. Only Spanish, Greek and Italian carry ` +
  `enough forms to detect anything smaller than a few points. Note these are <em>locale</em> codes from ` +
  `the filename, so <code>eg</code>, <code>ae</code>, <code>sa</code>, <code>be</code> and ` +
  `<code>rs</code> are countries rather than languages.`;

document.getElementById('foot').innerHTML =
  `Method: each model scored with its own input contract — v0.3.6 is no-hint, so its <code>**hint</code> ` +
  `tokens are stripped; the rest are hinted. Accuracy is exact label match; close-accuracy allows the ` +
  `documented near-miss pairs (tel/tel-national, street-address/address-line1). Intervals are 2,000-draw ` +
  `bootstraps resampling <em>forms</em>, not rows, because rows correlate strongly inside a form. ` +
  `Generated by <code>data_tools/eval_matrix_data.py</code> + <code>data_tools/tail_lang_breakdown.py</code> ` +
  `+ <code>data_tools/build_eval_report.py</code>.`;

const root = document.documentElement;
document.getElementById('themeBtn').onclick = () => {
  const dark = getComputedStyle(document.body).backgroundColor === 'rgb(15, 15, 15)';
  root.setAttribute('data-theme', dark ? 'light' : 'dark');
};
</script>
</body></html>
"""
html = TEMPLATE.replace("/*__DATA__*/", json.dumps(DATA, ensure_ascii=False))
out = os.path.join(HERE, "eval_report.html")
open(out, "w", encoding="utf-8").write(html)
print("wrote", out, f"({len(html):,} bytes)")
