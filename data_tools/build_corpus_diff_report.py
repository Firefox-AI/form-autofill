"""Self-contained HTML report: v0.3.4 vs v1.0.0 training data.

Reads data_tools/corpus_diff.json (written by corpus_diff_data.py).
Two-series charts use categorical slots 1-2 from the palette already validated
for this project's reports (corpus_report / eval_report), in light and dark.
Hero numbers wear text tokens, never a series colour.

Labelling provenance (LABELLING below) is not derivable from the datasets --
it comes from the mining/labelling runs recorded in the project notes and the
pipeline scripts named in each row.
"""
import json, os, collections

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "corpus_diff.json"), encoding="utf-8"))
A, B = d["versions"]["v0.3.4"], d["versions"]["v1.0.0"]

LANG_NAMES = {"pl":"Polish","en":"English","de":"German","ja":"Japanese","es":"Spanish",
 "it":"Italian","fr":"French","nl":"Dutch","pt":"Portuguese","hu":"Hungarian","ro":"Romanian",
 "da":"Danish","tr":"Turkish","fi":"Finnish","uk":"Ukrainian","ru":"Russian","el":"Greek",
 "sv":"Swedish","nb":"Norwegian","cs":"Czech","und":"Undetermined (CC)","ca":"Catalan",
 "bg":"Bulgarian","other":"Other / legacy"}

# How each pool's ground truth was produced. Script = the code that owns the label.
LABELLING = [
 {"pool":"Synthetic (LLM-authored)","how":"Correct by construction",
  "detail":"The generator plans a field set, asks an LLM only for <i>localized label text</i>, then renders the HTML and writes <code>data-moz-autofill-type</code> itself. The LLM never chooses the class. ~70% planned (&ldquo;hybrid&rdquo;), ~30% mutation of a real labeled form into a new locale, carrying verified labels forward.",
  "script":"generate_samples.py + gen/","model":"LLM for label text only","cost":"&mdash;",
  "trust":"Highest &mdash; labels cannot disagree with the markup, because the same code writes both."},
 {"pool":"CommonCrawl (weak-labeled)","how":"ML + regex consensus",
  "detail":"Per field: a no-hint classifier's argmax and the ported regex heuristic vote. <b>Agree</b> &rarr; keep; <b>regex silent + model confident</b> (&ge;0.90) &rarr; keep; <b>disagree</b> &rarr; LLM audit bucket; <b>both silent</b> &rarr; no row (the field still supplies neighbour context). model_only is dropped for zh/ko/hi, where the audit showed the model unreliable.",
  "script":"consensus_label.py, build_weak_dataset.py","model":"existing model + regex; LLM only on disagreements","cost":"~$0 for the keep path",
  "trust":"Weakest &mdash; no human or LLM saw the agreeing majority. Language is inferred by langdetect, and 9,146 rows stay <code>und</code>."},
 {"pool":"CC mined + LLM-labeled (DE/PL/JP/EN/FR)","how":"Per-field LLM labels",
  "detail":"Targeted mining of the CC index for forms in one language, deduped by form hash with a per-domain cap, then every field of every form labeled by a reasoning model against the 66-type taxonomy. Spot-checked against hand labels at 97% agreement (40 forms / 250 fields).",
  "script":"cc_index_query.py &rarr; llm_label_forms.py","model":"gpt-5.6-terra","cost":"$35.63 total",
  "trust":"High, with one structural gap: terra never emits <code>phonetic-*</code>."},
 {"pool":"Seed corpus (hand-built)","how":"Hand-written",
  "detail":"<code>data/training/</code> &mdash; the original training set, predating all generation and mining. 350 <code>QA_*</code> regression forms, 60 hand-built <code>EN_*</code> forms, and a tail of per-country pages (<code>au.html</code>, <code>de.html</code>, <code>jp.html</code>&hellip;). Its test counterpart is <code>data/testing/</code>.",
  "script":"&mdash;","model":"&mdash;","cost":"&mdash;","trust":"Highest, but small and English-skewed."},
]

MINED_RUNS = [
 ("German","DE","6,033","37,804","$11.51"),
 ("Polish","PL","6,254","39,080","$11.62"),
 ("English","EN","5,475","34,922","$10.34"),
 ("Japanese","JP","755","&mdash;","$2.16"),
]

def fmt(n): return f"{n:,}"
def pool_rows(v, k): return v["pools"].get(k, {"rows":0,"forms":0})

POOL_ORDER = ["CommonCrawl (weak-labeled)", "Synthetic (LLM-authored)",
 "CC mined + LLM-labeled (PL)", "CC mined + LLM-labeled (DE)",
 "Seed corpus (hand-built)", "CC mined + LLM-labeled (JP)"]

pools = [{"name":p.replace(" (weak-labeled)","").replace(" (LLM-authored)","")
              .replace("CC mined + LLM-labeled ","LLM-labeled ").replace(" (hand-built)",""),
          "a":pool_rows(A,p)["rows"], "b":pool_rows(B,p)["rows"],
          "af":pool_rows(A,p)["forms"], "bf":pool_rows(B,p)["forms"]} for p in POOL_ORDER]

langs_all = sorted(set(A["langs"])|set(B["langs"]),
                   key=lambda k:-B["langs"].get(k,{"rows":0})["rows"])
langs = [{"name":LANG_NAMES.get(l,l), "code":l,
          "a":A["langs"].get(l,{"rows":0})["rows"],
          "b":B["langs"].get(l,{"rows":0})["rows"]} for l in langs_all[:14]]

SA, SB = d["synthetic"]["v0.3.4"], d["synthetic"]["v1.0.0"]
syn_loc = sorted(set(SA)|set(SB), key=lambda k:-SA.get(k,{"rows":0})["rows"])
syn = [{"loc":k, "ar":SA.get(k,{"rows":0,"forms":0})["rows"], "af":SA.get(k,{"forms":0})["forms"],
        "br":SB.get(k,{"rows":0,"forms":0})["rows"], "bf":SB.get(k,{"forms":0})["forms"]}
       for k in syn_loc]
SD = d["synthetic_delta"]; SR = d["synthetic_raw"]

DATA = {"pools":pools, "langs":langs, "syn":syn,
        "synChanged":[s for s in syn if s["af"] != s["bf"]],
        "collapsed":SR["collapsed"]}

CSS = open(os.path.join(HERE, "build_corpus_report.py"), encoding="utf-8").read()
CSS = CSS[CSS.index("<style>"):CSS.index("</style>")+8]

rows_delta = B["rows"] - A["rows"]
syn_delta  = sum(s["br"] for s in syn) - sum(s["ar"] for s in syn)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training data: v0.3.4 vs v1.0.0 — Firefox autofill</title>
{CSS}
<style>
.g2{{grid-template-columns:168px 1fr 78px 1fr 78px}}
.delta{{font-variant-numeric:tabular-nums;font-size:12.5px}}
.up{{color:var(--ok)}} .dn{{color:var(--bad)}}
.kv{{display:grid;grid-template-columns:150px 1fr;gap:6px 14px;font-size:13.5px;line-height:1.55}}
.kv dt{{color:var(--muted);font-size:12.5px;text-align:right}}
.kv dd{{margin:0;color:var(--text-secondary)}}
.kv dd b{{color:var(--text-primary)}}
.split{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
@media(max-width:720px){{.split{{grid-template-columns:1fr}}.g2{{grid-template-columns:110px 1fr 62px 1fr 62px}}}}
</style>
</head>
<body>
<div class="wrap">
 <div class="topbar">
  <div>
   <h1>Training data: v0.3.4 &rarr; v1.0.0</h1>
   <p class="sub">What changed between the multilingual model shipped in October and the worldwide
   model shipping now &mdash; pool by pool, language by language, and in particular what happened to the
   synthetic corpus.</p>
  </div>
  <button class="toggle" id="themeBtn">Theme</button>
 </div>

 <div class="card"><div class="hero">
  <div class="hstat"><div class="hnum">+{fmt(rows_delta)} <span class="hsm">fields</span></div>
   <div class="hlbl">{fmt(A['rows'])} &rarr; <b>{fmt(B['rows'])}</b> labeled fields
   ({fmt(A['forms'])} &rarr; <b>{fmt(B['forms'])}</b> forms). A {100*rows_delta/A['rows']:.0f}% increase,
   almost all of it real mined web forms.</div></div>
  <div class="hstat"><div class="hnum">{syn_delta:+,} <span class="hsm">synthetic</span></div>
   <div class="hlbl">The synthetic pool <b>shrank</b>, {fmt(sum(s['ar'] for s in syn))} &rarr;
   {fmt(sum(s['br'] for s in syn))}. No new synthetic data was generated for v1.0.0 &mdash;
   v1.0.0&rsquo;s set is a strict <b>subset</b> of v0.3.4&rsquo;s.</div></div>
  <div class="hstat"><div class="hnum">41 <span class="hsm">of 66 classes</span></div>
   <div class="hlbl">Unchanged. Both corpora teach the same 41 field types; the other
   <b>25 are collapsed away</b> before training by Firefox&rsquo;s own label normalization.</div></div>
 </div></div>

 <div class="card">
  <h2>Where the rows come from</h2>
  <p class="cap">Labeled fields per source pool. Every row is one field plus its two neighbours, so
  &ldquo;fields&rdquo; and &ldquo;rows&rdquo; are the same count. Form counts are in the table below.</p>
  <div class="legend">
   <span><i class="swatch" style="background:var(--s1)"></i>v0.3.4 &nbsp;<span class="mono">-weakmulti3hint</span></span>
   <span><i class="swatch" style="background:var(--s2)"></i>v1.0.0 &nbsp;<span class="mono">-world-ja2</span></span>
  </div>
  <div class="g2" id="poolChart"></div>
  <div class="note"><b>The growth is entirely real data.</b> Three new LLM-labeled mining pools
  (Polish, German, Japanese) contribute {fmt(pool_rows(B,'CC mined + LLM-labeled (PL)')['rows']+pool_rows(B,'CC mined + LLM-labeled (DE)')['rows']+pool_rows(B,'CC mined + LLM-labeled (JP)')['rows'])}
  rows that did not exist before. Every pre-existing pool either stayed flat or got
  <i>smaller</i> &mdash; including CommonCrawl ({fmt(pool_rows(A,'CommonCrawl (weak-labeled)')['rows'])} &rarr;
  {fmt(pool_rows(B,'CommonCrawl (weak-labeled)')['rows'])}) and the seed corpus.
  <br><br><b>Note on attribution.</b> The <code>EN_</code>/<code>DE_</code>/<code>FR_</code> prefix is
  ambiguous: <code>EN_B144b.html</code> is a hand-built seed form, <code>EN_3f07a2b1</code> is mined.
  Only the mined ones lack the <code>.html</code> suffix. Classifying by prefix alone &mdash; as an
  earlier version of this report did &mdash; credits the seed corpus to the mining runs.</div>
  <table style="margin-top:16px"><thead><tr><th>Pool</th><th class="num">v0.3.4 rows</th>
   <th class="num">forms</th><th class="num">v1.0.0 rows</th><th class="num">forms</th>
   <th class="num">&Delta; rows</th></tr></thead><tbody>
  {''.join(f'''<tr><td>{p["name"]}</td><td class="num">{fmt(p["a"])}</td><td class="num">{fmt(p["af"])}</td>
   <td class="num">{fmt(p["b"])}</td><td class="num">{fmt(p["bf"])}</td>
   <td class="num delta {'up' if p['b']>p['a'] else ('dn' if p['b']<p['a'] else '')}">{p["b"]-p["a"]:+,}</td></tr>''' for p in pools)}
  <tr><td><b>Total</b></td><td class="num"><b>{fmt(A['rows'])}</b></td><td class="num"><b>{fmt(A['forms'])}</b></td>
   <td class="num"><b>{fmt(B['rows'])}</b></td><td class="num"><b>{fmt(B['forms'])}</b></td>
   <td class="num delta up"><b>{rows_delta:+,}</b></td></tr>
  </tbody></table>
 </div>

 <div class="card">
  <h2>The synthetic corpus</h2>
  <p class="cap">The pool the question is really about. Both models draw on the same generated
  corpus of {fmt(SR['html_files'])} HTML files; v1.0.0 simply uses fewer of them.</p>
  <div>
   <div>
    <dl class="kv">
     <dt>Generator</dt><dd><code>data_tools/generate_samples.py</code> with <code>gen/</code></dd>
     <dt>Forms used</dt><dd><b>{fmt(SD['forms_v034'])}</b> in v0.3.4 &rarr; <b>{fmt(SD['forms_v100'])}</b> in v1.0.0</dd>
     <dt>Rows</dt><dd><b>{fmt(sum(s['ar'] for s in syn))}</b> &rarr; <b>{fmt(sum(s['br'] for s in syn))}</b></dd>
     <dt>Locales</dt><dd><b>25</b> in both &mdash; none added, none removed</dd>
     <dt>Forms added</dt><dd><b>{len(SD['added'])}</b></dd>
     <dt>Forms dropped</dt><dd><b>{len(SD['dropped'])}</b>, all in de/pl/en locales</dd>
     <dt>Share of corpus</dt><dd>{100*sum(s['ar'] for s in syn)/A['rows']:.0f}% &rarr; <b>{100*sum(s['br'] for s in syn)/B['rows']:.0f}%</b></dd>
    </dl>
   </div>
  </div>
  <p class="cap">Synthetic forms used, by locale &mdash; the only five locales that changed at all.
  Every other locale contributes the identical form set to both corpora.</p>
  <div class="legend">
   <span><i class="swatch" style="background:var(--s1)"></i>v0.3.4 &nbsp;<span class="mono">-weakmulti3hint</span></span>
   <span><i class="swatch" style="background:var(--s2)"></i>v1.0.0 &nbsp;<span class="mono">-world-ja2</span></span>
  </div>
  <div class="g2" id="synChart"></div>
  <div class="note"><b>Why it shrank: a per-language cap, not a judgement about synthetic data.</b>
  <code>build_world_dataset.py</code> caps each language at 20,000 rows and drops <i>whole forms</i>
  to get there (splitting a form would corrupt the triple-context windows of the rows that remain).
  English, German and Polish all hit that ceiling once the new mined data arrived &mdash; they land at
  {fmt(B['langs']['en']['rows'])}, {fmt(B['langs']['de']['rows'])} and {fmt(B['langs']['pl']['rows'])} rows.
  Synthetic forms in those three languages were evicted to make room for real ones. German synthetic
  took the worst of it: 190 forms &rarr; 91.</div>
  <h2 style="margin-top:22px">Every synthetic locale</h2>
  <p class="cap">All 25, by row and form count. Only the five highlighted rows changed; the other
  twenty contribute the same forms, and the same number of rows, to both corpora.</p>
  <table><thead><tr><th>Locale</th><th class="num">v0.3.4 rows</th><th class="num">forms</th>
   <th class="num">v1.0.0 rows</th><th class="num">forms</th><th class="num">&Delta; forms</th></tr></thead><tbody>
  {''.join(f'''<tr{' style="background:var(--codebg)"' if r["af"]!=r["bf"] else ''}>
   <td><code>{r["loc"]}</code></td><td class="num">{fmt(r["ar"])}</td><td class="num">{fmt(r["af"])}</td>
   <td class="num">{fmt(r["br"])}</td><td class="num">{fmt(r["bf"])}</td>
   <td class="num delta {'dn' if r["bf"]<r["af"] else ''}">{r["bf"]-r["af"]:+d}</td></tr>''' for r in syn)}
  <tr><td><b>Total</b></td><td class="num"><b>{fmt(sum(s['ar'] for s in syn))}</b></td><td class="num"><b>{fmt(sum(s['af'] for s in syn))}</b></td>
   <td class="num"><b>{fmt(sum(s['br'] for s in syn))}</b></td><td class="num"><b>{fmt(sum(s['bf'] for s in syn))}</b></td>
   <td class="num delta dn"><b>-251</b></td></tr>
  </tbody></table>
  <h2 style="margin-top:22px">How synthetic labels are made</h2>
  <p class="cap">This is the part that differs most from every other pool, and it is the reason the
  synthetic data is trustworthy despite being machine-made.</p>
  <div class="pipe">
   <div class="step"><div class="lbl">1 &mdash; plan</div>A locale, a purpose (checkout, billing,
    shipping, payment, profile, contact, registration) and a markup style are sampled independently.
    The field set comes from a fixed per-purpose template plus optional fields at tuned probabilities.
    Rare types are injected at an elevated rate specifically to rebalance the real corpus, which skews
    heavily to postal-code / address-level2 / tel / email.</div>
   <div class="arrow">&darr;</div>
   <div class="step"><div class="lbl">2 &mdash; localize (the only LLM step)</div>The model is asked
    for <i>label text in the target language</i> for a field set it did not choose. It is never asked
    what a field is.</div>
   <div class="arrow">&darr;</div>
   <div class="step"><div class="lbl">3 &mdash; render &amp; label</div>The script writes the HTML and
    the <code>data-moz-autofill-type</code> attribute from its own plan. <b>Labels are correct by
    construction</b> &mdash; there is no labeling error mode here, only a <i>realism</i> error mode.</div>
  </div>
  <div class="note">The ~30% &ldquo;mutation&rdquo; path differs: it takes a real, already-labeled form
  and asks the LLM to rewrite it for a new locale, carrying the verified labels forward. Same property
  &mdash; the LLM moves text, not labels.</div>
 </div>

 <div class="card">
  <h2>What the synthetic data contains that the model never sees</h2>
  <p class="cap">Before training, every label passes through <code>adjusted_field_name</code> &mdash; a
  line-for-line copy of Firefox&rsquo;s <code>getAdjustedFieldName</code>. Supported types pass through;
  the rest are mapped to a nominal type or dropped to the negative class. Across all
  {fmt(SR['html_files'])} generated files, <b>{fmt(SR['fields_collapsed'])} of {fmt(SR['fields_total'])}
  fields ({100*SR['fields_collapsed']/SR['fields_total']:.1f}%)</b> are rewritten this way.</p>
  <table><thead><tr><th>Generated as</th><th class="num">Fields</th><th>Trained as</th></tr></thead><tbody>
  {''.join(f'''<tr><td><code>{c["raw"]}</code></td><td class="num">{fmt(c["n"])}</td>
   <td>{'<span style="color:var(--bad)">'+c["becomes"]+'</span>' if 'dropped' in c["becomes"] else '<code>'+c["becomes"]+'</code>'}</td></tr>''' for c in SR["collapsed"])}
  </tbody></table>
  <div class="note"><b>This is where the furigana gap comes from.</b> The generator produces
  {fmt(sum(c['n'] for c in SR['collapsed'] if c['raw'].startswith('phonetic')))} <code>phonetic-*</code>
  fields, and the Japanese mining pool adds real ones &mdash; but <code>phonetic-given-name</code>,
  <code>phonetic-family-name</code> and <code>phonetic-name</code> are collapsed to
  <code>given-name</code>, <code>family-name</code> and <code>name</code> before the model ever sees them.
  The head still has all 66 output slots, so those three classes are structurally unpredictable:
  not a data shortage, a labeling convention. The LLM labeler has the same blind spot independently &mdash;
  gpt-5.6-terra never emits <code>phonetic-*</code> either.</div>
 </div>

 <div class="card">
  <h2>How every pool was labeled</h2>
  <p class="cap">Four different mechanisms, with materially different error modes. Ordered by how much
  the label can be trusted.</p>
  <table><thead><tr><th style="width:21%">Pool</th><th style="width:15%">Mechanism</th>
   <th>How it works &amp; what can go wrong</th></tr></thead><tbody>
  {''.join(f'''<tr><td><b>{L["pool"]}</b><div class="cap" style="margin:4px 0 0">{L["script"]}</div></td>
   <td>{L["how"]}<div class="cap" style="margin:4px 0 0">{L["model"]}<br>{L["cost"]}</div></td>
   <td>{L["detail"]}<div style="margin-top:7px;color:var(--text-secondary)"><b>Trust:</b> {L["trust"]}</div></td></tr>''' for L in LABELLING)}
  </tbody></table>
  <h2 style="margin-top:22px">The LLM-labeling runs new in v1.0.0</h2>
  <p class="cap">All four used <code>gpt-5.6-terra</code> through <code>llm_label_forms.py</code>,
  budget-capped, deduped by form hash.</p>
  <table><thead><tr><th>Run</th><th class="num">Forms</th><th class="num">Fields</th>
   <th class="num">Cost</th></tr></thead><tbody>
  {''.join(f'<tr><td>{n} <code>{p}_</code></td><td class="num">{f}</td><td class="num">{fl}</td><td class="num">{c}</td></tr>' for n,p,f,fl,c in MINED_RUNS)}
  <tr><td><b>Total</b></td><td class="num"><b>18,517</b></td><td class="num"></td><td class="num"><b>$35.63</b></td></tr>
  </tbody></table>
  <div class="note"><b>The English run is not in v1.0.0 at all.</b> Its 29,858 rows / 4,683 forms
  live in <code>training-enboost.txt</code> and were never folded into
  <code>training-endemulti.txt</code>, so they never entered the worldwide line &mdash; not capped
  out, never an input. They fed the v0.3.6 English-only model only. The 929 <code>EN_</code> rows in
  v1.0.0 are hand-built seed forms, not mined ones. So the labelling spend that actually bought
  v1.0.0 is Polish + German + Japanese, <b>$25.29</b>; the English $10.34 bought v0.3.6.
  The mined English is still in the corpus as the <code>mined_en</code> pool, available to a future
  recipe.</div>
 </div>

 <div class="card">
  <h2>Language coverage</h2>
  <p class="cap">Rows per language. Language is the mining prefix where there is one, else langdetect
  via <code>data/cc_lang_map.json</code>, else the locale in the filename. Top 14 shown.</p>
  <div class="legend">
   <span><i class="swatch" style="background:var(--s1)"></i>v0.3.4</span>
   <span><i class="swatch" style="background:var(--s2)"></i>v1.0.0</span>
  </div>
  <div class="g2" id="langChart"></div>
  <div class="note"><b>English went down, not up.</b> {fmt(A['langs']['en']['rows'])} &rarr;
  {fmt(B['langs']['en']['rows'])} rows &mdash; the cap again. German and Polish went from marginal to
  co-equal with English; Japanese went from 1,654 rows (nearly all synthetic) to {fmt(B['langs']['ja']['rows'])}.
  The <code>und</code> bucket &mdash; {fmt(B['langs']['und']['rows'])} CommonCrawl rows langdetect could not
  resolve &mdash; is unchanged and is the largest single blind spot in this accounting.</div>
 </div>

 <div class="card">
  <h2>What did not change</h2>
  <ul class="rules">
   <li><b>Class coverage.</b> 41 of 66 types in both. The same 25 are absent from both corpora, by
   design: {', '.join('<code>'+m+'</code>' for m in d['missing_classes'][:8])} and
   {len(d['missing_classes'])-8} more.</li>
   <li><b>Hinting.</b> Every row in both corpora carries a <code>**hint</code> token
   ({fmt(A['hint_rows'])}/{fmt(A['rows'])} and {fmt(B['hint_rows'])}/{fmt(B['rows'])}). The regex-hint
   contract is identical; v0.3.6 was the no-hint outlier, not these two.</li>
   <li><b>The generated corpus itself.</b> No synthetic forms were produced for v1.0.0. The generator
   has since gained phone-splitting schemes and <code>address-line3</code>, but those were never run &mdash;
   <code>tel-local-prefix</code> still has only {fmt(B['labels'].get('tel-local-prefix',0))} rows and
   <code>address-line3</code> {fmt(B['labels'].get('address-line3',0))}.</li>
   <li><b>The hand-built seed corpus</b> (<code>data/training/</code>) &mdash; 7,859&nbsp;rows / 409&nbsp;forms
   &rarr; 7,585 / 390, the difference being whole forms the per-language cap evicted.</li>
  </ul>
 </div>

 <p class="foot">Generated by <code>data_tools/corpus_diff_data.py</code> &rarr;
 <code>data_tools/build_corpus_diff_report.py</code> from <code>training-weakmulti3hint.txt</code>
 (v0.3.4, run <code>tlt5d</code>) and <code>training-world-ja2.txt</code> (v1.0.0, run
 <code>worldja2-4Ltop2</code>). Pool, locale and class counts are measured from those two files and from
 <code>data/generated/</code>; labeling mechanisms are read from the pipeline scripts; per-run LLM costs
 come from the mining-run records, not from the datasets. Row counts are fields, not forms.</p>
</div>
<div id="tip"></div>
<script>
const D = {json.dumps(DATA)};
const tip = document.getElementById('tip');
function hover(el, html){{
  if(!html) return;
  el.onmousemove = e => {{ tip.style.opacity=1;
    tip.style.left = Math.min(e.clientX+14, innerWidth-300)+'px';
    tip.style.top = (e.clientY+16)+'px'; tip.innerHTML = html; }};
  el.onmouseleave = () => tip.style.opacity=0;
}}
const fmt = n => n.toLocaleString();
function grouped(mount, items, unit){{
  const max = Math.max(...items.flatMap(i => [i.a, i.b])) || 1;
  const el = document.getElementById(mount);
  items.forEach(it => {{
    const nm = document.createElement('div'); nm.className='nm'; nm.textContent = it.name || it.loc;
    const t1 = document.createElement('div'); t1.className='tr';
    const f1 = document.createElement('div'); f1.className='fl';
    f1.style.width = (100*it.a/max)+'%'; f1.style.background='var(--s1)'; t1.appendChild(f1);
    const v1 = document.createElement('div'); v1.className='vl'; v1.textContent = fmt(it.a);
    const t2 = document.createElement('div'); t2.className='tr';
    const f2 = document.createElement('div'); f2.className='fl';
    f2.style.width = (100*it.b/max)+'%'; f2.style.background='var(--s2)'; t2.appendChild(f2);
    const v2 = document.createElement('div'); v2.className='vl'; v2.textContent = fmt(it.b);
    [nm,t1,v1,t2,v2].forEach(x => el.appendChild(x));
    const dl = it.b - it.a;
    const tp = `<b>${{it.name||it.loc}}</b><br>v0.3.4 ${{fmt(it.a)}} ${{unit}}<br>v1.0.0 ${{fmt(it.b)}} ${{unit}}<br>`
             + `<span style="color:${{dl>=0?'var(--ok)':'var(--bad)'}}">${{dl>=0?'+':''}}${{fmt(dl)}}</span>`;
    hover(t1, tp); hover(t2, tp);
  }});
}}
grouped('poolChart', D.pools, 'rows');
grouped('langChart', D.langs, 'rows');
grouped('synChart', D.synChanged.map(s => ({{name:s.loc, a:s.af, b:s.bf}})), 'forms');
const btn = document.getElementById('themeBtn');
btn.onclick = () => {{
  const cur = document.documentElement.getAttribute('data-theme');
  const dark = cur ? cur === 'dark'
    : matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.setAttribute('data-theme', dark ? 'light' : 'dark');
}};
</script>
</body></html>"""

out = os.path.join(HERE, "corpus_diff_report.html")
open(out, "w", encoding="utf-8").write(html)
print("wrote", out, f"({len(html):,} bytes)")
