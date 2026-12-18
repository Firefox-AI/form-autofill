"""Generate a self-contained HTML report (report.html) from report_data.json.

Inline-SVG charts (no CDN): learning curves (hint vs no-hint) faceted by
slice x dimension for both test and val, plus a per-field diverging ΔF1 bar.
Palette + mark/interaction specs follow the dataviz skill. Dark mode + table view.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "report_data.json")))

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Autofill hybrid: data-size & hint sweeps</title>
<style>
:root{--page:#f9f9f7;--surface-1:#fcfcfb;--text-primary:#0b0b0b;--text-secondary:#52514e;
--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);
--hint:#2a78d6;--nohint:#eb6834;--pos:#e34948;--neg:#2a78d6;--good:#006300;}
:root[data-theme="dark"]{--page:#0d0d0d;--surface-1:#1a1a19;--text-primary:#f0efec;--text-secondary:#c3c2b7;
--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--hint:#3987e5;--nohint:#d95926;--pos:#e66767;--neg:#3987e5;--good:#0ca30c;}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--page:#0d0d0d;--surface-1:#1a1a19;
--text-primary:#f0efec;--text-secondary:#c3c2b7;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--hint:#3987e5;--nohint:#d95926;--pos:#e66767;--neg:#3987e5;--good:#0ca30c;}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--text-primary);
font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.5;font-size:15px}
.wrap{max-width:1180px;margin:0 auto;padding:28px 22px 80px}
h1{font-size:25px;margin:0 0 4px} h2{font-size:19px;margin:34px 0 4px}
h3{font-size:15px;margin:18px 0 2px;color:var(--text-secondary);font-weight:600}
p.sub{color:var(--text-secondary);margin:2px 0 8px}
.note{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:10px 14px;margin:10px 0;font-size:13.5px;color:var(--text-secondary)}
.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:12px 16px;min-width:150px}
.tile .lbl{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.03em}
.tile .val{font-size:26px;font-weight:650;margin-top:3px}
.tile .d{font-size:12.5px;margin-top:3px;color:var(--text-secondary)}
.up{color:var(--good)} .dn{color:var(--pos)}
.grid3{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:8px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:8px 8px 4px}
.card .ct{font-size:12.5px;font-weight:600;text-align:center;color:var(--text-secondary);margin:2px 0 0}
.legend{display:flex;gap:16px;align-items:center;margin:6px 0 2px;font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:13px;height:13px;border-radius:3px;display:inline-block}
.toggle{float:right;font-size:13px;cursor:pointer;background:var(--surface-1);border:1px solid var(--border);
border-radius:7px;padding:5px 11px;color:var(--text-primary)}
svg{display:block;width:100%;height:auto;overflow:visible} text{fill:var(--text-secondary)}
.axlab{fill:var(--muted);font-size:10px} .tick{fill:var(--muted);font-size:9.5px}
.endlab{font-size:9.5px;font-weight:600}
#tt{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);
border-radius:7px;padding:7px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.18);opacity:0;transition:opacity .08s;z-index:9;max-width:260px}
#tt .h{font-weight:650;margin-bottom:3px} #tt .r{color:var(--text-secondary)} #tt b{color:var(--text-primary)}
table{border-collapse:collapse;font-size:12.5px;width:100%;margin-top:6px;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--border);padding:3px 7px;text-align:right} th{color:var(--muted);font-weight:600}
td:first-child,th:first-child{text-align:left}
details{margin-top:10px} summary{cursor:pointer;color:var(--text-secondary);font-size:13.5px}
.flag{font-size:9px;color:#fff;background:var(--muted);border-radius:3px;padding:0 3px;margin-left:4px;vertical-align:middle}
</style></head>
<body><div class="wrap">
<button class="toggle" onclick="tgl()">◐ theme</button>
<h1>Autofill hybrid — training-data &amp; hint sweeps</h1>
<p class="sub">EN+DE joint hybrid (triple, 4-layer, cleaned labels). Single fold-0. Hint = regex-heuristic token; No-hint = tokens stripped.</p>
<div class="note"><b>Read the test, not the val.</b> The <b>test set</b> has ~0 domain overlap with training → honest. The
<b>validation</b> (fold-0 of train) shares domains with train (~26% CC / 30% DE near-duplicate forms) → <b>optimistically biased</b>; shown for completeness, shaded.
<b>DE test is tiny</b> (n≈116 overall / 39 address) → treat DE-test lines as noisy.</div>

<h2>Headline — test set @ 100% data</h2>
<div class="tiles" id="tiles"></div>

<h2>Learning curves — TEST set <span style="font-weight:400;color:var(--muted);font-size:13px">(honest; accuracy vs % of training data)</span></h2>
<div class="legend"><span><span class="sw" style="background:var(--hint)"></span>hinted</span>
<span><span class="sw" style="background:var(--nohint)"></span>no-hint</span>
<span style="color:var(--muted)">y-axis zoomed per row to the data range</span></div>
<div id="lc_test"></div>

<h2>Learning curves — VALIDATION fold-0 <span style="font-weight:400;color:var(--pos);font-size:13px">(optimistic — domain leakage)</span></h2>
<div id="lc_val"></div>

<h2>Per-field — hint vs no-hint @ 100% (test)</h2>
<p class="sub">ΔF1 = no-hint − hint. <b style="color:var(--pos)">Right / red = hint hurts</b> (candidate to suppress); <b style="color:var(--neg)">left / blue = hint helps</b> (keep). <span class="flag">SUP</span> already in DEFAULT_HINT_SUPPRESS.</p>
<div class="card" style="padding:12px"><div id="pf"></div></div>

<details><summary>Show all numbers (table view)</summary><div id="tables"></div></details>
</div>
<div id="tt"></div>
<script>
const DATA = __DATA__;
const FR=[25,50,75,100], SLICES=["all","en","de","tail"], DIMS=["overall","address","nonaddress"];
const DIMLAB={overall:"Overall",address:"Address-core",nonaddress:"Non-address"};
const SLAB={all:"All langs",en:"English",de:"German",tail:"Other langs (not en/de)"};
const SUP=new Set(DATA.meta.suppressed);
const tt=document.getElementById('tt');
function showTT(html,x,y){tt.innerHTML=html;tt.style.opacity=1;
 let nx=x+14,ny=y+14;if(nx+tt.offsetWidth>innerWidth)nx=x-tt.offsetWidth-14;
 if(ny+tt.offsetHeight>innerHeight)ny=y-tt.offsetHeight-14;tt.style.left=nx+'px';tt.style.top=ny+'px';}
function hideTT(){tt.style.opacity=0;}
const SVGNS="http://www.w3.org/2000/svg";
function el(n,a){const e=document.createElementNS(SVGNS,n);for(const k in a)e.setAttribute(k,a[k]);return e;}
function cvar(n){return getComputedStyle(document.body).getPropertyValue(n).trim();}

function lineChart(cell,split,slice,dim,ydom){
 const W=330,H=180,L=38,R=14,T=12,B=26,iw=W-L-R,ih=H-T-B;
 const svg=el("svg",{viewBox:`0 0 ${W} ${H}`});
 const x=f=>L+iw*(f-25)/75, y=v=>T+ih*(1-(v-ydom[0])/(ydom[1]-ydom[0]));
 // gridlines + y ticks
 const ticks=4;for(let i=0;i<=ticks;i++){const v=ydom[0]+(ydom[1]-ydom[0])*i/ticks;
  svg.appendChild(el("line",{x1:L,x2:L+iw,y1:y(v),y2:y(v),stroke:cvar('--grid'),"stroke-width":1}));
  const tx=el("text",{x:L-5,y:y(v)+3,"text-anchor":"end",class:"tick"});tx.textContent=(v*100).toFixed(0);svg.appendChild(tx);}
 // x ticks
 FR.forEach(f=>{const tx=el("text",{x:x(f),y:H-9,"text-anchor":"middle",class:"tick"});tx.textContent=f+"%";svg.appendChild(tx);});
 const series=[["hint",cvar('--hint')],["nohint",cvar('--nohint')]];
 series.forEach(([sw,col])=>{
  const pts=FR.map(f=>{const c=DATA.runs[sw+":"+f][split][slice+":"+dim];return c&&c.acc!=null?{f,v:c.acc,n:c.n}:null;}).filter(Boolean);
  if(pts.length<2)return;
  let dpath=pts.map((p,i)=>(i?"L":"M")+x(p.f)+" "+y(p.v)).join(" ");
  svg.appendChild(el("path",{d:dpath,fill:"none",stroke:col,"stroke-width":2,"stroke-linejoin":"round"}));
  pts.forEach(p=>{const c=el("circle",{cx:x(p.f),cy:y(p.v),r:4,fill:col,stroke:cvar('--surface-1'),"stroke-width":1.5});
   c.addEventListener('mousemove',e=>showTT(`<div class="h">${sw==='hint'?'Hinted':'No-hint'} · ${f2(p.f)}</div>`+
    `<div class="r">${SLAB[slice]} · ${DIMLAB[dim]} · ${split}</div><div class="r">acc <b>${(p.v*100).toFixed(1)}%</b> · n=${p.n}</div>`,e.clientX,e.clientY));
   c.addEventListener('mouseleave',hideTT);svg.appendChild(c);});
  // direct end-label
  const last=pts[pts.length-1];const tl=el("text",{x:x(last.f)+5,y:y(last.v)+3,class:"endlab",fill:col,"text-anchor":"start"});
  tl.textContent=(last.v*100).toFixed(1);svg.appendChild(tl);
 });
 cell.appendChild(svg);
}
function f2(f){return f+"%";}

function buildLC(containerId,split){
 const cont=document.getElementById(containerId);
 DIMS.forEach(dim=>{
  const h=document.createElement('h3');h.textContent=DIMLAB[dim];cont.appendChild(h);
  // shared y-domain across the 3 slices in this row
  let mn=1,mx=0;SLICES.forEach(sl=>["hint","nohint"].forEach(sw=>FR.forEach(f=>{
   const c=DATA.runs[sw+":"+f][split][sl+":"+dim];if(c&&c.acc!=null){mn=Math.min(mn,c.acc);mx=Math.max(mx,c.acc);}})));
  const pad=Math.max(0.01,(mx-mn)*0.18);const ydom=[Math.max(0,mn-pad),Math.min(1,mx+pad)];
  const g=document.createElement('div');g.className='grid3';
  SLICES.forEach(sl=>{const card=document.createElement('div');card.className='card';
   const t=document.createElement('div');t.className='ct';
   const nnum=DATA.runs["hint:100"][split][sl+":"+dim].n;
   t.textContent=SLAB[sl]+" (n="+nnum+")";card.appendChild(t);
   const cell=document.createElement('div');card.appendChild(cell);lineChart(cell,split,sl,dim,ydom);g.appendChild(card);});
  cont.appendChild(g);
 });
}

function tiles(){
 const box=document.getElementById('tiles');
 [["all","All langs"],["en","English"],["de","German"],["tail","Other langs"]].forEach(([sl,lab])=>{
  const h=DATA.runs["hint:100"].test[sl+":overall"],n=DATA.runs["nohint:100"].test[sl+":overall"];
  const dd=(n.acc-h.acc)*100;
  const t=document.createElement('div');t.className='tile';
  t.innerHTML=`<div class="lbl">${lab} · test overall</div>
   <div class="val">${(n.acc*100).toFixed(1)}%</div>
   <div class="d">no-hint vs hint <b class="${dd>=0?'up':'dn'}">${dd>=0?'+':''}${dd.toFixed(2)} pt</b> · n=${n.n}</div>`;
  box.appendChild(t);
 });
}

function perField(){
 const rows=DATA.per_field.test.filter(r=>r.n>=10).slice().sort((a,b)=>b.dF1-a.dF1);
 const W=760,rowH=19,L=185,R=70,T=8,iw=W-L-R,H=T+rows.length*rowH+8;
 const svg=el("svg",{viewBox:`0 0 ${W} ${H}`});
 const mx=Math.max(...rows.map(r=>Math.abs(r.dF1)))*1.08;
 const x=v=>L+iw*(0.5+v/(2*mx));
 svg.appendChild(el("line",{x1:x(0),x2:x(0),y1:T,y2:H-8,stroke:cvar('--axis'),"stroke-width":1}));
 [-mx/2,mx/2].forEach(v=>{const tx=el("text",{x:x(v),y:T,"text-anchor":"middle",class:"tick"});});
 rows.forEach((r,i)=>{const yy=T+i*rowH+rowH/2;
  const col=r.dF1>=0?cvar('--pos'):cvar('--neg');
  const x0=x(0),x1=x(r.dF1);
  const rct=el("rect",{x:Math.min(x0,x1),y:yy-5,width:Math.max(1.5,Math.abs(x1-x0)),height:10,rx:2,fill:col});
  rct.addEventListener('mousemove',e=>showTT(`<div class="h">${r.field}${SUP.has(r.field)?' · suppressed':''}</div>`+
   `<div class="r">ΔF1 <b>${(r.dF1>=0?'+':'')+(r.dF1*100).toFixed(1)}</b> (${r.dF1>=0?'hint hurts':'hint helps'}) · n=${r.n}</div>`+
   `<div class="r">recall hint <b>${(r.rec_h*100).toFixed(0)}</b> → nohint <b>${(r.rec_n*100).toFixed(0)}</b></div>`+
   `<div class="r">prec&nbsp; hint <b>${(r.prc_h*100).toFixed(0)}</b> → nohint <b>${(r.prc_n*100).toFixed(0)}</b></div>`,e.clientX,e.clientY));
  rct.addEventListener('mouseleave',hideTT);svg.appendChild(rct);
  const lab=el("text",{x:L-10,y:yy+3,"text-anchor":"end","font-size":11});
  lab.textContent=SUP.has(r.field)?(r.field+"  ·SUP"):r.field;
  lab.style.fill=cvar('--text-secondary');if(SUP.has(r.field))lab.style.fontStyle='italic';
  svg.appendChild(lab);
  const vl=el("text",{x:r.dF1>=0?x1+4:x1-4,y:yy+3,"text-anchor":r.dF1>=0?"start":"end","font-size":9.5});
  vl.textContent=(r.dF1>=0?'+':'')+(r.dF1*100).toFixed(1);vl.style.fill=cvar('--muted');svg.appendChild(vl);
 });
 document.getElementById('pf').appendChild(svg);
}

function tables(){
 const box=document.getElementById('tables');
 ["test","val"].forEach(split=>{
  let h="<h3>"+split.toUpperCase()+" accuracy (%)</h3><table><tr><th>run</th>";
  SLICES.forEach(sl=>DIMS.forEach(dm=>h+=`<th>${sl}·${dm.slice(0,4)}</th>`));h+="</tr>";
  ["hint","nohint"].forEach(sw=>FR.slice().reverse().forEach(f=>{
   h+=`<tr><td>${sw} ${f}%</td>`;SLICES.forEach(sl=>DIMS.forEach(dm=>{
    const c=DATA.runs[sw+":"+f][split][sl+":"+dm];h+=`<td>${c&&c.acc!=null?(c.acc*100).toFixed(1):'–'}</td>`;}));h+="</tr>";}));
  h+="</table>";box.innerHTML+=h;
 });
}

function render(){document.getElementById('lc_test').innerHTML='';document.getElementById('lc_val').innerHTML='';
 document.getElementById('tiles').innerHTML='';document.getElementById('pf').innerHTML='';document.getElementById('tables').innerHTML='';
 tiles();buildLC('lc_test','test');buildLC('lc_val','val');perField();tables();
 // shade val section
 document.getElementById('lc_val').style.opacity=.9;}
function tgl(){const r=document.documentElement;const cur=r.getAttribute('data-theme');
 r.setAttribute('data-theme',cur==='dark'?'light':'dark');render();}
render();
</script></body></html>"""

out = HTML.replace("__DATA__", json.dumps(d))
open(os.path.join(HERE, "..", "report.html"), "w").write(out)
print("wrote report.html (", len(out), "bytes )")
