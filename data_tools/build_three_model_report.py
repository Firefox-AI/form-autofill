"""Simple HTML report from three_model.json: one grouped-bar chart per metric
(Accuracy, Close accuracy, Macro-F1) over EN/DE/Other x N models, plus a combined
table. Self-contained; dataviz palette; light/dark."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "three_model.json")))

HTML = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Model comparison — EN/DE/other</title>
<style>
:root{--page:#f9f9f7;--surface-1:#fcfcfb;--text-primary:#0b0b0b;--text-secondary:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);--m1:#2a78d6;--m2:#eb6834;--m3:#1baf7a;--m4:#eda100;--m5:#e87ba4;}
:root[data-theme="dark"]{--page:#0d0d0d;--surface-1:#1a1a19;--text-primary:#f0efec;--text-secondary:#c3c2b7;
--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);--m1:#3987e5;--m2:#d95926;--m3:#199e70;--m4:#c98500;--m5:#d55181;}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--page:#0d0d0d;--surface-1:#1a1a19;
--text-primary:#f0efec;--text-secondary:#c3c2b7;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--m1:#3987e5;--m2:#d95926;--m3:#199e70;--m4:#c98500;--m5:#d55181;}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--text-primary);
font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:15px;line-height:1.5}
.wrap{max-width:900px;margin:0 auto;padding:28px 22px 60px}h1{font-size:23px;margin:0 0 4px}
h3{font-size:14px;margin:4px 0 2px;color:var(--text-secondary)}
p.sub{color:var(--text-secondary);margin:2px 0 14px;font-size:14px}
.toggle{float:right;font-size:13px;cursor:pointer;background:var(--surface-1);border:1px solid var(--border);border-radius:7px;padding:5px 11px;color:var(--text-primary)}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px;margin:10px 0}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:4px 0 12px;font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}.sw{width:13px;height:13px;border-radius:3px;display:inline-block}
svg{display:block;width:100%;height:auto;overflow:visible}text{fill:var(--text-secondary)}
.tick{fill:var(--muted);font-size:10px}.glab{fill:var(--text-primary);font-size:12.5px;font-weight:600}
.vlab{font-size:9.5px;fill:var(--text-primary);font-weight:600}
table{border-collapse:collapse;font-size:12.5px;width:100%;margin-top:6px;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--border);padding:4px 8px;text-align:right}th{color:var(--muted);font-weight:600}
td:first-child,th:first-child{text-align:left}
#tt{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:7px;
padding:6px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.18);opacity:0;transition:opacity .08s;z-index:9}
</style></head><body><div class="wrap">
<button class="toggle" onclick="tgl()">◐ theme</button>
<h1>Model comparison — EN / DE / other languages (test set)</h1>
<p class="sub">Same test forms for every model &mdash; hinted models on testing-ende (= testing-weakmulti3hint); the no-hint model on the hint-stripped testing-endenohint (identical forms &amp; labels). Three metrics per language slice; each model uses its own context format.</p>
<div class="legend" id="leg"></div>
<div class="card"><h3 id="t_accuracy"></h3><div id="c_accuracy"></div></div>
<div class="card"><h3 id="t_close"></h3><div id="c_close"></div></div>
<div class="card"><h3 id="t_f1"></h3><div id="c_f1"></div></div>
<div class="card"><div id="tbl"></div>
<p class="sub" style="margin-top:8px">Accuracy = exact field-type match. Close accuracy = exact, or a "close" neighbor per fieldNamesCloseDict (e.g. street-address↔address-line1). Macro-F1 = unweighted mean per-class F1 over classes present in the slice. n per slice shown in the table.<br><b>Regex heuristic</b> = the non-ML baseline (Firefox regex field-detector) read from each field's hint token; note suppressed classes (tel-*, cc-*, housenumber, …) are blanked in that token, so this slightly <i>under</i>-states the raw regex.</p></div>
</div><div id="tt"></div>
<script>
const D=__DATA__;const SL=[["en","English"],["de","German"],["other","Other languages"]];
const METRICS=[["accuracy","Accuracy (exact match)"],["close","Close accuracy (incl. close neighbors)"],["f1","Macro-F1"]];
const tt=document.getElementById('tt');
function sTT(h,x,y){tt.innerHTML=h;tt.style.opacity=1;let nx=x+14,ny=y+14;
if(nx+tt.offsetWidth>innerWidth)nx=x-tt.offsetWidth-14;tt.style.left=nx+'px';tt.style.top=ny+'px';}
function hTT(){tt.style.opacity=0}
const NS="http://www.w3.org/2000/svg";function el(n,a){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);return e}
function cv(n){return getComputedStyle(document.body).getPropertyValue(n).trim()}
const MCOL=['--m1','--m2','--m3','--m4','--m5'];
// bars = the 4 models + the non-ML regex heuristic baseline (last)
const BARS=D.models.concat(D.heuristic?[{label:"Regex heuristic (baseline)",metrics:D.heuristic}]:[]);
function legend(){document.getElementById('leg').innerHTML=BARS.map((m,i)=>
 `<span><span class="sw" style="background:var(${MCOL[i]})"></span>${m.label}</span>`).join('');}
function chart(mkey,cid){
 const W=840,H=250,L=36,R=10,T=14,B=42,iw=W-L-R,ih=H-T-B;
 const svg=el("svg",{viewBox:`0 0 ${W} ${H}`});
 const y=v=>T+ih*(1-v);
 for(let t=0;t<=5;t++){const v=t/5;svg.appendChild(el("line",{x1:L,x2:L+iw,y1:y(v),y2:y(v),stroke:cv('--grid'),"stroke-width":1}));
  const tx=el("text",{x:L-5,y:y(v)+3,"text-anchor":"end",class:"tick"});tx.textContent=(v*100).toFixed(0);svg.appendChild(tx);}
 const nG=SL.length,gW=iw/nG,nB=BARS.length,pad=gW*0.14,bW=(gW-2*pad)/nB;
 SL.forEach(([sk,slab],gi)=>{const gx=L+gi*gW;
  const gl=el("text",{x:gx+gW/2,y:H-16,"text-anchor":"middle",class:"glab"});gl.textContent=slab;svg.appendChild(gl);
  BARS.forEach((m,mi)=>{const a=m.metrics[sk][mkey];if(a==null)return;
   const bx=gx+pad+mi*bW, by=y(a), bh=y(0)-by;
   const rc=el("rect",{x:bx+1,y:by,width:bW-2,height:bh,rx:3,fill:cv(MCOL[mi])});
   rc.addEventListener('mousemove',e=>sTT(`<b>${m.label}</b><br>${slab} — ${mkey}: <b>${(a*100).toFixed(1)}%</b> (n=${m.metrics[sk].n})`,e.clientX,e.clientY));
   rc.addEventListener('mouseleave',hTT);svg.appendChild(rc);
   const vl=el("text",{x:bx+bW/2,y:by-3,"text-anchor":"middle",class:"vlab"});vl.textContent=(a*100).toFixed(0);svg.appendChild(vl);
  });
 });
 svg.appendChild(el("line",{x1:L,x2:L+iw,y1:y(0),y2:y(0),stroke:cv('--axis'),"stroke-width":1}));
 const c=document.getElementById(cid);c.innerHTML='';c.appendChild(svg);
}
function table(){
 let h="<table><tr><th>model</th>";
 SL.forEach(([k,l])=>h+=`<th>${l} acc</th><th>${l} close</th><th>${l} F1</th>`);h+="<th>n (en/de/other)</th></tr>";
 const f=v=>v!=null?(v*100).toFixed(1):'–';
 D.models.forEach(m=>{h+=`<tr><td>${m.label}</td>`;
  SL.forEach(([k,l])=>{const g=m.metrics[k];
   h+=`<td>${f(g.accuracy)}</td><td>${f(g.close)}</td><td>${f(g.f1)}</td>`;});
  h+=`<td style="color:var(--muted)">${m.metrics.en.n}/${m.metrics.de.n}/${m.metrics.other.n}</td></tr>`;});
 if(D.heuristic){const g=D.heuristic;
  h+=`<tr style="border-top:2px solid var(--axis)"><td><i>Regex heuristic (baseline, non-ML)</i></td>`;
  SL.forEach(([k,l])=>h+=`<td>${f(g[k].accuracy)}</td><td>${f(g[k].close)}</td><td>${f(g[k].f1)}</td>`);
  h+=`<td style="color:var(--muted)">${g.en.n}/${g.de.n}/${g.other.n}</td></tr>`;}
 h+="</table>";document.getElementById('tbl').innerHTML=h;
}
function render(){legend();METRICS.forEach(([k,lab])=>{document.getElementById('t_'+k).textContent=lab;chart(k,'c_'+k);});table();}
function tgl(){const r=document.documentElement;r.setAttribute('data-theme',r.getAttribute('data-theme')==='dark'?'light':'dark');render();}
render();
</script></body></html>"""
out = HTML.replace("__DATA__", json.dumps(d))
open(os.path.join(HERE, "..", "three_model_report.html"), "w").write(out)
print("wrote three_model_report.html")
