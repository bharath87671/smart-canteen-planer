"""FR-05 manager-facing dashboard: one self-contained HTML file (no server, no internet needed)."""
import base64
import json
import pandas as pd

from .config import items_frame
from .distribution import ppf
from .metrics import md_table
from .paths import OUT, FIG, ensure_dirs
from .planner import load_events, event_flag_for


def _img(name):
    p = FIG / name
    if not p.exists():
        return ""
    return f'<img alt="{name}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def _table(df, fmt="{:,.1f}"):
    h = "".join(f"<th>{c}</th>" for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        body += "<tr>" + "".join(
            f"<td>{fmt.format(v) if isinstance(v, float) else v}</td>" for v in r.values) + "</tr>"
    return f"<div class='scroll'><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>"


def build(ledger, cfg, bundle, date, ev_result, path=None):
    ensure_dirs()
    glm = bundle["glm"]
    it = items_frame(cfg)
    cal = load_events()
    auto_ev = event_flag_for(date, cal)
    scen = {}
    for ev in (0, 1):
        for rain in (0, 1):
            for dtp in ("regular", "exam", "half_day"):
                from .planner import scenario_rows
                rows = scenario_rows(cfg, date, ev, rain, dtp)
                mu = glm.predict_mu(rows)
                for k, r in rows.iterrows():
                    scen[f"{r.item_id}|{ev}|{rain}|{dtp}"] = round(float(mu[k]), 3)
    data = dict(
        items=[dict(item_id=i, name=r.item_name, price=float(r.price), unit_cost=float(r.unit_cost),
                    salvage=float(r.salvage_value), penalty=float(r.shortage_penalty),
                    cap=int(r.max_safe_batch), shelf=float(r.shelf_life_hours),
                    phi=round(float(glm.phi_[i]), 4)) for i, r in it.iterrows()],
        scen=scen, auto_ev=int(auto_ev), interval=cfg["forecast_interval"], currency=cfg["currency"],
        date=str(pd.Timestamp(date).date()), team=cfg["team_id"], version=bundle["version"])
    res = ev_result
    sim = res["sim"].round(1)
    results = res["results"].round(2)
    unc = ledger[ledger.usable]
    recon = ledger.recon_status.value_counts().rename_axis("status").reset_index(name="rows")
    cens = (unc.groupby("item_id").censored.agg(["size", "sum", "mean"])
            .rename(columns={"size": "rows", "sum": "sold_out_rows", "mean": "sold_out_share"}).reset_index())
    cens["sold_out_share"] = (100 * cens.sold_out_share).round(1).astype(str) + "%"
    html = TEMPLATE.replace("__DATA__", json.dumps(data)) \
        .replace("__TEAM__", cfg["team_id"]).replace("__DATE__", data["date"]) \
        .replace("__VERSION__", bundle["version"]).replace("__CUR__", cfg["currency"]) \
        .replace("__POLICY_TABLE__", _table(sim)) \
        .replace("__RESULTS_TABLE__", _table(results, "{:,.2f}")) \
        .replace("__RECON_TABLE__", _table(recon)) \
        .replace("__CENS_TABLE__", _table(cens)) \
        .replace("__FIG4__", _img("fig4_holdout_forecast.png")) \
        .replace("__FIG5__", _img("fig5_policy_costs.png")) \
        .replace("__DSRC__", res["dsrc"]).replace("__NDAYS__", str(res["n_days"]))
    path = path or (OUT / "manager_dashboard.html")
    path.write_text(html, encoding="utf-8")
    return path


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smart Canteen Planner - __TEAM__</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1f2933;--mute:#617080;--line:#e2e5e9;--acc:#1f6f6b;--warn:#b45309;--bad:#b42318;--ok:#17803d}
@media (prefers-color-scheme:dark){:root{--bg:#14181c;--card:#1c2228;--ink:#e6eaee;--mute:#93a1ae;--line:#2d3640;--acc:#5fc4bd;--warn:#f0a35b;--bad:#ff7b72;--ok:#56d364}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:22px;margin:0 0 2px}h2{font-size:16px;margin:0 0 10px}
.sub{color:var(--mute);margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:16px}
.controls{display:flex;flex-wrap:wrap;gap:18px;align-items:end}
.controls label{display:flex;flex-direction:column;font-size:12px;color:var(--mute);gap:4px}
select,input[type=number],input[type=text]{background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font:inherit}
input[type=range]{accent-color:var(--acc)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-size:12px;color:var(--mute);font-weight:600}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line)}
.warn{color:var(--warn)}.bad{color:var(--bad)}.ok{color:var(--ok)}.mute{color:var(--mute)}
.bar{height:8px;background:var(--line);border-radius:4px;position:relative;min-width:120px}
.bar i{position:absolute;top:0;height:8px;background:var(--acc);opacity:.35;border-radius:4px}
.bar b{position:absolute;top:-3px;width:3px;height:14px;background:var(--acc)}
img{max-width:100%;height:auto;border-radius:6px}
button{background:var(--acc);color:#fff;border:0;border-radius:6px;padding:8px 14px;font:inherit;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
details summary{cursor:pointer;font-weight:600}
</style></head><body><main>
<h1>Smart Canteen Prep Planner</h1>
<div class="sub">Team __TEAM__ &middot; model __VERSION__ &middot; advice for <b id="d"></b></div>

<div class="card"><h2>1. Tomorrow's conditions</h2>
<div class="controls">
<label>Event on campus<select id="ev"><option value="1">Event (planned / held)</option><option value="0">No event / cancelled</option></select></label>
<label>Rain<select id="rain"><option value="0">No rain</option><option value="1">Rain</option></select></label>
<label>Day type<select id="dt"><option>regular</option><option>exam</option><option>half_day</option></select></label>
<label>Shortage penalty x <span id="pmv">1.0</span><input id="pm" type="range" min="0" max="4" step="0.25" value="1"></label>
<label>Perishability / waste-cost x <span id="wmv">1.0</span><input id="wm" type="range" min="0.5" max="3" step="0.25" value="1"></label>
</div></div>

<div class="card"><h2>2. Recommended quantity, uncertainty and your override</h2>
<div class="scroll"><table id="rec"><thead><tr>
<th>Item</th><th>Forecast mean</th><th id="ih">Interval</th><th>Range</th><th>Recommended</th><th>Safe max</th>
<th>Expected leftover</th><th>Expected unmet</th><th>Expected cost</th><th>Your quantity</th><th>Cost at yours</th><th>Status</th></tr></thead>
<tbody></tbody></table></div>
<p class="mute" style="margin:10px 0">Expected cost in __CUR__ = leftover x (unit cost - salvage) + unmet x (margin + shortage penalty). Leave "Your quantity" blank to accept the recommendation. Quantities above the safe batch limit are refused (food-safety / stock-life constraint).</p>
<div class="controls"><label style="flex:1;min-width:240px">Reason for override (required if you changed anything)<input id="reason" type="text" placeholder="e.g. Department lunch booked for 40 people"></label>
<button id="dl">Download overrides.json</button></div>
<div id="msg" class="warn" style="margin-top:8px"></div></div>

<div class="card"><h2>3. How much could this save? (policy simulation, FR-04)</h2>
__POLICY_TABLE__
<p class="mute">Horizon: __NDAYS__ service days of holdout. Demand used: __DSRC__. Policies: P1 manager as recorded, P2 rolling baseline + buffer, P3 model + newsvendor quantile. See outputs/savings_report.md for assumptions.</p>
__FIG5__</div>

<div class="card"><h2>4. Forecast accuracy on unseen days</h2>
__RESULTS_TABLE__
<p class="mute">MAE/RMSE/WAPE/bias are against demand used for scoring; *_uncensored_rows use only days that did not sell out (observed sales = true demand there).</p>
__FIG4__</div>

<div class="card"><h2>5. Data health</h2>
<details open><summary>Inventory reconciliation (prepared = sold + leftover + documented disposal)</summary>__RECON_TABLE__</details>
<details style="margin-top:10px"><summary>Sold-out days hide true demand (censoring)</summary>__CENS_TABLE__</details></div>

<div class="card"><h2>Limits</h2><ul>
<li>No automated food-safety judgements. Recommendations never exceed the safe batch limit and leftovers are never carried over.</li>
<li>Unmet demand is assumed lost; savings are estimates over a short horizon, not a guarantee.</li>
<li>Rain, event and day type are inputs you choose; use the forecast, not hindsight.</li>
</ul></div>

<script>
const D=__DATA__;
function lgamma(z){const g=7,c=[0.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];
 if(z<0.5)return Math.log(Math.PI/Math.sin(Math.PI*z))-lgamma(1-z);z-=1;let x=c[0];for(let i=1;i<g+2;i++)x+=c[i]/(z+i);const t=z+g+0.5;
 return 0.5*Math.log(2*Math.PI)+(z+0.5)*Math.log(t)-t+Math.log(x);}
function pmfArr(mu,phi,K){const p=new Array(K+1);
 if(phi<=1.0005){for(let k=0;k<=K;k++)p[k]=Math.exp(k*Math.log(mu)-mu-lgamma(k+1));}
 else{const n=mu/(phi-1),pp=1/phi;for(let k=0;k<=K;k++)p[k]=Math.exp(lgamma(k+n)-lgamma(n)-lgamma(k+1)+n*Math.log(pp)+k*Math.log(1-pp));}
 return p;}
function quant(p,tau){let c=0;for(let k=0;k<p.length;k++){c+=p[k];if(c>=tau)return k;}return p.length-1;}
function exp(p,q){let w=0,s=0;for(let k=0;k<p.length;k++){if(k<q)w+=(q-k)*p[k];else s+=(k-q)*p[k];}return [w,s];}
const $=id=>document.getElementById(id);
$('d').textContent=D.date;$('ev').value=String(D.auto_ev);
const lo=(1-D.interval)/2;$('ih').textContent=Math.round(D.interval*100)+'% interval';
const tb=document.querySelector('#rec tbody');
D.items.forEach(it=>{const tr=document.createElement('tr');tr.id='r_'+it.item_id;
 tr.innerHTML=`<td>${it.name}</td><td class=m></td><td class=iv></td><td><div class=bar><i></i><b></b></div></td><td class=q><b></b></td><td>${it.cap}</td><td class=w></td><td class=s></td><td class=c></td>
 <td><input type=number min=0 step=1 style="width:84px" class=ov></td><td class=oc></td><td class=st></td>`;tb.appendChild(tr);});
const f=(x,d=0)=>x.toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d});
let cur=[];
function render(){
 const ev=$('ev').value,rain=$('rain').value,dt=$('dt').value,pm=+$('pm').value,wm=+$('wm').value;
 $('pmv').textContent=pm.toFixed(2);$('wmv').textContent=wm.toFixed(2);$('msg').textContent='';
 let tot=0,totc=0;cur=[];
 D.items.forEach(it=>{
  const mu=D.scen[`${it.item_id}|${ev}|${rain}|${dt}`],K=Math.ceil(mu+12*Math.sqrt(Math.max(it.phi,1)*mu)+60+it.cap*0);
  const p=pmfArr(mu,it.phi,Math.max(K,it.cap+40));
  const over=(it.unit_cost-it.salvage)*wm,under=(it.price-it.unit_cost)+it.penalty*pm,cr=under/(under+over);
  let q=quant(p,cr),capped=q>it.cap;q=Math.min(q,it.cap);
  const [w,s]=exp(p,q),cost=w*over+s*under,l=quant(p,lo),h=quant(p,1-lo);
  const tr=$('r_'+it.item_id);
  tr.querySelector('.m').textContent=f(mu,1);tr.querySelector('.iv').textContent=l+' - '+h;
  const mx=Math.max(h*1.25,it.cap*0.0+h+10),pct=v=>(100*v/mx)+'%';
  const i=tr.querySelector('.bar i');i.style.left=pct(l);i.style.width=(100*(h-l)/mx)+'%';tr.querySelector('.bar b').style.left=pct(q);
  tr.querySelector('.q b').textContent=q+(capped?' (capped)':'');
  tr.querySelector('.w').textContent=f(w,1);tr.querySelector('.s').textContent=f(s,1);tr.querySelector('.c').textContent=f(cost,0);
  const ov=tr.querySelector('.ov');const v=ov.value===''?null:Number(ov.value);
  let st='',oc='',final=q;
  if(v!==null){ if(!Number.isInteger(v)||v<0){st='<span class=bad>whole number &ge; 0</span>';}
   else if(v>it.cap){st='<span class=bad>refused: above safe max '+it.cap+'</span>';}
   else{const [ow,os]=exp(p,v),oc2=ow*over+os*under;oc=f(oc2,0);final=v;
     const d=oc2-cost;st=v===q?'<span class=ok>same as model</span>':`<span class="${d>0?'warn':'ok'}">${d>=0?'+':''}${f(d,0)} vs model</span>`;}}
  tr.querySelector('.oc').textContent=oc;tr.querySelector('.st').innerHTML=st;
  cur.push({item_id:it.item_id,model_qty:q,override_qty:v,final_qty:final,expected_cost_model:+cost.toFixed(2)});
 });
}
['ev','rain','dt','pm','wm'].forEach(id=>$(id).addEventListener('input',render));
tb.addEventListener('input',render);
$('dl').addEventListener('click',()=>{
 const ch=cur.filter(r=>r.override_qty!==null&&r.override_qty!==r.model_qty);
 if(ch.length&&!$('reason').value.trim()){$('msg').textContent='Please give a reason for the override.';return;}
 const blob=new Blob([JSON.stringify({service_date:D.date,model_version:D.version,reason:$('reason').value.trim(),
  conditions:{event:$('ev').value,rain:$('rain').value,day_type:$('dt').value},rows:cur},null,2)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='overrides_'+D.date+'.json';a.click();});
render();
</script></main></body></html>"""
