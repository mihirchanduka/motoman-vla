from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)

LABELS = [
    ("outputs/train/cotiny_stack3/", "CoTiny v1 · L1 head"),
    ("outputs/train/cotiny_flow_stack3/", "flow head"),
    ("outputs/train/cotiny_flow_noidle_joint/", "no-idle · joint FT"),
    ("outputs/train/cotiny_flow_noidle/", "no-idle · head only"),
]
EP_RE = re.compile(r"^\[(\d+)\] seed=(\d+) '([^']*)': success=(\w+) stage=(\d+) first_lift=(\w+) grounded=(\w+) "
                   r"empty_closes=(\d+)")


def short(lab: str) -> str:
    m = re.match(r"(SmolVLA|CoTiny) · DAgger r(\d+)", lab)
    if m and lab.endswith("from cube 2"):
        return f"r{m.group(2)} cube2"
    if m:
        return ("Smol r" if m.group(1) == "SmolVLA" else "DAgger r") + m.group(2)
    if lab.startswith("infer · "):
        return lab[8:]
    return {"SmolVLA · base": "Smol", "CoTiny v1 · L1 head": "v1 L1", "no-idle · head only": "head-only",
            "no-idle · joint FT": "joint FT", "flow head": "flow"}.get(lab, lab[:9])


VARIANTS = {"A_base": "base", "B_replan4": "replan 4", "C_head2": "head every 2", "D_gripconfirm": "grip confirm",
            "E_median5": "median of 5", "F_combo": "winners combined",
            "G_cube2": "best opts · from cube 2"}


def label(path: str) -> str:
    m = re.search(r"_infer_(\w+?)\.json$", path)
    if m:
        return "infer · " + VARIANTS.get(m.group(1), m.group(1))
    m = re.search(r"cotiny_dagger/round(\d+)_train/stack_eval_stack3_cdagger_r\d+_x\d+\.json$", path)
    if m:
        return f"CoTiny · DAgger r{m.group(1)} · from cube 2"
    m = re.search(r"cotiny_dagger/round(\d+)_", path)
    if m:
        return f"CoTiny · DAgger r{m.group(1)}"
    m = re.search(r"dagger_stack3/round(\d+)_", path)
    if m:
        return f"SmolVLA · DAgger r{m.group(1)}"
    if "smolvla_stack3_small" in path:
        return "SmolVLA · base"
    for pre, lab in LABELS:
        if path.startswith(pre):
            return lab
    return Path(path).parent.name


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def jsonl(p):
    out = []
    try:
        for line in Path(p).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    except Exception:
        pass
    return out


def running_cmds() -> list[str]:
    try:
        r = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=5)
        return [l for l in r.stdout.splitlines() if "python" in l and ("cotiny_" in l or "stack_" in l)]
    except Exception:
        return []


def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        n, u, mu, mt, t = [x.strip() for x in r.stdout.strip().split(",")]
        return {"name": n, "util": int(u), "mem_used": int(mu), "mem_total": int(mt), "temp": int(t)}
    except Exception:
        return None


def status():
    cmds = running_cmds()
    train_cmd = next((c for c in cmds if "cotiny_train.py" in c), None)
    eval_cmd = next((c for c in cmds if "stack_eval.py" in c), None)
    dagger_cmd = next((c for c in cmds if "cotiny_dagger.py" in c), None)


    runs = []
    for p in glob.glob("outputs/train/*/train_log.jsonl") + glob.glob("outputs/cotiny_dagger/*/train_log.jsonl"):
        if "aborted" in p:
            continue
        runs.append((os.path.getmtime(p), p))
    runs.sort()
    cur = None
    if runs:
        mt, p = runs[-1]
        rows = jsonl(p)
        total = None
        if train_cmd:
            m = re.search(r"--steps (\d+)", train_cmd)
            total = int(m.group(1)) if m else None
        if total is None:
            total = 1500 if "cotiny_dagger" in p else (rows[-1]["step"] if rows else None)
        step_every = max(1, len(rows) // 400)
        cur = {"path": p, "label": label(p), "running": bool(train_cmd) and time.time() - mt < 300,
               "updated": mt, "total": total,
               "rows": [{k: r.get(k) for k in ("step", "action_l1", "lm", "s_per_step")} for r in rows[::step_every]],
               "last": rows[-1] if rows else None}


    evals = []
    for p in glob.glob("outputs/**/stack_eval_stack3_*.json", recursive=True):
        if re.search(r"/(step_\d+|checkpoints/\d+)/", p):
            continue
        s = read_json(p)
        if not s or s.get("episodes", 0) < 10:
            continue
        evals.append({"label": label(p), "short": short(label(p)), "path": p, "mtime": os.path.getmtime(p), "episodes": s["episodes"],
                      "towers": round(s["success"] * s["episodes"]), "mean_stage": s["mean_stage"],
                      "lifted": s["lifted_any"], "grounded": s["grounded"], "empty": s["empty_closes_per_ep"],
                      "stage_hist": s.get("stage_hist"), "failures": s.get("failures")})
    evals.sort(key=lambda e: e["mtime"])


    live = None
    logs = glob.glob("outputs/cotiny_dagger/round*_eval.log") + glob.glob("outputs/train/*/eval.log")
    if logs:
        p = max(logs, key=os.path.getmtime)
        if eval_cmd or time.time() - os.path.getmtime(p) < 1800:
            eps = []
            for line in Path(p).read_text(errors="replace").splitlines():
                m = EP_RE.match(line)
                if m:
                    eps.append({"n": int(m.group(1)), "instr": m.group(3), "success": m.group(4) == "True",
                                "stage": int(m.group(5)), "lift": m.group(6) != "None", "grounded": m.group(7) == "True",
                                "empty": int(m.group(8))})
            live = {"path": p, "label": label(p), "running": bool(eval_cmd), "episodes": eps, "total": 20}


    st = read_json("outputs/cotiny_dagger/state.json")
    rounds = []
    for p in sorted(glob.glob("outputs/cotiny_dagger/round*_rollouts.json")):
        s = (read_json(p) or {}).get("summary")
        if s:
            rounds.append(s)
    prog = None
    if st and st.get("step") == "rollout":
        prog_rows = jsonl(f"outputs/cotiny_dagger/round{st['round']}_progress.jsonl")
        prog = {"round": st["round"], "done": len(prog_rows), "total": 40,
                "kept": sum(r.get("kept_frames", 0) > 0 for r in prog_rows)}
    phase = "idle"
    if train_cmd:
        phase = "training"
    elif eval_cmd:
        phase = "evaluating"
    elif dagger_cmd:
        phase = "DAgger rollouts"
    try:
        tail = Path("logs/cotiny_dagger.log").read_text(errors="replace").splitlines()
        tail = [l for l in tail if l.strip() and "falling back" not in l and "Loading weights" not in l][-14:]
    except Exception:
        tail = []
    return {"now": time.time(), "phase": phase, "dagger_running": bool(dagger_cmd), "gpu": gpu(), "train": cur,
            "evals": evals, "live_eval": live, "dagger": {"state": st, "rounds": rounds, "rollout_progress": prog},
            "log_tail": tail}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CoTiny Training</title>
<style>
:root{color-scheme:light;--bg:#f4f3f0;--surface:#fcfcfb;--line:#e4e2dc;--grid:#ecebe6;--text:#0b0b0b;--text2:#52514e;--muted:#8a8984;
--s1:#2a78d6;--s2:#eb6834;--good:#0e7a3e;--good-bg:#e3f3e9;--warn:#9a6a00;--warn-bg:#fbf0d6;--bad:#b42727;--bad-bg:#fbe5e5;}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#121211;--surface:#1a1a19;--line:#2c2c2a;--grid:#242422;
--text:#f0efec;--text2:#c3c2b7;--muted:#8d8c86;--s1:#3987e5;--s2:#d95926;--good:#5cc98a;--good-bg:#173323;--warn:#e0b44f;--warn-bg:#33290f;--bad:#ef7b7b;--bad-bg:#3a1a1a;}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#121211;--surface:#1a1a19;--line:#2c2c2a;--grid:#242422;--text:#f0efec;--text2:#c3c2b7;--muted:#8d8c86;
--s1:#3987e5;--s2:#d95926;--good:#5cc98a;--good-bg:#173323;--warn:#e0b44f;--warn-bg:#33290f;--bad:#ef7b7b;--bad-bg:#3a1a1a;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 40px}
header{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:16px}
h1{font-size:20px;margin:0;font-weight:650}h2{font-size:14px;margin:0 0 10px;font-weight:600}
.sub{color:var(--text2);font-size:13px}.muted{color:var(--muted)}
.pill{display:inline-flex;align-items:center;gap:6px;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600;background:var(--good-bg);color:var(--good)}
.pill.idle{background:var(--line);color:var(--text2)}.dot{width:7px;height:7px;border-radius:50%;background:currentColor}
.grid{display:grid;gap:14px;grid-template-columns:repeat(12,1fr)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-width:0}
.c3{grid-column:span 3}.c4{grid-column:span 4}.c5{grid-column:span 5}.c6{grid-column:span 6}.c7{grid-column:span 7}.c8{grid-column:span 8}.c12{grid-column:span 12}
@media (max-width:860px){.c3,.c4,.c5,.c6,.c7,.c8{grid-column:span 12}}
.tile .k{font-size:12px;color:var(--text2)}.tile .v{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums;margin-top:2px}
.tile .d{font-size:12px;color:var(--muted)}
.bar{height:6px;border-radius:3px;background:var(--line);overflow:hidden;margin-top:8px}.bar>i{display:block;height:100%;background:var(--s1);border-radius:3px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}
th{text-align:left;font-weight:600;color:var(--text2);font-size:12px;padding:6px 8px;border-bottom:1px solid var(--line)}
td{padding:6px 8px;border-bottom:1px solid var(--grid)}td.n,th.n{text-align:right}td.fail{font-size:12px;color:var(--muted,#888)}
tr.best td{font-weight:650}
.eps{display:grid;grid-template-columns:repeat(auto-fill,minmax(34px,1fr));gap:6px}
.ep{height:34px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:650;border:1px solid var(--line);color:var(--text2);cursor:default}
.ep.s2{background:var(--good-bg);color:var(--good);border-color:transparent}.ep.s1{background:var(--warn-bg);color:var(--warn);border-color:transparent}
.ep.s0{background:var(--bad-bg);color:var(--bad);border-color:transparent}.ep.todo{border-style:dashed;color:var(--muted)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--text2);margin-top:8px}.legend span{display:inline-flex;gap:6px;align-items:center}
.sw{width:10px;height:10px;border-radius:3px;display:inline-block}
pre{margin:0;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--text2);white-space:pre-wrap;word-break:break-word;max-height:260px;overflow:auto}
svg text{fill:var(--muted);font-size:11px}.chart{position:relative}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12px;
box-shadow:0 4px 14px rgba(0,0,0,.12);white-space:nowrap;display:none;color:var(--text)}
.theme{margin-left:auto;background:var(--surface);border:1px solid var(--line);color:var(--text2);border-radius:8px;padding:4px 10px;font:inherit;font-size:12px;cursor:pointer}
</style></head>
<body><main>
<header><h1>CoTiny stacking · training</h1><span id="phase" class="pill idle">…</span><span class="sub" id="updated"></span>
<button class="theme" id="theme" type="button">Theme</button></header>
<div class="grid">
  <div class="card tile c3"><div class="k">Current run</div><div class="v" id="t-run">–</div><div class="d" id="t-run-d"></div></div>
  <div class="card tile c3"><div class="k">Training progress</div><div class="v" id="t-step">–</div><div class="d" id="t-eta"></div><div class="bar"><i id="t-bar" style="width:0"></i></div></div>
  <div class="card tile c3"><div class="k">Best towers (eval, /20)</div><div class="v" id="t-best">–</div><div class="d" id="t-best-d"></div></div>
  <div class="card tile c3"><div class="k">GPU</div><div class="v" id="t-gpu">–</div><div class="d" id="t-gpu-d"></div></div>

  <div class="card c7"><h2>Action loss · <span id="loss-run" class="muted"></span></h2><div class="chart" id="c-loss"></div></div>
  <div class="card c5"><h2>Towers per eval (20 episodes)</h2><div class="chart" id="c-towers"></div></div>

  <div class="card c7"><h2>Eval history</h2><table id="evals"></table></div>
  <div class="card c5"><h2>Live eval · <span id="live-lab" class="muted">none running</span></h2><div class="eps" id="eps"></div>
    <div class="legend"><span><i class="sw" style="background:var(--good-bg);outline:1px solid var(--good)"></i>tower</span>
    <span><i class="sw" style="background:var(--warn-bg);outline:1px solid var(--warn)"></i>1 cube placed</span>
    <span><i class="sw" style="background:var(--bad-bg);outline:1px solid var(--bad)"></i>none placed</span></div>
    <div class="sub" id="live-sum" style="margin-top:8px"></div></div>

  <div class="card c7"><h2>DAgger rounds</h2><table id="dagger"></table><div class="sub" id="dag-prog" style="margin-top:8px"></div></div>
  <div class="card c5"><h2>Pipeline log</h2><pre id="log"></pre></div>
</div></main>
<script>
const $=id=>document.getElementById(id);
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
try{const t=localStorage.getItem('theme');if(t)document.documentElement.dataset.theme=t}catch(e){}
$('theme').onclick=()=>{const d=document.documentElement;const cur=d.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');
 d.dataset.theme=cur==='dark'?'light':'dark';try{localStorage.setItem('theme',d.dataset.theme)}catch(e){};if(window._last)render(window._last)};
const fmtDur=s=>{if(!isFinite(s)||s<0)return'–';const h=Math.floor(s/3600),m=Math.round(s%3600/60);return h?`${h} h ${m} min`:`${m} min`};
const ago=t=>{const s=Date.now()/1000-t;return s<90?`${Math.round(s)} s ago`:s<5400?`${Math.round(s/60)} min ago`:`${(s/3600).toFixed(1)} h ago`};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function lineChart(el,pts,{xlab,ylab,color}){ // pts [{x,y,raw}] ; smoothed line + faint raw, crosshair tooltip
  const W=el.clientWidth||600,H=230,m={l:44,r:12,t:10,b:28};
  if(!pts.length){el.innerHTML='<div class="sub">no data yet</div>';return}
  const xs=pts.map(p=>p.x),ys=pts.map(p=>p.y);const x0=Math.min(...xs),x1=Math.max(...xs,x0+1);
  const lo=Math.min(...ys),hi=Math.max(...ys);const pad=(hi-lo)*.08||.01;const y0=Math.max(0,lo-pad),y1=hi+pad;
  const X=x=>m.l+(x-x0)/(x1-x0)*(W-m.l-m.r),Y=y=>m.t+(1-(y-y0)/(y1-y0))*(H-m.t-m.b);
  const k=Math.max(3,Math.round(pts.length/12));const sm=pts.map((p,i)=>{const a=pts.slice(Math.max(0,i-k+1),i+1);return{x:p.x,y:a.reduce((s,q)=>s+q.y,0)/a.length,raw:p.y}});
  const ticks=4,grid=[];for(let i=0;i<=ticks;i++){const v=y0+(y1-y0)*i/ticks;grid.push(`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${css('--grid')}"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${v.toFixed(3)}</text>`)}
  const xt=[];for(let i=0;i<=4;i++){const v=x0+(x1-x0)*i/4;xt.push(`<text x="${X(v)}" y="${H-8}" text-anchor="middle">${Math.round(v)}</text>`)}
  const path=a=>a.map((p,i)=>(i?'L':'M')+X(p.x).toFixed(1)+' '+Y(p.y).toFixed(1)).join('');
  el.innerHTML=`<svg width="${W}" height="${H}" role="img" aria-label="${ylab} by ${xlab}">${grid.join('')}${xt.join('')}
   <path d="${path(pts)}" fill="none" stroke="${color}" stroke-opacity=".22" stroke-width="1"/>
   <path d="${path(sm)}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>
   <line id="xh" y1="${m.t}" y2="${H-m.b}" stroke="${css('--muted')}" stroke-dasharray="3 3" visibility="hidden"/>
   <circle id="xd" r="4" fill="${color}" stroke="${css('--surface')}" stroke-width="2" visibility="hidden"/>
   <rect x="${m.l}" y="${m.t}" width="${W-m.l-m.r}" height="${H-m.t-m.b}" fill="transparent"/></svg><div class="tip"></div>`;
  const svg=el.querySelector('svg'),tip=el.querySelector('.tip'),xh=svg.querySelector('#xh'),xd=svg.querySelector('#xd');
  svg.onmousemove=ev=>{const r=svg.getBoundingClientRect(),mx=ev.clientX-r.left;let b=sm[0];for(const p of sm)if(Math.abs(X(p.x)-mx)<Math.abs(X(b.x)-mx))b=p;
    xh.setAttribute('x1',X(b.x));xh.setAttribute('x2',X(b.x));xh.setAttribute('visibility','visible');xd.setAttribute('cx',X(b.x));xd.setAttribute('cy',Y(b.y));xd.setAttribute('visibility','visible');
    tip.style.display='block';tip.innerHTML=`<b>${xlab} ${b.x}</b><br>${ylab} ${b.raw.toFixed(4)} <span class="muted">(smoothed ${b.y.toFixed(4)})</span>`;
    const tx=Math.min(X(b.x)+12,W-170);tip.style.left=tx+'px';tip.style.top='8px'};
  svg.onmouseleave=()=>{tip.style.display='none';xh.setAttribute('visibility','hidden');xd.setAttribute('visibility','hidden')};
}
function barChart(el,rows){ // rows [{label,v,best}] vertical bars, value labels on top
  const W=el.clientWidth||400,H=230,m={l:28,r:8,t:18,b:28};if(!rows.length){el.innerHTML='<div class="sub">no evals yet</div>';return}
  const top=Math.max(5,...rows.map(r=>r.v));const bw=Math.min(46,(W-m.l-m.r)/rows.length-10);
  const X=i=>m.l+(i+.5)*(W-m.l-m.r)/rows.length,Y=v=>m.t+(1-v/top)*(H-m.t-m.b);
  let g='';for(let v=0;v<=top;v+=Math.ceil(top/4)){g+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${css('--grid')}"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${v}</text>`}
  rows.forEach((r,i)=>{const h=Math.max(0,Y(0)-Y(r.v));const x=X(i)-bw/2,y=Y(r.v);
    g+=`<path d="M${x} ${Y(0)}V${y+Math.min(4,h)}Q${x} ${y} ${x+4} ${y}H${x+bw-4}Q${x+bw} ${y} ${x+bw} ${y+Math.min(4,h)}V${Y(0)}Z" fill="${css('--s1')}" fill-opacity="${r.best?1:.55}"><title>${esc(r.label)}: ${r.v} towers</title></path>
    <text x="${X(i)}" y="${y-5}" text-anchor="middle" style="fill:${css('--text')};font-weight:600">${r.v}</text>
    <text x="${X(i)}" y="${H-m.b+16}" text-anchor="middle">${esc(r.short)}</text>`});
  el.innerHTML=`<svg width="${W}" height="${H}" role="img" aria-label="towers built per eval">${g}</svg>`;
}
function render(s){
  window._last=s;
  const ph=$('phase');ph.className='pill'+(s.phase==='idle'?' idle':'');ph.innerHTML=`<i class="dot"></i>${s.phase}`;
  $('updated').textContent='updated '+new Date(s.now*1000).toLocaleTimeString();
  const t=s.train;
  if(t){$('t-run').textContent=t.label;$('t-run-d').textContent=(t.running?'training · ':'finished · ')+'log '+ago(t.updated);
    const st=t.last?t.last.step:0;$('t-step').textContent=t.total?`${st} / ${t.total}`:st;$('t-bar').style.width=(t.total?100*st/t.total:0)+'%';
    const sps=t.rows.length>1?(()=>{const a=t.rows[Math.max(0,t.rows.length-8)],b=t.rows[t.rows.length-1];return b.step>a.step?(b.s_per_step):null})():null;
    $('t-eta').textContent=t.running&&t.total&&t.last?`≈ ${fmtDur((t.total-st)*(t.last.s_per_step||1.5))} left · loss ${(+t.last.action_l1).toFixed(3)}`:(t.last?`final loss ${(+t.last.action_l1).toFixed(3)}`:'');
    $('loss-run').textContent=t.label;lineChart($('c-loss'),t.rows.filter(r=>r.action_l1!=null).map(r=>({x:r.step,y:+r.action_l1})),{xlab:'step',ylab:'action loss',color:css('--s1')});}
  const ev=s.evals;const best=ev.reduce((a,e)=>!a||e.towers>a.towers||(e.towers===a.towers&&e.mean_stage>a.mean_stage)?e:a,null);
  if(best){$('t-best').textContent=best.towers;$('t-best-d').textContent=`${best.label} · ${best.mean_stage.toFixed(2)} cubes placed/ep`}
  const g=s.gpu;if(g){$('t-gpu').textContent=g.util+'%';$('t-gpu-d').textContent=`${(g.mem_used/1024).toFixed(1)} / ${(g.mem_total/1024).toFixed(1)} GB · ${g.temp} °C`}
  barChart($('c-towers'),ev.map(e=>({label:e.label,short:e.short,v:e.towers,best:e===best})));
  $('evals').innerHTML='<tr><th>Model</th><th class="n">Towers</th><th class="n">Placed/ep</th><th class="n">Lifts</th><th class="n">Right cube (of lifts)</th><th class="n">Empty closes/ep</th><th>Top failures</th></tr>'+
    ev.map(e=>`<tr class="${e===best?'best':''}"><td>${esc(e.label)}</td><td class="n">${e.towers}/${e.episodes}</td><td class="n">${e.mean_stage.toFixed(2)}</td><td class="n">${Math.round(e.lifted*100)}%</td><td class="n">${e.lifted?Math.round(100*e.grounded/e.lifted)+'%':'–'}</td><td class="n">${e.empty.toFixed(2)}</td><td class="fail">${e.failures?Object.entries(e.failures).sort((a,b)=>b[1]-a[1]).slice(0,3).map(([k,v])=>esc(k.replace(/_/g,' '))+' '+v).join(' · '):'–'}</td></tr>`).join('');
  const L=s.live_eval;
  if(L){$('live-lab').textContent=L.label+(L.running?' (running)':' (finished)');const d=L.episodes;let h='';
    for(let i=1;i<=L.total;i++){const e=d.find(x=>x.n===i);h+=e?`<div class="ep s${e.success?2:Math.min(e.stage,1)}" title="${esc(`#${i} ${e.instr}\nstage ${e.stage}${e.success?' · tower built':''} · lifted ${e.lift?'yes':'no'} · empty closes ${e.empty}`)}">${e.success?'T':e.stage}</div>`:`<div class="ep todo">${i}</div>`}
    $('eps').innerHTML=h;const n=d.length;$('live-sum').textContent=n?`${n}/${L.total} done · towers ${d.filter(e=>e.success).length} · placed ≥1 ${d.filter(e=>e.stage>=1).length} · lifted ${d.filter(e=>e.lift).length} · empty closes/ep ${(d.reduce((a,e)=>a+e.empty,0)/n).toFixed(2)}`:'starting…'}
  else{$('live-lab').textContent='none running';$('eps').innerHTML='';$('live-sum').textContent=''}
  const D=s.dagger;
  $('dagger').innerHTML='<tr><th>Round</th><th class="n">Plannable</th><th class="n">Solo towers</th><th class="n">Kept eps</th><th class="n">Takeovers after cube 1</th><th>Top triggers</th></tr>'+
    D.rounds.map(r=>{const tr=Object.entries(r.triggers||{}).sort((a,b)=>b[1]-a[1]).slice(0,3).map(([k,v])=>`${k} ${v}`).join(', ');
      return `<tr><td>r${r.round}</td><td class="n">${r.plannable}</td><td class="n">${r.policy_success}</td><td class="n">${r.kept_episodes}</td><td class="n">${(r.stage_at_trigger||{})['1']||0}</td><td>${esc(tr)}</td></tr>`}).join('');
  const st=D.state,p=D.rollout_progress;
  $('dag-prog').textContent=st?(`state: round ${st.round}, step "${st.step}"`+(p?` · rollouts ${p.done}/${p.total} (${p.kept} kept)`:'')+(s.dagger_running?'':' · DAgger process not running')):'';
  $('log').textContent=s.log_tail.join('\n');
}
async function tick(){try{const r=await fetch('/api/status',{cache:'no-store'});render(await r.json())}catch(e){$('updated').textContent='server unreachable'}}
tick();setInterval(tick,10000);addEventListener('resize',()=>window._last&&render(window._last));
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            body, ctype = json.dumps(status()).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    print(f"dashboard: http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
