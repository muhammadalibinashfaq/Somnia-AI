import os, tempfile
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from preprocess import CLASSES, load_edf

ROOT = Path.cwd()
MODEL = str(next(ROOT.rglob("CNN_LSTM.keras"), ROOT / "model/CNN_LSTM.keras"))
SAMPLE = str(next(ROOT.rglob("test_night.npz"), ROOT / "sample/test_night.npz"))
st.set_page_config(page_title="SOMNIA AI", page_icon="🌙", layout="wide")
st.markdown("""<style>
.stApp{background:#080a1c;color:#e8e9ff}header[data-testid="stHeader"]{background:transparent}
.stApp label,.stApp label p,.stApp [data-testid="stCaptionContainer"] p{color:#c4c7f0!important}
.block-container{max-width:1180px;padding-top:2rem}
.stDownloadButton button{background:#6d5cff;border:0}.stDownloadButton button p{color:#fff}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def model():
    return tf.keras.models.load_model(MODEL, compile=False)

if not os.path.exists(MODEL):
    st.error("Model file CNN_LSTM.keras was not found in the repository.")
    st.stop()

choices = (["Held-out sample"] if os.path.exists(SAMPLE) else []) + ["Upload a recording"]
source = st.radio("Choose a recording", choices, horizontal=True)
x = y = None
if source == "Held-out sample":
    data = np.load(SAMPLE)
    x, y = data["x"], data["y"]
    st.caption("A clip from a test subject the model never saw during training.")
else:
    psg = st.file_uploader("Sleep-EDF PSG file (.edf)", type="edf")
    hyp = st.file_uploader("Expert hypnogram (.edf), optional", type="edf")
    if psg:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for f in (psg, hyp):
                if f:
                    paths.append(os.path.join(tmp, f.name))
                    Path(paths[-1]).write_bytes(f.getbuffer())
            try:
                x, y = load_edf(*paths)
            except Exception as e:
                st.error(f"Could not read this file. It needs an 'EEG Fpz-Cz' channel. ({e})")
if x is None or not len(x):
    st.stop()

with st.spinner("Scoring the night..."):
    prob = model().predict(x, batch_size=64, verbose=0)
pred = prob.argmax(1)

PAGE = r"""<!doctype html><meta charset="utf-8"><style>
*{box-sizing:border-box;margin:0}body{font-family:Inter,system-ui,sans-serif;background:#080a1c;color:#e8e9ff;padding:2px}
.panel{background:linear-gradient(160deg,#151938,#0e1129);border:1px solid #2a2f63;border-radius:20px;padding:22px;margin-bottom:16px;box-shadow:0 12px 34px #0007}
.hero{position:relative;overflow:hidden;min-height:190px;padding:34px;background:linear-gradient(115deg,#0b0f33,#2a2170 55%,#6b3fa0)}
h1{font-size:54px;letter-spacing:6px;background:linear-gradient(90deg,#fff,#b9c2ff,#ffb6d9);-webkit-background-clip:text;color:transparent}
h2{font-size:17px;margin-bottom:14px}.mut{color:#9da2d4;font-size:13px}
.moon{position:absolute;right:60px;top:38px;width:105px;height:105px;border-radius:50%;box-shadow:-26px 14px 0 0 #ffe9a8;filter:drop-shadow(0 0 22px #ffe9a8aa);animation:f 6s ease-in-out infinite}
.star{position:absolute;width:3px;height:3px;border-radius:9px;background:#fff;animation:t 3s infinite}
@keyframes f{50%{transform:translateY(10px)}}@keyframes t{50%{opacity:.15}}
.grid{display:grid;gap:16px;grid-template-columns:repeat(4,1fr);margin-bottom:16px}.grid .panel{margin:0}
.kpi b{display:block;font-size:34px;margin-top:6px}
.two{display:grid;grid-template-columns:330px 1fr;gap:16px}
#donut{width:200px;height:200px;border-radius:50%;margin:0 auto 18px;display:grid;place-items:center}
#donut div{width:146px;height:146px;border-radius:50%;background:#11142f;display:grid;place-content:center;text-align:center}
#donut b{font-size:28px}
.row{display:grid;grid-template-columns:52px 1fr 66px;gap:10px;align-items:center;margin:9px 0;font-size:13px}
.track{height:9px;background:#252a57;border-radius:9px;overflow:hidden}.track i{display:block;height:100%;border-radius:9px;transition:width .25s}
canvas{width:100%;display:block;cursor:crosshair}
button{background:linear-gradient(90deg,#6d5cff,#d45c9e);border:0;color:#fff;border-radius:30px;padding:10px 24px;font-weight:700;cursor:pointer}
input[type=range]{flex:1;accent-color:#a78bfa}.bar{display:flex;gap:14px;align-items:center;margin-top:14px}
.badge{display:inline-block;padding:6px 16px;border-radius:30px;font-weight:700;margin:0 8px 12px 0}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;text-align:left;border-bottom:1px solid #2a2f63}
tr.best{background:#6d5cff2b;font-weight:700}
@media(max-width:760px){.grid{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}.moon{display:none}h1{font-size:38px}}
</style>
<div class="panel hero" id="hero"><div class="moon"></div><h1>SOMNIA AI</h1>
<p style="margin-top:8px;font-size:18px">Your night, decoded from a single brain signal.</p>
<p class="mut" style="margin-top:14px">CNN-LSTM sleep staging, EEG Fpz-Cz. Research prototype, not for diagnosis.</p></div>
<div class="grid" id="kpis"></div>
<div class="two"><div class="panel"><h2>Stage mix</h2><div id="donut"><div><b id="total"></b><span class="mut">asleep</span></div></div><div id="mix"></div></div>
<div class="panel"><h2>Journey through the night</h2><canvas id="hyp" height="330"></canvas>
<div class="bar"><button id="play">▶ Play night</button><input type="range" id="sl" min="0" value="0"></div>
<p class="mut" style="margin-top:10px">Click or drag the chart to jump. Red ticks mark where the model and the expert differ.</p></div></div>
<div class="two"><div class="panel"><h2>This 30 seconds</h2><div id="verdict"></div><div id="probs"></div></div>
<div class="panel"><h2>Brain wave <span class="mut" id="when"></span></h2><canvas id="wave" height="250"></canvas></div></div>
<div class="panel"><h2>Three models, one winner (test subjects never seen in training)</h2><table>
<tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Kappa</th><th>Parameters</th></tr>
<tr><td>1D-CNN</td><td>82.39%</td><td>74.63%</td><td>0.757</td><td>119,685</td></tr>
<tr><td>LSTM</td><td>77.52%</td><td>71.36%</td><td>0.698</td><td>66,949</td></tr>
<tr class="best"><td>CNN-LSTM</td><td>83.37%</td><td>76.77%</td><td>0.771</td><td>115,205</td></tr></table>
<p class="mut" style="margin-top:12px">Limits: N1 is the weakest stage (F1 39.2%), and testing used only 2 subjects.</p></div>
<script>
const D=__DATA__,C=["Wake","N1","N2","N3","REM"],K=["#ffc857","#52d6e8","#5b8cff","#9467ff","#ff6fae"],LV=[0,2,3,4,1],N=D.p.length;
const $=id=>document.getElementById(id),P=D.p.map(p=>p.indexOf(Math.max(...p))),mins=n=>(n/2).toFixed(0)+" min";
for(let i=0;i<70;i++){const s=document.createElement("i");s.className="star";s.style.cssText=`left:${Math.random()*100}%;top:${Math.random()*100}%;animation-delay:${Math.random()*3}s`;$("hero").appendChild(s)}
const cnt=C.map((_,k)=>P.filter(v=>v==k).length),sleep=N-cnt[0];
let ok=0,sc=0;if(D.y)D.y.forEach((v,i)=>{if(v>=0){sc++;ok+=v==P[i]}});
$("kpis").innerHTML=[["Recording",mins(N)],["Asleep",(100*sleep/N).toFixed(0)+"%"],["Model confidence",(100*D.p.reduce((a,p,i)=>a+p[P[i]],0)/N).toFixed(0)+"%"],["Matches expert",sc?(100*ok/sc).toFixed(1)+"%":"n/a"]].map(a=>`<div class="panel kpi"><span class="mut">${a[0]}</span><b>${a[1]}</b></div>`).join("");
let acc=0;$("donut").style.background="conic-gradient("+cnt.map((n,k)=>`${K[k]} ${acc/N*360}deg ${(acc+=n)/N*360}deg`).join(",")+")";
$("total").textContent=mins(sleep);
const row=(k,f,t)=>`<div class="row"><span>${C[k]}</span><div class="track"><i style="width:${f*100}%;background:${K[k]}"></i></div><span>${t}</span></div>`;
$("mix").innerHTML=cnt.map((n,k)=>row(k,n/N,mins(n))).join("");
let cur=0,timer=null;
function fit(c){const w=c.clientWidth,h=+c.getAttribute("height"),r=devicePixelRatio||1;c.width=w*r;c.height=h*r;c.style.height=h+"px";const g=c.getContext("2d");g.scale(r,r);return[g,w,h]}
function draw(){const[g,w,h]=fit($("hyp")),L=44,bw=(w-L)/N,Y=k=>24+LV[k]*62;
g.font="12px sans-serif";C.forEach((c,k)=>{g.fillStyle=K[k];g.fillText(c,0,Y(k)+4);g.fillStyle="#ffffff12";g.fillRect(L,Y(k),w-L,1)});
g.strokeStyle="#ffffff40";g.beginPath();P.forEach((k,i)=>{g.lineTo(L+i*bw,Y(k));g.lineTo(L+(i+1)*bw,Y(k))});g.stroke();
P.forEach((k,i)=>{g.fillStyle=K[k];g.shadowColor=K[k];g.shadowBlur=10;g.fillRect(L+i*bw,Y(k)-8,bw+.6,16);g.shadowBlur=0;
if(D.y&&D.y[i]>=0&&D.y[i]!=k){g.fillStyle="#ff4d5e";g.fillRect(L+i*bw,h-16,Math.max(bw,1),12)}});
g.fillStyle="#fff";g.fillRect(L+(cur+.5)*bw-1,6,2,h-8)}
function show(i){cur=Math.max(0,Math.min(N-1,i));$("sl").value=cur;const k=P[cur],t=D.y?D.y[cur]:-1;
$("verdict").innerHTML=`<span class="badge" style="background:${K[k]};color:#10122b">${C[k]}</span>`+(t<0?'<span class="mut">not scored by expert</span>':t==k?"✅ expert agrees":`❌ expert says ${C[t]}`);
$("probs").innerHTML=D.p[cur].map((v,j)=>row(j,v,(100*v).toFixed(0)+"%")).join("");
$("when").textContent=`epoch ${cur+1} of ${N}, minute ${(cur/2).toFixed(1)}`;
const[g,w,h]=fit($("wave")),a=D.w[cur];g.strokeStyle="#ffffff10";for(let s=0;s<=30;s+=5)g.strokeRect(s/30*w,0,.5,h);
g.strokeStyle=K[k];g.shadowColor=K[k];g.shadowBlur=8;g.lineWidth=1.2;g.beginPath();a.forEach((v,j)=>g.lineTo(j/(a.length-1)*w,h/2-Math.max(-5,Math.min(5,v/100))*h/11));g.stroke();draw()}
$("sl").max=N-1;$("sl").oninput=e=>show(+e.target.value);
const jump=e=>{const r=$("hyp").getBoundingClientRect();show(Math.floor((e.clientX-r.left-44)/(r.width-44)*N))};
$("hyp").onpointerdown=jump;$("hyp").onpointermove=e=>e.buttons&&jump(e);
$("play").onclick=()=>{if(timer){clearInterval(timer);timer=null;$("play").textContent="▶ Play night";return}
if(cur==N-1)cur=0;$("play").textContent="⏸ Pause";timer=setInterval(()=>cur<N-1?show(cur+1):$("play").onclick(),120)};
addEventListener("resize",()=>show(cur));show(0);
</script>"""

step = 3 if len(x) <= 1000 else 6
data = {"p": prob.astype(float).round(3).tolist(), "y": None if y is None else y.astype(int).tolist(),
        "w": (x[:, ::step, 0] * 100).round().astype(int).tolist()}
page = PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
if hasattr(st, "iframe"):
    st.iframe(page, height=1520)
else:
    st.components.v1.html(page, height=1520, scrolling=True)

out = pd.DataFrame(prob, columns=CLASSES)
out.insert(0, "predicted", [CLASSES[p] for p in prob.argmax(1)])
st.download_button("Download predictions (CSV)", out.to_csv(index_label="epoch"), "predictions.csv")
