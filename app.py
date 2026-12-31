from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st

# Keep the app usable even when the environment is missing a project dependency.
try:
    import numpy as np
    import pandas as pd
    from preprocess import CLASSES, load_edf
except Exception as exc:  # Show a useful setup message instead of a raw traceback.
    st.set_page_config(page_title="SOMNIA AI", page_icon="🌙", layout="wide")
    st.error("SOMNIA AI could not load its project dependencies.")
    st.markdown(
        "Install the packages from your project requirements and make sure "
        "`preprocess.py` is in the same project folder as `app.py`."
    )
    st.code(f"Details: {type(exc).__name__}: {exc}")
    st.stop()

import streamlit.components.v1 as components


# -----------------------------------------------------------------------------
# Configuration and asset discovery
# -----------------------------------------------------------------------------
st.set_page_config(page_title="SOMNIA AI | Sleep Intelligence", page_icon="🌙", layout="wide")
ROOT = Path(__file__).resolve().parent

# Paste your published links here after deploying the app and creating the v1.0 release.
# Example live URL: https://somnia-ai.streamlit.app
# Example release URL: https://github.com/USERNAME/REPOSITORY/releases/tag/v1.0
LIVE_APP_URL = "https://somnia-ai-2f6whcmgdk2camroyxfgnl.streamlit.app/"
GITHUB_RELEASE_URL = "https://github.com/muhammadalibinashfaq/Somnia-AI/releases/tag/v1.0"


def locate_asset(filename: str, fallback: str) -> Path:
    """Find a project asset without depending on the shell's current directory."""
    preferred = (ROOT / fallback, ROOT / filename)
    for candidate in preferred:
        if candidate.is_file():
            return candidate

    try:
        for candidate in ROOT.rglob(filename):
            if candidate.is_file() and not any(part.startswith(".") for part in candidate.parts):
                return candidate
    except OSError:
        pass
    return ROOT / fallback


MODEL_PATH = locate_asset("CNN_LSTM.keras", "model/CNN_LSTM.keras")
SAMPLE_PATH = locate_asset("test_night.npz", "sample/test_night.npz")
CLASS_NAMES = [str(name) for name in CLASSES]


# -----------------------------------------------------------------------------
# Premium visual system
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
        --ink: #e9edf5;
        --muted: #9ba8bd;
        --gold: #d9bb83;
        --line: rgba(170, 190, 220, .14);
        --surface: #101a2b;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(53, 84, 119, .22), transparent 34%),
            radial-gradient(ellipse at 92% 12%, rgba(132, 103, 130, .13), transparent 30%),
            #080e19;
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(8, 14, 25, .75); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1440px; padding-top: 2.1rem; padding-bottom: 3rem; }
    h1, h2, h3, p, label { color: var(--ink); }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; }
    [data-testid="stCaptionContainer"] p { color: var(--muted); }
    [data-testid="stRadio"] label, [data-testid="stFileUploader"] label { color: #d8e0ed !important; }
    [data-testid="stFileUploader"] section {
        background: rgba(16, 26, 43, .72);
        border: 1px dashed rgba(217, 187, 131, .38);
        border-radius: 14px;
    }
    [data-testid="stFileUploader"] section:hover { border-color: var(--gold); }
    [data-testid="stRadio"] [role="radiogroup"] { gap: 1.2rem; }
    .stDownloadButton button {
        background: linear-gradient(110deg, #c8a66c, #ead7aa);
        color: #17202d;
        border: 0;
        border-radius: 999px;
        padding: .62rem 1.2rem;
        font-weight: 800;
    }
    .stDownloadButton button:hover { border: 0; color: #101824; filter: brightness(1.05); }
    [data-testid="stAlert"] { border-radius: 12px; }
    hr { border-color: var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="display:flex;align-items:center;gap:12px;margin:0 0 10px 0;">
      <div style="width:38px;height:38px;border:1px solid rgba(217,187,131,.55);border-radius:50%;display:grid;place-items:center;color:#e5ca97;font-size:21px;">☾</div>
      <div style="font-family:Manrope,sans-serif;font-size:12px;letter-spacing:3px;color:#d9bb83;font-weight:800;">SOMNIA / RESEARCH LAB</div>
      <div style="margin-left:auto;font-size:10px;letter-spacing:1.6px;color:#93a1b7;border:1px solid rgba(170,190,220,.18);border-radius:30px;padding:7px 11px;">SINGLE-CHANNEL EEG</div>
    </div>
    <div style="font-family:Manrope,Georgia,serif;font-size:clamp(34px,5vw,56px);font-weight:700;letter-spacing:-2px;line-height:1.08;color:#f0f2f6;">
      A clearer view of <span style="color:#d9bb83;">sleep.</span>
    </div>
    <p style="color:#9ba8bd;font-size:15px;margin:10px 0 22px 0;max-width:720px;">
      An intelligent sleep-stage exploration experience, powered by a CNN–LSTM model and a single EEG channel.
    </p>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Published project links
# ----------------------------------------------------------------------------
project_links = []
if LIVE_APP_URL.startswith(("https://", "http://")):
    project_links.append(("↗  Open live app", LIVE_APP_URL))
if GITHUB_RELEASE_URL.startswith(("https://", "http://")):
    project_links.append(("↗  GitHub release · v1.0", GITHUB_RELEASE_URL))

if project_links:
    st.markdown("#### Project links")
    link_columns = st.columns(len(project_links))
    for column, (label, url) in zip(link_columns, project_links):
        with column:
            st.link_button(label, url, use_container_width=True)

if len(CLASS_NAMES) != 5:
    st.error("This dashboard is configured for five sleep stages. Check the CLASSES list in preprocess.py.")
    st.stop()

if not MODEL_PATH.is_file():
    st.error("The trained model file `CNN_LSTM.keras` was not found.")
    st.markdown(
        "Place it in `model/CNN_LSTM.keras` (or somewhere inside the project folder), "
        "then restart the Streamlit app."
    )
    st.stop()


@st.cache_resource(show_spinner=False)
def load_model():
    # TensorFlow is imported only when a recording is ready for inference.
    # This lets the upload interface appear without waiting for TensorFlow startup.
    import tensorflow as tf

    return tf.keras.models.load_model(str(MODEL_PATH), compile=False)


@st.cache_data(show_spinner=False, max_entries=3)
def predict_epochs(eeg: np.ndarray) -> np.ndarray:
    """Cache predictions so Streamlit widget reruns do not repeat inference."""
    network = load_model()
    prediction = network.predict(eeg, batch_size=64, verbose=0)
    if isinstance(prediction, (list, tuple)):
        if len(prediction) != 1:
            raise ValueError("The loaded model returned multiple outputs; one classification output was expected.")
        prediction = prediction[0]
    return np.asarray(prediction, dtype=np.float32)


# -----------------------------------------------------------------------------
# Recording selection and preprocessing
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=2)
def preprocess_uploaded_edf(
    psg_bytes: bytes,
    psg_name: str,
    hyp_bytes: bytes | None,
    hyp_name: str | None,
):
    """Read and preprocess identical uploaded EDF files only once per cache entry."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        psg_path = Path(tmp_dir) / f"psg_{Path(psg_name).name}"
        psg_path.write_bytes(psg_bytes)
        paths = [str(psg_path)]

        if hyp_bytes is not None and hyp_name:
            hyp_path = Path(tmp_dir) / f"hyp_{Path(hyp_name).name}"
            hyp_path.write_bytes(hyp_bytes)
            paths.append(str(hyp_path))

        eeg_data, labels = load_edf(*paths)
        return np.asarray(eeg_data), None if labels is None else np.asarray(labels)


with st.container():
    st.markdown("#### Analyse a recording")
    available_sources = (["Held-out research sample"] if SAMPLE_PATH.is_file() else []) + ["Upload a recording"]
    source = st.radio("Recording source", available_sources, horizontal=True, label_visibility="collapsed")

    x = None
    y = None

    if source == "Held-out research sample":
        try:
            with np.load(SAMPLE_PATH, allow_pickle=False) as sample:
                if "x" not in sample.files:
                    raise ValueError("The sample archive does not contain an 'x' array.")
                x = np.asarray(sample["x"])
                y = np.asarray(sample["y"]) if "y" in sample.files else None
            st.caption("Held-out sample · A recording reserved for evaluation rather than model training.")
        except Exception as exc:
            st.error(f"The sample recording could not be opened: {exc}")
            st.stop()
    else:
        psg_file = st.file_uploader(
            "Sleep-EDF PSG recording (.edf)",
            type=["edf"],
            help="Choose the PSG file containing the EEG Fpz-Cz signal.",
        )
        hyp_file = st.file_uploader(
            "Expert hypnogram (.edf) — optional",
            type=["edf"],
            help="Add the expert-scored hypnogram to compare predictions against reference labels.",
        )

        if psg_file is None:
            st.info("Upload a PSG recording to begin the analysis.")
            st.stop()

        try:
            with st.spinner("Preparing the EEG recording…"):
                x, y = preprocess_uploaded_edf(
                    psg_file.getvalue(),
                    psg_file.name,
                    hyp_file.getvalue() if hyp_file is not None else None,
                    hyp_file.name if hyp_file is not None else None,
                )
        except Exception as exc:
            st.error(
                "The EDF recording could not be processed. Confirm that it is a valid Sleep-EDF file "
                "and contains the required `EEG Fpz-Cz` channel."
            )
            st.code(f"{type(exc).__name__}: {exc}")
            st.stop()


# Validate arrays before sending them to TensorFlow.
try:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected EEG data shaped as (epochs, samples, channels); received {x.shape}.")
    if x.shape[0] == 0 or x.shape[1] == 0 or x.shape[2] == 0:
        raise ValueError("The recording contains no usable EEG epochs.")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
except Exception as exc:
    st.error(f"The EEG data is not in the expected format: {exc}")
    st.stop()

if y is not None:
    y = np.asarray(y).reshape(-1)
    if len(y) != len(x):
        st.warning("The expert hypnogram length does not match the EEG recording. Expert agreement is hidden for this run.")
        y = None
    else:
        try:
            y = np.array(y, dtype=np.int32, copy=True).reshape(-1)
            y[(y < 0) | (y >= len(CLASS_NAMES))] = -1
        except (TypeError, ValueError):
            st.warning("The expert labels could not be interpreted. Expert agreement is hidden for this run.")
            y = None


# -----------------------------------------------------------------------------
# Inference
# -----------------------------------------------------------------------------
try:
    with st.spinner("Loading the neural network and analysing EEG epochs…"):
        # First analysis can take longer while TensorFlow and the model initialise.
        # Cached predictions are reused on normal Streamlit widget reruns.
        raw_predictions = predict_epochs(x)

    prob = np.asarray(raw_predictions, dtype=np.float32)
    if prob.ndim != 2 or prob.shape[0] != len(x):
        raise ValueError(f"Unexpected model output shape: {prob.shape}.")
    if prob.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            f"The model returned {prob.shape[1]} classes, but preprocess.py defines {len(CLASS_NAMES)} classes."
        )
    if not np.isfinite(prob).all():
        raise ValueError("The model returned non-finite prediction values.")

    # Accept either softmax probabilities or raw logits.
    row_sums = prob.sum(axis=1, keepdims=True)
    looks_like_probabilities = (
        np.all(prob >= 0.0)
        and np.all(prob <= 1.0)
        and np.allclose(row_sums, 1.0, atol=1e-3)
    )
    if looks_like_probabilities:
        prob = prob / np.maximum(row_sums, 1e-8)
    else:
        shifted = prob - np.max(prob, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        prob = exp_values / np.maximum(exp_values.sum(axis=1, keepdims=True), 1e-8)
except Exception as exc:
    st.error("The model could not complete the sleep-stage analysis.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()


# -----------------------------------------------------------------------------
# Interactive dashboard (self-contained HTML; no external charting library)
# -----------------------------------------------------------------------------
PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:dark;--bg:#080e19;--panel:#101a2b;--panel2:#121f32;--line:rgba(170,190,220,.14);--text:#e9edf5;--muted:#94a3b8;--gold:#d9bb83;--teal:#80d4cf;--red:#ef777e}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:transparent;color:var(--text);font-family:'DM Sans','Segoe UI',Arial,sans-serif}
body{padding:2px 1px 12px}
.panel{background:linear-gradient(145deg,rgba(19,31,50,.98),rgba(12,21,36,.98));border:1px solid var(--line);border-radius:18px;padding:22px;min-width:0;box-shadow:0 14px 34px rgba(0,0,0,.16)}
.hero{position:relative;overflow:hidden;display:flex;align-items:flex-end;justify-content:space-between;gap:24px;min-height:168px;padding:28px 30px;margin-bottom:15px;background:radial-gradient(circle at 84% 28%,rgba(217,187,131,.15),transparent 18%),linear-gradient(112deg,#15263a,#111a2d 58%,#242238)}
.eyebrow{font-size:10px;letter-spacing:2.1px;text-transform:uppercase;color:var(--gold);font-weight:800;margin-bottom:12px}
h1{font-family:'Manrope','Segoe UI',sans-serif;font-size:clamp(30px,4.2vw,48px);font-weight:700;letter-spacing:-1.8px;line-height:1.05;margin:0;color:#f2f3f5}
.hero p{font-size:14px;color:#aeb9c9;line-height:1.6;margin:11px 0 0;max-width:610px}
.hero-mark{width:94px;height:94px;flex:0 0 94px;border:1px solid rgba(217,187,131,.35);border-radius:50%;display:grid;place-items:center;color:#e8d4a9;font-size:43px;box-shadow:0 0 45px rgba(217,187,131,.1),inset 0 0 25px rgba(217,187,131,.06)}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:15px}
.kpi{padding:18px 19px;min-height:106px}
.kpi-label{font-size:11px;letter-spacing:.7px;color:var(--muted);font-weight:700;text-transform:uppercase}
.kpi-value{font-family:'Manrope',sans-serif;font-size:30px;font-weight:700;letter-spacing:-1px;margin-top:9px;color:#f2f3f5;white-space:nowrap}
.kpi-foot{font-size:10px;color:#74849a;margin-top:3px}
.layout{display:grid;grid-template-columns:minmax(260px,.78fr) minmax(0,1.7fr);gap:15px;margin-bottom:15px}
.layout.equal{grid-template-columns:repeat(2,minmax(0,1fr))}
.section-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}
h2{font-family:'Manrope','Segoe UI',sans-serif;font-size:15px;font-weight:700;letter-spacing:-.2px;margin:0;color:#edf0f5}
.section-tag{font-size:9px;letter-spacing:1.2px;text-transform:uppercase;color:#91a0b5;border:1px solid var(--line);border-radius:30px;padding:6px 9px;white-space:nowrap}
.muted{color:var(--muted);font-size:11px;line-height:1.55}
.donut-wrap{display:flex;align-items:center;justify-content:center;padding:8px 0 15px}
#donut{width:172px;height:172px;border-radius:50%;display:grid;place-items:center;position:relative}
#donut:after{content:'';position:absolute;inset:13px;border-radius:50%;background:#111b2c;border:1px solid rgba(255,255,255,.035)}
#donut-center{z-index:1;display:flex;flex-direction:column;align-items:center;gap:3px}
#total{font-family:'Manrope',sans-serif;font-size:27px;font-weight:800;color:#f3f1eb}
.donut-caption{font-size:9px;letter-spacing:1.4px;text-transform:uppercase;color:var(--muted)}
.stage-row{display:grid;grid-template-columns:42px minmax(30px,1fr) 58px;gap:10px;align-items:center;margin:12px 0;font-size:11px}
.stage-name{color:#c5cfdd;font-weight:600}.stage-value{text-align:right;color:#aeb9c9;font-variant-numeric:tabular-nums}
.track{height:6px;background:rgba(255,255,255,.075);border-radius:9px;overflow:hidden}
.track i{display:block;height:100%;border-radius:9px}
canvas{width:100%;display:block}
#hyp{height:310px;cursor:crosshair;touch-action:pan-y}
#wave{height:205px}
.chart-note{display:flex;gap:15px;align-items:center;flex-wrap:wrap;margin-top:11px}
.legend{display:inline-flex;align-items:center;gap:6px;font-size:10px;color:var(--muted)}
.dot{width:7px;height:7px;border-radius:50%;display:inline-block}
.controls{display:flex;align-items:center;gap:12px;margin-top:13px}
button{border:1px solid rgba(217,187,131,.35);background:linear-gradient(110deg,#c8a66c,#e7d3a4);color:#17202d;border-radius:30px;padding:9px 16px;font-size:11px;font-weight:800;cursor:pointer;white-space:nowrap}
button:hover{filter:brightness(1.06)}
input[type=range]{width:100%;accent-color:var(--gold);cursor:pointer}
.epoch-label{font-size:10px;color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums}
.verdict{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:5px 0 19px}
.stage-pill{padding:7px 12px;border-radius:30px;font-size:11px;font-weight:800;color:#101722}
.verdict-note{font-size:11px;color:var(--muted)}
.prob-row{display:grid;grid-template-columns:42px minmax(30px,1fr) 42px;gap:9px;align-items:center;margin:12px 0;font-size:10px}
.prob-row .stage-value{font-size:10px}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:11px;min-width:520px}
th{text-align:left;color:#91a0b5;font-size:9px;text-transform:uppercase;letter-spacing:1px;font-weight:700;padding:12px 13px;border-bottom:1px solid var(--line)}
td{padding:13px;border-bottom:1px solid rgba(170,190,220,.09);color:#c7d0dd;font-variant-numeric:tabular-nums}
tr.best td{background:rgba(217,187,131,.085);color:#f0dfbd;font-weight:700}
tr.best td:first-child{border-left:2px solid var(--gold)}
.limit-note{margin-top:13px;padding:11px 13px;border-radius:10px;background:rgba(239,119,126,.065);border:1px solid rgba(239,119,126,.16);color:#c3aeb3;font-size:10px;line-height:1.55}
.footer{display:flex;justify-content:space-between;gap:15px;flex-wrap:wrap;color:#6f7f94;font-size:9px;letter-spacing:.35px;margin:5px 3px 0}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.layout,.layout.equal{grid-template-columns:1fr}.hero-mark{width:72px;height:72px;flex-basis:72px;font-size:32px}}
@media(max-width:520px){.panel{padding:17px;border-radius:14px}.hero{padding:22px;min-height:145px}.hero-mark{display:none}.kpi-value{font-size:25px}.grid{gap:8px}.kpi{padding:15px;min-height:94px}#hyp{height:260px}}
</style>
</head>
<body>
<div class="panel hero">
  <div><div class="eyebrow">Sleep intelligence / analysis report</div><h1>Your night, decoded.</h1>
  <p>CNN–LSTM sleep staging from EEG Fpz-Cz. Explore stage distribution, the overnight journey, epoch-level confidence and expert agreement.</p></div>
  <div class="hero-mark" aria-hidden="true">☾</div>
</div>
<div class="grid" id="kpis"></div>
<div class="layout">
  <section class="panel">
    <div class="section-head"><h2>Sleep-stage composition</h2><span class="section-tag">Stage mix</span></div>
    <div class="donut-wrap"><div id="donut"><div id="donut-center"><b id="total">—</b><span class="donut-caption">minutes asleep</span></div></div></div>
    <div id="mix"></div>
  </section>
  <section class="panel">
    <div class="section-head"><h2>Journey through the night</h2><span class="section-tag">Hypnogram</span></div>
    <canvas id="hyp" height="310" aria-label="Sleep-stage hypnogram"></canvas>
    <div class="chart-note"><span class="legend"><i class="dot" style="background:#d9bb83"></i>Predicted stage</span><span class="legend"><i class="dot" style="background:#ef777e"></i>Expert disagreement</span></div>
    <div class="controls"><button id="play" type="button">▶&nbsp; Play night</button><input type="range" id="sl" min="0" max="0" value="0" aria-label="Select epoch"><span class="epoch-label" id="epoch-count">1 / 1</span></div>
    <p class="muted" style="margin:10px 0 0">Select any point on the chart or move the slider to inspect an individual 30-second epoch.</p>
  </section>
</div>
<div class="layout equal">
  <section class="panel">
    <div class="section-head"><h2>Epoch-level interpretation</h2><span class="section-tag">Live selection</span></div>
    <div class="verdict" id="verdict"></div><div id="probs"></div>
  </section>
  <section class="panel">
    <div class="section-head"><h2>EEG signal trace</h2><span class="section-tag" id="when">Epoch 1</span></div>
    <canvas id="wave" height="205" aria-label="EEG waveform"></canvas>
    <p class="muted" style="margin:9px 0 0">Normalised signal excerpt for the selected epoch. This visual is intended for exploration, not clinical interpretation.</p>
  </section>
</div>
<section class="panel" style="margin-bottom:13px">
  <div class="section-head"><h2>Model performance comparison</h2><span class="section-tag">Held-out evaluation</span></div>
  <div class="table-wrap"><table>
    <thead><tr><th>Architecture</th><th>Accuracy</th><th>Macro-F1</th><th>Cohen's κ</th><th>Parameters</th></tr></thead>
    <tbody>
      <tr><td>1D-CNN</td><td>82.39%</td><td>74.63%</td><td>0.757</td><td>119,685</td></tr>
      <tr><td>LSTM</td><td>77.52%</td><td>71.36%</td><td>0.698</td><td>66,949</td></tr>
      <tr class="best"><td>CNN–LSTM · Selected</td><td>83.37%</td><td>76.77%</td><td>0.771</td><td>115,205</td></tr>
    </tbody>
  </table></div>
  <div class="limit-note"><strong>Research limitation:</strong> N1 remains the weakest stage (F1: 39.2%), and the reported evaluation used only two test subjects. These results should be interpreted as a research prototype, not as clinical validation.</div>
</section>
<div class="footer"><span>SOMNIA AI · SINGLE-CHANNEL EEG RESEARCH PROTOTYPE</span><span>NOT INTENDED FOR DIAGNOSIS OR TREATMENT</span></div>
<script>
'use strict';
const D=__DATA__;
const C=D.c;
const K=['#d9bb83','#6bc8c7','#7299d7','#a28bd2','#d58eaf'];
const N=D.p.length;
const $=id=>document.getElementById(id);
const P=D.p.map(row=>row.indexOf(Math.max(...row)));
const EXPERT=Array.isArray(D.y)&&D.y.length===N?D.y:null;
const mins=n=>`${Math.round(n/2)} min`;
let cur=0,timer=null;

function stageRow(index,fraction,value,compact=false){
  const cls=compact?'prob-row':'stage-row';
  return `<div class="${cls}"><span class="stage-name">${C[index]}</span><div class="track"><i style="width:${Math.max(0,Math.min(1,fraction))*100}%;background:${K[index]}"></i></div><span class="stage-value">${value}</span></div>`;
}

function initSummary(){
  const counts=C.map((_,k)=>P.filter(v=>v===k).length);
  const asleep=N-counts[0];
  const confidence=D.p.reduce((sum,row)=>sum+Math.max(...row),0)/N;
  let compared=0,matched=0;
  if(EXPERT){EXPERT.forEach((value,i)=>{if(Number.isInteger(value)&&value>=0&&value<C.length){compared++;if(value===P[i])matched++;}});}
  const agreement=compared?`${(100*matched/compared).toFixed(1)}%`:'N/A';
  const kpis=[
    ['RECORDING LENGTH',mins(N),'30-second epochs'],
    ['TIME ASLEEP',`${(100*asleep/N).toFixed(1)}%`,`${mins(asleep)} classified asleep`],
    ['MEAN CONFIDENCE',`${(100*confidence).toFixed(1)}%`,'Average top-class probability'],
    ['EXPERT AGREEMENT',agreement,compared?`${compared.toLocaleString()} reference epochs`:'No reference labels provided']
  ];
  $('kpis').innerHTML=kpis.map(([label,value,foot])=>`<div class="panel kpi"><div class="kpi-label">${label}</div><div class="kpi-value">${value}</div><div class="kpi-foot">${foot}</div></div>`).join('');

  let angle=0;
  const segments=counts.map((count,index)=>{
    const start=angle;angle+=count/N*360;
    return `${K[index]} ${start.toFixed(2)}deg ${angle.toFixed(2)}deg`;
  });
  $('donut').style.background=`conic-gradient(${segments.join(',')})`;
  $('total').textContent=mins(asleep);
  $('mix').innerHTML=counts.map((count,index)=>stageRow(index,count/N,mins(count))).join('');
}

function canvasContext(canvas){
  const ratio=window.devicePixelRatio||1;
  const width=Math.max(1,canvas.clientWidth);
  const height=Number(canvas.getAttribute('height'))||200;
  canvas.width=Math.round(width*ratio);
  canvas.height=Math.round(height*ratio);
  const ctx=canvas.getContext('2d');
  ctx.setTransform(ratio,0,0,ratio,0,0);
  return {ctx,width,height};
}

function drawHypnogram(){
  const {ctx:g,width:w,height:h}=canvasContext($('hyp'));
  const left=42,right=10,top=16,bottom=27;
  const chartW=Math.max(1,w-left-right),chartH=h-top-bottom;
  const band=chartH/C.length;
  const xAt=i=>left+(i/N)*chartW;
  const LEVEL=[0,2,3,4,1];
  const yAt=k=>top+(LEVEL[k]+.5)*band;
  g.clearRect(0,0,w,h);
  g.font='10px DM Sans, Segoe UI, sans-serif';
  g.textBaseline='middle';
  C.forEach((name,k)=>{
    const y=yAt(k);
    g.fillStyle='#9ba8bd';g.textAlign='left';g.fillText(name,0,y);
    g.strokeStyle='rgba(180,195,215,.10)';g.lineWidth=1;g.beginPath();g.moveTo(left,y);g.lineTo(w-right,y);g.stroke();
  });
  const blockW=Math.max(1,chartW/N);
  P.forEach((stage,i)=>{
    g.fillStyle=K[stage];
    g.globalAlpha=.88;
    g.fillRect(xAt(i),yAt(stage)-Math.min(8,band*.28),Math.max(blockW+.35,.8),Math.min(16,band*.56));
    g.globalAlpha=1;
    if(EXPERT&&EXPERT[i]>=0&&EXPERT[i]<C.length&&EXPERT[i]!==stage){
      g.fillStyle='#ef777e';g.fillRect(xAt(i),h-bottom+5,Math.max(blockW,1),5);
    }
  });
  g.strokeStyle='rgba(235,240,248,.22)';g.lineWidth=1;g.beginPath();g.moveTo(left,h-bottom+1);g.lineTo(w-right,h-bottom+1);g.stroke();
  const tickCount=Math.min(6,Math.max(2,Math.floor(N/120)+1));
  g.fillStyle='#718096';g.textAlign='center';g.textBaseline='top';
  for(let tick=0;tick<=tickCount;tick++){
    const epoch=Math.round((N-1)*tick/tickCount);
    const xx=xAt(epoch);
    g.fillText(`${Math.round(epoch/2)}m`,xx,h-bottom+7);
  }
  const markerX=xAt(cur+.5);
  g.strokeStyle='#f1e3c3';g.lineWidth=1.4;g.beginPath();g.moveTo(markerX,top-5);g.lineTo(markerX,h-bottom+2);g.stroke();
  g.fillStyle='#f1e3c3';g.beginPath();g.arc(markerX,top-5,3,0,Math.PI*2);g.fill();
}

function drawWave(stage){
  const {ctx:g,width:w,height:h}=canvasContext($('wave'));
  const values=D.w[cur]||[];
  g.clearRect(0,0,w,h);
  g.strokeStyle='rgba(180,195,215,.10)';g.lineWidth=1;
  for(let i=1;i<4;i++){const y=i*h/4;g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke();}
  g.strokeStyle=K[stage];g.lineWidth=1.35;g.beginPath();
  const mid=h/2,scale=h/2.7;
  values.forEach((value,index)=>{
    const x=values.length>1?index/(values.length-1)*w:0;
    const amplitude=Math.max(-5,Math.min(5,Number(value)/100));
    const y=mid-amplitude*(h/11);
    if(index===0)g.moveTo(x,y);else g.lineTo(x,y);
  });
  g.stroke();
  g.fillStyle='#718096';g.font='9px DM Sans, Segoe UI, sans-serif';g.textAlign='left';g.fillText('EEG excerpt',2,11);
}

function showEpoch(index){
  cur=Math.max(0,Math.min(N-1,Math.floor(index)));
  $('sl').value=String(cur);
  $('epoch-count').textContent=`${cur+1} / ${N}`;
  const stage=P[cur];
  const expertValue=EXPERT?EXPERT[cur]:-1;
  let note='Expert label unavailable';
  if(EXPERT&&expertValue>=0&&expertValue<C.length){
    note=expertValue===stage?'Agrees with expert reference':`Expert reference: ${C[expertValue]}`;
  }
  $('verdict').innerHTML=`<span class="stage-pill" style="background:${K[stage]}">${C[stage]}</span><span class="verdict-note">${note}</span>`;
  $('probs').innerHTML=D.p[cur].map((value,index)=>stageRow(index,value,`${(100*value).toFixed(1)}%`,true)).join('');
  $('when').textContent=`Epoch ${cur+1} · ${(cur/2).toFixed(1)} min`;
  drawWave(stage);
  drawHypnogram();
}

function stopPlayback(){
  if(timer!==null){clearInterval(timer);timer=null;}
  $('play').innerHTML='▶&nbsp; Play night';
}

$('sl').max=String(N-1);
$('sl').addEventListener('input',event=>{stopPlayback();showEpoch(Number(event.target.value));});
$('hyp').addEventListener('pointerdown',event=>{
  const rect=$('hyp').getBoundingClientRect();
  const ratio=(event.clientX-rect.left-42)/(rect.width-52);
  const target=Math.floor(Math.max(0,Math.min(.999999,ratio))*N);
  stopPlayback();showEpoch(target);
});
$('play').addEventListener('click',()=>{
  if(timer!==null){stopPlayback();return;}
  if(cur>=N-1)showEpoch(0);
  $('play').innerHTML='Ⅱ&nbsp; Pause';
  timer=setInterval(()=>{
    if(cur>=N-1){stopPlayback();return;}
    showEpoch(cur+1);
  },180);
});
window.addEventListener('resize',()=>showEpoch(cur));
initSummary();
showEpoch(0);
</script>
</body>
</html>'''

# Use class names from preprocess.py rather than maintaining a second hard-coded order.
# Keep at most 160 points per 30-second epoch for the interactive waveform.
# Sending every raw EEG point into the browser makes the embedded dashboard slow.
wave_points = min(160, x.shape[1])
wave_indices = np.linspace(0, x.shape[1] - 1, num=wave_points, dtype=np.int32)
wave = (x[:, wave_indices, 0] * 100).round().astype(np.int16)
wave = np.clip(wave, -5000, 5000)
chart_data = {
    "p": prob.round(5).tolist(),
    "y": None if y is None else y.astype(int).tolist(),
    "w": wave.tolist(),
    "c": CLASS_NAMES,
}
page = PAGE.replace("__DATA__", json.dumps(chart_data, separators=(",", ":"), allow_nan=False))
components.html(page, height=1505, scrolling=True)


# -----------------------------------------------------------------------------
# Downloadable epoch-level results
# -----------------------------------------------------------------------------
predicted_indices = prob.argmax(axis=1)
results = pd.DataFrame(prob, columns=[f"probability_{name}" for name in CLASS_NAMES])
results.insert(0, "confidence", prob.max(axis=1).round(5))
results.insert(0, "predicted_stage", [CLASS_NAMES[index] for index in predicted_indices])
results.insert(0, "epoch", np.arange(1, len(prob) + 1))
if y is not None:
    results.insert(2, "expert_stage", [CLASS_NAMES[value] if value >= 0 else "Unavailable" for value in y])

st.markdown("#### Export analysis")
st.caption("Download the predicted stage and per-stage probabilities for every 30-second epoch.")
st.download_button(
    "↓  Download predictions (CSV)",
    data=results.to_csv(index=False).encode("utf-8"),
    file_name="somnia_sleep_stage_predictions.csv",
    mime="text/csv",
)
