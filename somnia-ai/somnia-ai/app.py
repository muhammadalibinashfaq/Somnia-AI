import os, tempfile
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from preprocess import CLASSES, load_edf

ROOT = Path.cwd()
MODEL = str(next(ROOT.rglob("CNN_LSTM.keras"), ROOT / "model/CNN_LSTM.keras"))
SAMPLE = str(next(ROOT.rglob("test_night.npz"), ROOT / "sample/test_night.npz"))
COLORS = ["#F2B441", "#5CC8D7", "#4C7DF0", "#6A4BC4", "#E5679A"]
ORDER = ["Wake", "REM", "N1", "N2", "N3"]
SCALE = alt.Scale(domain=CLASSES, range=COLORS)

st.set_page_config(page_title="SOMNIA AI", page_icon="🌙", layout="wide")
st.markdown("""<style>
.hero{padding:2.4rem 2rem;border-radius:18px;color:#fff;margin-bottom:1.2rem;
background:radial-gradient(circle at 88% 30%,#f7e7b5 0 28px,transparent 30px),linear-gradient(120deg,#0d1238,#2b2670 60%,#5b3f9e)}
.hero h1{color:#fff;margin:0;padding:0;font-size:2.8rem}.hero p{margin:.4rem 0 0;opacity:.85}
.card{border:1px solid rgba(128,128,160,.3);border-top:5px solid;border-radius:12px;padding:.8rem 1rem;margin-bottom:.6rem}
.card b{display:block;font-size:1.8rem}.card span{opacity:.7}
</style>
<div class="hero"><h1>SOMNIA AI</h1><p>Reads one EEG channel and maps your night into five sleep stages.<br>
Research prototype, not for diagnosis.</p></div>""", unsafe_allow_html=True)

@st.cache_resource
def model():
    return tf.keras.models.load_model(MODEL, compile=False)

def hypnogram(stages, title):
    d = pd.DataFrame({"start": np.arange(len(stages)) / 2, "end": np.arange(1, len(stages) + 1) / 2,
                      "stage": [CLASSES[s] if s >= 0 else None for s in stages]}).dropna()
    st.markdown(f"**{title}**")
    st.altair_chart(alt.Chart(d).mark_bar(height=20).encode(
        x=alt.X("start:Q", title="Minutes"), x2="end:Q",
        y=alt.Y("stage:N", sort=ORDER, scale=alt.Scale(domain=ORDER), title=None),
        color=alt.Color("stage:N", scale=SCALE, legend=None),
        tooltip=["stage", "start"]).properties(height=210).interactive(bind_y=False), use_container_width=True)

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

for i, col in enumerate(st.columns(5)):
    n = int((pred == i).sum())
    col.markdown(f'<div class="card" style="border-top-color:{COLORS[i]}">{CLASSES[i]}<b>{n / 2:.0f} min</b>'
                 f'<span>{n / len(pred):.0%} of recording</span></div>', unsafe_allow_html=True)

night, epoch, about = st.tabs(["Night overview", "Epoch inspector", "About the model"])
with night:
    hypnogram(pred, "Model prediction")
    if y is not None and (y >= 0).any():
        hypnogram(y, "Expert scoring")
        st.metric("Agreement with the expert", f"{(pred[y >= 0] == y[y >= 0]).mean():.1%}")
    out = pd.DataFrame(prob, columns=CLASSES)
    out.insert(0, "predicted", [CLASSES[p] for p in pred])
    st.download_button("Download predictions", out.to_csv(index_label="epoch"), "predictions.csv")
with epoch:
    i = st.slider("Epoch (30 seconds each)", 1, len(x), 1) - 1
    a, b, c = st.columns(3)
    a.metric("Model says", CLASSES[pred[i]])
    b.metric("Confidence", f"{prob[i].max():.0%}")
    c.metric("Expert says", CLASSES[y[i]] if y is not None and y[i] >= 0 else "Not scored")
    wave = pd.DataFrame({"Seconds": np.arange(3000) / 100, "Amplitude (normalised)": x[i, :, 0]})
    st.altair_chart(alt.Chart(wave).mark_line(strokeWidth=1, color=COLORS[pred[i]]).encode(
        x="Seconds:Q", y="Amplitude (normalised):Q").properties(height=240), use_container_width=True)
    bars = pd.DataFrame({"stage": CLASSES, "probability": prob[i]})
    st.altair_chart(alt.Chart(bars).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("stage:N", sort=CLASSES, title=None),
        color=alt.Color("stage:N", scale=SCALE, legend=None)), use_container_width=True)
with about:
    for col, (k, v) in zip(st.columns(4), [("Accuracy", "83.37%"), ("Macro-F1", "76.77%"),
                                            ("Cohen's kappa", "0.771"), ("Parameters", "115,205")]):
        col.metric(k, v)
    st.write("CNN-LSTM trained on Sleep-EDF Expanded (10 subjects, 20 nights), tested on 2 unseen subjects.")
    st.table(pd.DataFrame({"F1 score": ["88.5%", "39.2%", "90.3%", "89.6%", "76.2%"]}, index=CLASSES))
    st.info("Limits: N1 is often confused with other stages, and only 2 subjects were used for testing.")
