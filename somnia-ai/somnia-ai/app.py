import os, tempfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from preprocess import CLASSES, load_edf

from pathlib import Path
ROOT = Path(__file__).parent
MODEL = str(next(ROOT.rglob("CNN_LSTM.keras"), ROOT / "model/CNN_LSTM.keras"))
SAMPLE = str(next(ROOT.rglob("test_night.npz"), ROOT / "sample/test_night.npz"))ROW = np.array([4, 2, 1, 0, 3])  # plot height: N3, N2, N1, REM, Wake (top)

st.set_page_config(page_title="SOMNIA AI", layout="wide")
st.title("SOMNIA AI")
st.write("Sleep staging from one EEG channel (Fpz-Cz). Research prototype, not for diagnosis.")

@st.cache_resource
def model():
    return tf.keras.models.load_model(MODEL, compile=False)

def hypnogram(stages, title):
    fig, ax = plt.subplots(figsize=(12, 2.6))
    h = np.where(stages >= 0, ROW[stages], np.nan)
    ax.step(np.arange(len(h)) / 120, h, where="post", lw=1)
    ax.set_yticks(range(5), ["N3", "N2", "N1", "REM", "Wake"])
    ax.set(title=title, xlabel="Hours")
    st.pyplot(fig)
    plt.close(fig)

if not os.path.exists(MODEL):
    st.error(f"Model file missing. Put CNN_LSTM.keras at {MODEL}.")
    st.stop()

choices = (["Held-out sample"] if os.path.exists(SAMPLE) else []) + ["Upload a recording"]
source = st.radio("Input", choices, horizontal=True)
x = y = None
if source == "Held-out sample":
    d = np.load(SAMPLE)
    x, y = d["x"], d["y"]
else:
    psg = st.file_uploader("Sleep-EDF PSG file (.edf)", type="edf")
    hyp = st.file_uploader("Hypnogram (.edf), optional, to compare with expert scores", type="edf")
    if psg:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for f in (psg, hyp):
                if f:
                    paths.append(os.path.join(tmp, f.name))
                    with open(paths[-1], "wb") as out:
                        out.write(f.getbuffer())
            try:
                x, y = load_edf(*paths)
            except Exception as e:
                st.error(f"Could not read this recording. It needs an 'EEG Fpz-Cz' channel. ({e})")

if x is not None and len(x):
    prob = model().predict(x, batch_size=64, verbose=0)
    pred = prob.argmax(1)
    cols = st.columns(5)
    for i, c in enumerate(cols):
        c.metric(CLASSES[i], f"{(pred == i).sum() / 2:.0f} min")
    hypnogram(pred, "Model prediction")
    if y is not None and (y >= 0).any():
        hypnogram(y, "Expert scoring")
        st.metric("Agreement on these epochs", f"{(pred[y >= 0] == y[y >= 0]).mean():.1%}")
    i = st.slider("Inspect epoch", 1, len(x), 1) - 1
    st.line_chart(x[i, :, 0])
    st.write(f"Epoch {i + 1}: **{CLASSES[pred[i]]}**")
    st.bar_chart(pd.DataFrame({"probability": prob[i]}, index=CLASSES))
    out = pd.DataFrame(prob, columns=CLASSES)
    out.insert(0, "predicted", [CLASSES[p] for p in pred])
    st.download_button("Download predictions (CSV)", out.to_csv(index_label="epoch"), "predictions.csv")
