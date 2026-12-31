from pathlib import Path
import tempfile

import streamlit as st

st.set_page_config(page_title="SOMNIA AI", page_icon="🌙", layout="wide")

# -----------------------------
# Project settings
# -----------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATHS = [ROOT / "model" / "CNN_LSTM.keras", ROOT / "CNN_LSTM.keras"]
SAMPLE_PATHS = [ROOT / "sample" / "test_night.npz", ROOT / "test_night.npz"]
LIVE_APP_URL = "https://somnia-ai-2f6whcmgdk2camroyxfgnl.streamlit.app/"
GITHUB_RELEASE_URL = "https://github.com/muhammadalibinashfaq/Somnia-AI/releases/tag/v1.0"


def first_existing(paths):
    for path in paths:
        if path.is_file():
            return path
    return None


MODEL_PATH = first_existing(MODEL_PATHS)
SAMPLE_PATH = first_existing(SAMPLE_PATHS)

# -----------------------------
# Required project libraries
# -----------------------------
try:
    import numpy as np
    import pandas as pd
    from preprocess import CLASSES, load_edf
except Exception as exc:
    st.title("🌙 SOMNIA AI")
    st.error("The app could not import its project files.")
    st.write("Make sure `preprocess.py` is in the same GitHub repository as `app.py`.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()


@st.cache_resource(show_spinner="Loading the sleep-stage model...")
def get_model(model_path):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)


def read_uploaded_edf(psg_file, hyp_file=None):
    """Save uploaded EDF files temporarily and pass their paths to the project preprocessor."""
    with tempfile.TemporaryDirectory() as temp_dir:
        psg_path = Path(temp_dir) / Path(psg_file.name).name
        psg_path.write_bytes(psg_file.getvalue())
        paths = [str(psg_path)]

        if hyp_file is not None:
            hyp_path = Path(temp_dir) / Path(hyp_file.name).name
            hyp_path.write_bytes(hyp_file.getvalue())
            paths.append(str(hyp_path))

        eeg, labels = load_edf(*paths)
        return np.asarray(eeg), None if labels is None else np.asarray(labels)


def run_prediction(eeg):
    model = get_model(str(MODEL_PATH))
    output = model.predict(eeg, verbose=0)

    if isinstance(output, (list, tuple)):
        output = output[0]

    probabilities = np.asarray(output, dtype=np.float32)
    if probabilities.ndim != 2:
        raise ValueError(f"Expected model output with 2 dimensions, got {probabilities.shape}.")
    if probabilities.shape[0] != len(eeg):
        raise ValueError("The model output does not match the number of EEG epochs.")
    if probabilities.shape[1] != len(CLASSES):
        raise ValueError(
            f"Model returned {probabilities.shape[1]} classes, but preprocess.py defines {len(CLASSES)}."
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("The model returned invalid numbers.")

    # Convert logits to probabilities only when the output is not already softmax.
    sums = probabilities.sum(axis=1, keepdims=True)
    is_probability = (
        np.all(probabilities >= 0)
        and np.all(probabilities <= 1)
        and np.allclose(sums, 1.0, atol=1e-3)
    )
    if is_probability:
        probabilities = probabilities / np.maximum(sums, 1e-8)
    else:
        values = probabilities - probabilities.max(axis=1, keepdims=True)
        exp_values = np.exp(values)
        probabilities = exp_values / np.maximum(exp_values.sum(axis=1, keepdims=True), 1e-8)

    return probabilities


# -----------------------------
# Simple page design
# -----------------------------
st.markdown(
    """
    <style>
    .stApp { background: #0b1220; }
    h1, h2, h3, p, label { color: #edf1f7; }
    [data-testid="stMetric"] {
        background: #151f30;
        border: 1px solid #29364a;
        padding: 16px;
        border-radius: 12px;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 9px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌙 SOMNIA AI")
st.subheader("Sleep Stage Classification Using Single-Channel EEG")
st.write(
    "Upload a Sleep-EDF recording or use the held-out sample to classify 30-second EEG epochs."
)
st.caption("Research prototype only — not intended for medical diagnosis or treatment.")

link1, link2 = st.columns(2)
with link1:
    st.link_button("Open Live App ↗", LIVE_APP_URL, use_container_width=True)
with link2:
    st.link_button("GitHub Release · v1.0 ↗", GITHUB_RELEASE_URL, use_container_width=True)

st.divider()
st.header("Run an analysis")

if MODEL_PATH is None:
    st.error("Model file not found. Add `CNN_LSTM.keras` to the `model` folder in your repository.")

source_options = []
if SAMPLE_PATH is not None:
    source_options.append("Use held-out sample")
source_options.append("Upload EDF recording")
source = st.radio("Choose input", source_options, horizontal=True)

with st.form("analysis_form"):
    psg_file = None
    hyp_file = None

    if source == "Upload EDF recording":
        psg_file = st.file_uploader("PSG recording (.edf)", type=["edf"])
        hyp_file = st.file_uploader(
            "Expert hypnogram (.edf) — optional", type=["edf"]
        )
    else:
        st.info("The included held-out sample will be used for this analysis.")

    run_button = st.form_submit_button("Run sleep-stage analysis", type="primary", use_container_width=True)

if run_button:
    if MODEL_PATH is None:
        st.error("Cannot run analysis because `CNN_LSTM.keras` is missing.")
    else:
        try:
            with st.spinner("Preparing EEG data and running the model..."):
                if source == "Use held-out sample":
                    with np.load(SAMPLE_PATH, allow_pickle=False) as sample:
                        if "x" not in sample.files:
                            raise ValueError("The sample file does not contain an 'x' array.")
                        eeg = np.asarray(sample["x"])
                        labels = np.asarray(sample["y"]) if "y" in sample.files else None
                else:
                    if psg_file is None:
                        raise ValueError("Please upload a PSG EDF file first.")
                    eeg, labels = read_uploaded_edf(psg_file, hyp_file)

                eeg = np.asarray(eeg, dtype=np.float32)
                if eeg.ndim != 3 or eeg.shape[0] == 0:
                    raise ValueError(
                        f"EEG data must have shape (epochs, samples, channels). Received {eeg.shape}."
                    )
                eeg = np.nan_to_num(eeg, nan=0.0, posinf=0.0, neginf=0.0)

                probabilities = run_prediction(eeg)
                predicted = probabilities.argmax(axis=1)

                labels = None if labels is None else np.asarray(labels).reshape(-1)
                if labels is not None and len(labels) != len(predicted):
                    labels = None

                result = pd.DataFrame(
                    probabilities,
                    columns=[f"probability_{name}" for name in CLASSES],
                )
                result.insert(0, "confidence", probabilities.max(axis=1).round(4))
                result.insert(0, "predicted_stage", [str(CLASSES[i]) for i in predicted])
                result.insert(0, "epoch", np.arange(1, len(predicted) + 1))

                if labels is not None:
                    valid = (labels >= 0) & (labels < len(CLASSES))
                    expert_names = [
                        str(CLASSES[int(v)]) if ok else "Unavailable"
                        for v, ok in zip(labels, valid)
                    ]
                    result.insert(2, "expert_stage", expert_names)
                    agreement = (
                        float(np.mean(predicted[valid] == labels[valid]) * 100)
                        if np.any(valid)
                        else None
                    )
                else:
                    agreement = None

                st.session_state["somnia_result"] = result
                st.session_state["somnia_agreement"] = agreement
                st.session_state["somnia_source"] = source

        except Exception as exc:
            st.error("Analysis could not be completed. Check the file and project setup.")
            st.code(f"{type(exc).__name__}: {exc}")


# -----------------------------
# Results (kept after Streamlit reruns)
# -----------------------------
if "somnia_result" in st.session_state:
    result = st.session_state["somnia_result"]
    predicted_names = result["predicted_stage"]
    counts = predicted_names.value_counts().reindex([str(c) for c in CLASSES], fill_value=0)
    total_epochs = len(result)
    sleep_epochs = total_epochs - int(counts.iloc[0]) if len(counts) else 0
    mean_confidence = float(result["confidence"].mean() * 100)

    st.divider()
    st.header("Analysis results")
    st.caption(f"Input: {st.session_state.get('somnia_source', 'Recording')}")

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("EEG epochs", f"{total_epochs:,}")
    metric2.metric("Recording length", f"{total_epochs * 0.5:.1f} minutes")
    metric3.metric("Mean confidence", f"{mean_confidence:.1f}%")

    st.subheader("Sleep-stage distribution")
    distribution = pd.DataFrame({"Epochs": counts})
    st.bar_chart(distribution)

    agreement = st.session_state.get("somnia_agreement")
    if agreement is not None:
        st.metric("Agreement with expert labels", f"{agreement:.1f}%")

    st.subheader("Sleep-stage timeline")
    stage_to_number = {str(name): i for i, name in enumerate(CLASSES)}
    timeline = pd.DataFrame(
        {"Predicted stage": [stage_to_number[name] for name in predicted_names]},
        index=np.arange(1, total_epochs + 1),
    )
    st.line_chart(timeline)
    st.caption("Timeline values map to the stage order defined in preprocess.py.")

    st.subheader("Epoch predictions")
    st.dataframe(result.head(20), use_container_width=True)
    st.download_button(
        "Download all predictions (CSV)",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="somnia_predictions.csv",
        mime="text/csv",
    )

st.divider()
st.caption("SOMNIA AI · CNN–LSTM · Single-channel EEG · Educational research prototype")
