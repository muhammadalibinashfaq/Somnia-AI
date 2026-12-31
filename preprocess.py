"""Same preprocessing as the training notebook."""
import mne
import numpy as np

CLASSES = ["Wake", "N1", "N2", "N3", "REM"]
STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
          "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}

def zscore(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)

def load_edf(psg_path, hyp_path=None):
    """Return (epochs[N,3000,1], labels[N] or None). Unscored epochs are -1."""
    raw = mne.io.read_raw_edf(psg_path, include=["EEG Fpz-Cz"], preload=True, verbose=False)
    if raw.info["sfreq"] != 100:
        raw.resample(100, verbose=False)
    raw.filter(0.5, 40, method="fir", verbose=False)
    sig = raw.get_data()[0].astype(np.float32)
    n = len(sig) // 3000
    x = zscore(sig[: n * 3000].reshape(n, 3000))[..., None]
    if hyp_path is None:
        return x, None
    y = np.full(n, -1)
    for a in mne.read_annotations(hyp_path):
        if a["description"] in STAGES:
            start = int(round(a["onset"] / 30))
            y[start : start + int(a["duration"] // 30)] = STAGES[a["description"]]
    return x, y
