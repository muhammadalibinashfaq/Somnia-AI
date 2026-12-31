"""Run once on your PC: makes a 3-hour demo clip from test subject 5."""
import numpy as np
from mne.datasets.sleep_physionet.age import fetch_data
from preprocess import load_edf

x, y = load_edf(*fetch_data(subjects=[5], recording=[1])[0])
start = max(0, np.where(y > 0)[0][0] - 20)
np.savez_compressed("sample/test_night.npz", x=x[start:start + 360], y=y[start:start + 360])
print("Saved sample/test_night.npz")
