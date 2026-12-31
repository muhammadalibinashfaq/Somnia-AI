# SOMNIA AI
Five-class sleep staging (Wake, N1, N2, N3, REM) from single-channel EEG. AI335 Deep Learning project, NIIT.

**Live app:** ADD LINK

| Model | Accuracy | Macro-F1 | Kappa | Params |
|---|---|---|---|---|
| 1D-CNN | 82.39% | 74.63% | 0.7573 | 119,685 |
| LSTM | 77.52% | 71.36% | 0.6983 | 66,949 |
| **CNN-LSTM** | **83.37%** | **76.77%** | **0.7712** | 115,205 |

Data: Sleep-EDF Expanded (PhysioNet), 10 subjects, 20 nights. Train 1,2,3,4,7,8,9; validation 0; test 5,6.
Limits: two test subjects, weak N1 (F1 39.23%), not a clinical device.

## Run
    pip install -r requirements.txt
    python make_sample.py
    streamlit run app.py

## Publish
1. Add model/CNN_LSTM.keras and sample/test_night.npz.
2. Create an empty GitHub repo `somnia-ai`, then:

        git init -b main && git add . && git commit -m "SOMNIA AI v1.0"
        git remote add origin https://github.com/YOUR_USERNAME/somnia-ai.git
        git push -u origin main
        git tag v1.0 && git push origin v1.0

3. On GitHub: Releases > Draft a new release > choose v1.0.
4. share.streamlit.io > Create app > this repo, `app.py`. Advanced settings: Python 3.11.
