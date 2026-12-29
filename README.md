# Deep Fake Voice Analyzer

A compact, end-to-end audio deepfake detection project built in PyTorch, Librosa, and Streamlit. Given an uploaded speech clip, it estimates whether the voice is **Likely Real (human)** or **Likely AI-Generated (cloned / synthetic)** and reports a confidence score, visual acoustic plots, and (for longer recordings) a window-by-window timeline.

> **Disclaimer:** This is a probabilistic estimate, not proof. Results may be wrong, especially for noisy audio, unseen voice generators, or compressed recordings.

---

## Project Structure

```text
deepfake-voice-analyzer/
├── README.md
├── requirements.txt
├── config.yaml                 # sample rate, duration, n_mels, hyperparameters
├── .gitignore
├── data/
│   ├── raw/                    # downloaded datasets (not committed)
│   ├── processed/              # cached features
│   └── splits/                 # train.csv / val.csv / test.csv (filepath, label)
├── src/
│   ├── __init__.py
│   ├── config.py               # loads config.yaml
│   ├── data/
│   │   ├── prepare_splits.py   # builds CSV splits from dataset
│   │   └── dataset.py          # PyTorch Dataset + DataLoader
│   ├── features/
│   │   └── audio_features.py   # load, resample, trim, pad, MFCC, log-Mel
│   ├── models/
│   │   └── cnn.py              # 4-block CNN architecture (~98k params)
│   ├── train.py                # training loop, SpecAugment, early stopping
│   ├── evaluate.py             # accuracy, F1, ROC-AUC, EER, confusion matrix
│   ├── inference.py            # predict(file) -> label, confidence
│   └── utils.py                # seeding, logging, plotting
├── app/
│   └── streamlit_app.py        # interactive web interface
├── checkpoints/                # best_model.pt
├── reports/
│   └── figures/                # ROC curve, confusion matrix, training curves
├── notebooks/
│   └── 01_eda.ipynb            # exploratory data analysis notebook
└── tests/
    ├── test_features.py
    └── test_inference.py
```

---

## Overview

- **Label Convention:** `0 = Real (bonafide)`, `1 = Fake (spoof / AI-generated)`
- **Audio Preprocessing:** Mono, resampled to 16 kHz, leading/trailing silence trimmed, cropped or zero-padded to 4.0 seconds.
- **Features (`config.yaml`):**
  - Default: **Log-Mel Spectrogram** (`n_fft=1024`, `hop_length=256`, `n_mels=128`, converted to dB, per-sample standardized), shape `(1, 128, 251)`.
  - Alternative: **MFCC** (`n_mfcc=40`), selectable via `features.feature_type: "mfcc"`.
- **Model (`src/models/cnn.py`):** 4 convolutional blocks (`Conv2d → BatchNorm2d → ReLU → MaxPool2d`, channels `16 / 32 / 64 / 128`), `AdaptiveAvgPool2d(1, 1)`, `Dropout(0.4)`, and a single-logit `Linear(128, 1)` head (97,521 trainable parameters).
- **Training:** `BCEWithLogitsLoss` with automatic `pos_weight` for class imbalance, `AdamW` (`lr=1e-3`), `ReduceLROnPlateau`, SpecAugment-style time/frequency masking, optional Gaussian waveform noise, early stopping on validation loss.
- **Long Audio Inference:** Clips longer than 4 s are split into overlapping 4 s windows (2 s hop by default) and probabilities are averaged.

---

## Setup

**Requirements:** Python 3.10+ and (for `.mp3` / `.m4a` decoding) [FFmpeg](https://ffmpeg.org/) installed on your system `PATH`.

```bash
cd deepfake-voice-analyzer

# Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Dataset Instructions (Manual Download — Nothing Is Downloaded Automatically)

### 1. Primary Dataset: ASVspoof 2019 Logical Access (LA)

1. Download **`LA.zip`** from the official ASVspoof 2019 distribution:
   - Official website: <https://www.asvspoof.org/index2019.html>
   - Direct mirror (University of Edinburgh DataShare): <https://datashare.ed.ac.uk/handle/10283/3336>
2. Extract `LA.zip` into `data/raw/` so the folder structure looks like:

```text
data/raw/LA/
├── ASVspoof2019_LA_cm_protocols/
│   ├── ASVspoof2019.LA.cm.train.trn.txt
│   ├── ASVspoof2019.LA.cm.dev.trl.txt
│   └── ASVspoof2019.LA.cm.eval.trl.txt
├── ASVspoof2019_LA_train/flac/*.flac
├── ASVspoof2019_LA_dev/flac/*.flac
└── ASVspoof2019_LA_eval/flac/*.flac
```

3. Build the official **speaker-disjoint** CSV splits (`train.csv`, `val.csv`, `test.csv`) and automatically verify zero speaker overlap:

```bash
python -m src.data.prepare_splits --mode asvspoof2019_la --asvspoof-root data/raw/LA
```

### 2. Optional Secondary Datasets (Cross-Dataset Evaluation)

To evaluate generalization on **Fake-or-Real (FoR)**, **WaveFake**, or **In-the-Wild**, create a CSV with columns `filepath,label` (or `path,label`), where `0 = real` and `1 = fake`, then normalize/validate it:

```bash
python -m src.data.prepare_splits \
  --mode csv \
  --input-csv data/raw/in_the_wild_raw.csv \
  --output-csv data/splits/in_the_wild_test.csv \
  --audio-root data/raw/in_the_wild \
  --source-name "In-the-Wild"
```

---

## Training

Adjust hyperparameters, feature type (`log_mel` vs `mfcc`), augmentation, or compute device in `config.yaml`, then run:

```bash
python -m src.train --config config.yaml
```

Artifacts produced:
- Best checkpoint: `checkpoints/best_model.pt`
- Training curves: `reports/figures/training_curves.png`
- Epoch log CSV: `reports/training_history.csv`

---

## Evaluation

Evaluate on the official ASVspoof 2019 LA eval split:

```bash
python -m src.evaluate --config config.yaml
```

To also measure **cross-dataset generalization** on a second dataset CSV:

```bash
python -m src.evaluate \
  --config config.yaml \
  --secondary-csv data/splits/in_the_wild_test.csv \
  --secondary-name "In-the-Wild"
```

Metrics reported: **Accuracy, Precision, Recall, F1, ROC-AUC, and Equal Error Rate (EER)**.
Artifacts saved to `reports/figures/` (`confusion_matrix.png`, `roc_curve.png`, plus secondary plots if provided) and `reports/evaluation_metrics.json`.

---

## Running the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Upload a `.wav`, `.mp3`, `.flac`, `.ogg`, or `.m4a` recording to listen to it, inspect the waveform and log-Mel spectrogram, view the verdict and confidence score, and inspect the overlapping-window timeline for clips longer than 4 seconds.

---

## Running Unit Tests

```bash
pytest -v
```

---

## Results

Update this table after running `python -m src.train` and `python -m src.evaluate`:

| Dataset | Feature | Accuracy | Precision | Recall | F1 | ROC-AUC | EER (%) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| ASVspoof 2019 LA (eval) | log-Mel (128) | TBD | TBD | TBD | TBD | TBD | TBD |
| ASVspoof 2019 LA (eval) | MFCC (40) | TBD | TBD | TBD | TBD | TBD | TBD |
| Cross-Dataset (e.g., In-the-Wild) | log-Mel (128) | TBD | TBD | TBD | TBD | TBD | TBD |

---

## Limitations

- **Unseen voice generators:** New TTS and voice-cloning systems (diffusion, neural codec language models) differ from the spoofing algorithms in ASVspoof 2019 LA and can degrade detection accuracy.
- **Channel & compression mismatch:** Heavy MP3/AAC compression, telephony codecs, background noise, or room reverberation can trigger false positives on genuine human voices.
- **Short or silent clips:** Very short clips (< 1 second) or mostly silent audio carry little acoustic evidence and rely on zero-padding.
- **Domain gap:** Controlled benchmark recordings do not fully reflect real-world social media or phone call conditions.
- **Probabilistic output:** Raw CNN scores are not forensically definitive and should never be used as sole proof of authenticity or forgery.

---

## Future Work

- Compare log-Mel vs. MFCC vs. Linear Frequency Cepstral Coefficients (LFCC) and phase-based features (e.g., CQT).
- Experiment with modern lightweight backbones (RawNet2, AASIST-mini, or ResNet/ECAPA-TDNN).
- Add codec/noise/reverberation augmentation (e.g., MUSAN, RIR, MP3 re-encoding) to improve real-world robustness.
- Apply temperature scaling or isotonic calibration so displayed confidence reflects empirical reliability.
- Train and evaluate across multiple corpora (ASVspoof 2019 LA + 2021 DF + WaveFake + In-the-Wild).
- Add model explainability (Grad-CAM on spectrograms) to highlight which time–frequency regions drove each decision.
