# Acoustic Keystroke Recovery

> **Recovering typed text from microphone audio alone — an acoustic side-channel attack on keyboards.**

A full end-to-end ML pipeline: raw microphone audio → per-keystroke mel-spectrogram → CNN / CoAtNet classifier → recovered text.  
Reproduces and extends Harrison et al., IEEE EuroS&PW 2023 ([arXiv:2308.01074](https://arxiv.org/abs/2308.01074)).

---

## Ethics Statement

**This project is defensive security research.**

- All data collection uses **only the author's own typing** on their own device.
- No third-party keystrokes are captured or analysed without explicit informed consent.
- Demo strings are throwaway test phrases; no real credentials are involved.
- The goal is to **demonstrate the vulnerability and its countermeasures** so people can protect themselves, not to enable attacks.

Countermeasure advice: use an on-screen keyboard for passwords, enable typing-sound masking (e.g., white noise), prefer keyboards on padded surfaces, and keep untrusted microphones away from sensitive typing sessions.

---

## How it Works

```
microphone → [collect_data.py] → continuous WAV + label CSV
                                         |
                               [isolate.py] → per-keystroke clips
                                         |
                               [dataset.py] → 64×64 log-mel spectrograms
                                         |
                                [train.py] → BaselineCNN or CoAtNet-0
                                         |
                              [evaluate.py] → accuracy, confusion matrix
                                         |
                                 [demo.py] → recovered text (+ LM correction)
```

Each keystroke produces a characteristic acoustic signature determined by its
position on the keyboard and the force of the strike.  A mel-spectrogram
captures the relevant frequency content, and a vision classifier maps that
"image" back to a key label.

---

## Results

36 classes (`a`–`z`, `0`–`9`), ~25 presses per key, 160-clip held-out test set.

| Model                      | Test top-1 | Test top-5 | Notes                                  |
|----------------------------|------------|------------|----------------------------------------|
| BaselineCNN                | 76.3%      | 96.9%      | From-scratch control                   |
| **CoAtNet-0 (fine-tuned)** | **91.9%**  | **99.4%**  | Compares to ≈95% in the paper          |

**These are same-session numbers** — train and test clips come from one recording, so
they share microphone placement, room noise, input gain, and typing rhythm. That
matches the realistic threat model (an attacker records the victim's keyboard, then
attacks further typing from the same setup), but it does *not* mean the model
transfers to an arbitrary new recording: on an independent session, accuracy falls
to roughly 40%. Closing that cross-session gap — multi-session collection,
audio-domain augmentation, and leave-one-session-out evaluation — is the active work.

Top-5 at 99.4% is what makes the language-model stage in [decode.py](decode.py)
viable: even when the top guess is wrong, the correct key is nearly always among the
candidates.

![Confusion matrix](results/confusion_coatnet.png)

Errors are overwhelmingly between *physically adjacent* keys (v↔c, x↔z, k↔j, 8↔9),
which is evidence the classifier learned genuine keystroke acoustics rather than
recording artifacts.

![Per-key accuracy](results/per_key_accuracy_coatnet.png)
![Training curves](results/training_curves_coatnet.png)

---

## Setup

**Requirements:** Python 3.9+, a working microphone, ~4 GB disk for data.

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install PyTorch (CPU — replace with CUDA wheel if you have a GPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining dependencies
pip install -r requirements.txt
```

> **CUDA GPU:** replace step 2 with  
> `pip install torch --index-url https://download.pytorch.org/whl/cu118`  
> Training CoAtNet on CPU is ~10× slower but still feasible for this dataset size.

---

## Usage

### Step 1 — Collect data  `collect_data.py`

**Guided mode** (recommended for initial dataset — 25 presses × 36 keys = 900 clips):
```bash
python collect_data.py guided session01
```
The script prompts you key-by-key and counts presses automatically.

**Free mode** (for longer natural-text sessions or robustness experiments):
```bash
python collect_data.py free session02
```
Press **Esc** to stop recording.

Output: `data/raw/session01.wav` and `data/raw/session01.csv`

---

### Step 2 — Extract keystroke clips  `isolate.py`

```bash
python isolate.py data/raw/session01.wav data/raw/session01.csv
```

The script:
- Extracts one 250 ms clip per labeled keystroke into `data/clips/session01/<key>/`
- Reports isolation quality (precision / recall / F1) by comparing onset detection to ground truth — **report this number separately from classifier accuracy**

Output: `data/clips/session01/a/a_0000.wav`, `a_0001.wav`, …

---

### Step 3 — Train  `train.py`

Start with the baseline to verify the pipeline end-to-end:
```bash
python train.py --model baseline
```

Then reproduce the paper result:
```bash
python train.py --model coatnet
```

Quick smoke-test (2 epochs, checks nothing crashes):
```bash
python train.py --model baseline --smoke
```

Output: `saved_models/best_baseline.pt`, `results/history_baseline.json`

---

### Step 4 — Evaluate  `evaluate.py`

```bash
python evaluate.py --model baseline
python evaluate.py --model coatnet
```

Generates:
- `results/confusion_<model>.png` — 36×36 normalised confusion matrix
- `results/per_key_accuracy_<model>.png` — bar chart
- `results/training_curves_<model>.png` — loss + val accuracy over epochs
- Console: classification report and top-10 most confused key pairs

---

### Step 5 — Demo  `demo.py`

```bash
# Greedy inference
python demo.py data/raw/session01.wav --model coatnet

# With LM word correction (if you know word lengths)
python demo.py data/raw/demo_phrase.wav --model coatnet --lm --word-lengths 5 5
```

The demo prints per-keystroke top-3 predictions, then the recovered string with
a typing animation — useful for the video.

---

## Project Structure

```
acoustic-keystroke-recovery/
├── config.py          All hyperparameters and paths (edit here first)
├── collect_data.py    Stage A: synchronized mic + keyboard logger
├── isolate.py         Stage B: onset detection + clip extraction
├── dataset.py         Stage C: mel-spectrogram feature extraction + Dataset
├── models.py          Stage D: BaselineCNN and CoAtNet-0
├── train.py           Stage D: training loop, SpecAugment, checkpointing
├── evaluate.py        Stage F: confusion matrix, accuracy plots
├── decode.py          Stage E: noisy-channel LM word correction
├── demo.py            Full inference pipeline on a WAV file
├── requirements.txt
└── data/              (git-ignored)
    ├── raw/           WAV + CSV files from collect_data.py
    └── clips/         Per-keystroke clips from isolate.py
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| `PROCESS_SR = 16 kHz` | Matches the paper; keyboard energy lives below 8 kHz |
| 250 ms window (80 + 170 ms) | Captures both push peak and release peak; 80 ms pre-padding absorbs OS keyboard latency |
| 64×64 log-mel | ~44 natural time frames zero-padded to 64; matches both CNN and CoAtNet input |
| SpecAugment during training | Dataset is small (~900 clips); masking prevents freq/time overfitting |
| Stratified train/val/test split | Ensures equal class representation; no leakage between presses |
| CoAtNet first-conv patched (RGB→gray) | Averages pretrained ImageNet weights across 3 channels; preserves transfer |

---

## Robustness Experiments (run after baseline works)

- **Distance:** record at 10 cm, 30 cm, 1 m — accuracy vs. distance curve
- **Background noise:** fan/music playing — accuracy vs. SNR
- **Over a call:** record Zoom/Teams system audio — expect ~3–5 pp drop
- **Cross-keyboard:** train on keyboard A, test on keyboard B — expect large drop; honest and interesting
- **Defense:** background white noise — measure how much accuracy falls

Each sweep is its own `collect_data.py free` session; run the same pipeline.

---

## References

1. Harrison, Toreini & Mehrnezhad, *"A Practical Deep Learning-Based Acoustic Side Channel Attack on Keyboards"*, IEEE EuroS&PW 2023. [arXiv:2308.01074](https://arxiv.org/abs/2308.01074)
2. Asonov & Agrawal, *"Keyboard Acoustic Emanations"*, IEEE S&P 2004.
3. Zhuang, Zhou & Tygar, *"Keyboard Acoustic Emanations Revisited"*, ACM CCS 2005.
4. Berger, Mukamel & Wool, *"Catching the Bandit"*, USENIX Security 2006.

---

## License

MIT — see [LICENSE](LICENSE).  
This code is provided for educational and defensive security research purposes only.
