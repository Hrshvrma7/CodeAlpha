# Handwritten Character Recognition

CNN-based recognition of handwritten digits and characters, trained on
**MNIST** (digits) and **EMNIST** (full alphanumeric character sets), with a
bonus module showing how to extend to **full word/sentence recognition**
using a CRNN + CTC pipeline.

## Project structure

```
handwriting_recognition/
├── data.py              # MNIST / EMNIST loading + preprocessing
├── model.py              # CharCNN architecture (single-character classifier)
├── train.py               # Training loop, checkpointing, early stopping
├── predict.py             # Run inference on a single image file
├── crnn_extension.py     # Bonus: CRNN + CTC for word/sentence recognition
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Datasets download automatically the first time you train (via
`torchvision.datasets`), so no manual dataset prep is needed.

## Training

**Digits only (MNIST, 10 classes):**
```bash
python train.py --dataset mnist --epochs 10
```

**Full alphanumeric characters (EMNIST):**
```bash
# 'balanced' = 47 classes (digits + letters, merges visually-similar case pairs)
python train.py --dataset emnist --emnist-split balanced --epochs 15

# other options: 'digits' (10), 'letters' (26), 'byclass' (62, full case-sensitive)
python train.py --dataset emnist --emnist-split byclass --epochs 20 --batch-size 256
```

Training saves the best checkpoint to `checkpoints/best_model.pt` and a
per-epoch loss/accuracy log to `checkpoints/history.json`. Expected accuracy:
~99% on MNIST, ~88-90% on EMNIST-balanced with this architecture.

## Inference

```bash
python predict.py --checkpoint checkpoints/best_model.pt --image my_char.png
```

Works with photos or scans of a single handwritten character — the script
handles grayscale conversion, resizing, and color inversion automatically.

## Architecture

`CharCNN` (in `model.py`) is a compact 3-block CNN:

- **Block 1–2**: two 3×3 conv layers + BatchNorm + ReLU, followed by
  max-pooling and dropout (28×28 → 14×14 → 7×7)
- **Block 3**: conv layer + global average pooling → 128-d feature vector
- **Classifier**: fully-connected head with dropout → class logits

Data augmentation (random rotation/translation/scale) is applied during
training to improve robustness to natural handwriting variation.

## Web app (Streamlit)

A ready-to-run web interface (`app.py`) lets you either draw a digit on a
canvas or upload an image, and see live predictions from your trained model.

```bash
pip install -r requirements.txt   # now also installs streamlit + streamlit-drawable-canvas
streamlit run app.py
```

This opens a browser tab at `http://localhost:8501`. By default it looks for
your checkpoint at `checkpoints/best_model.pt` (editable in the sidebar).

## Web app (Streamlit)

A ready-to-run web interface (`app.py`) lets you either draw on a canvas or
upload an image, and see live predictions from your trained model.

```bash
pip install -r requirements.txt   # now also installs streamlit, streamlit-drawable-canvas, scipy
streamlit run app.py
```

This opens a browser tab at `http://localhost:8501`. By default it looks for
your checkpoint at `checkpoints/best_model.pt` (editable in the sidebar).

**Two modes** (choose in the sidebar):
- **Single character**: classifies the whole image as one character (the
  original behavior).
- **Multiple characters**: segments the image into individual characters
  first (via connected-component analysis in `segment.py`), classifies each
  one separately, then joins the results into a string. This is what lets
  the app correctly read something like "11" instead of misreading two
  squashed-together digits as an unrelated single character.

### Known limitations of "Multiple characters" mode

Segmentation works by detecting disconnected blobs of ink, so it assumes
printed/block-style handwriting with **visible gaps** between characters.
It does not handle:
- Cursive or touching/overlapping characters (they'll be read as one blob).
- Very heavily compressed/low-resolution images, where thin curved strokes
  (e.g. 'S') can fragment into pieces too small to survive noise filtering.

Background/lighting detection uses Otsu's method (an automatic threshold
based on the image's overall brightness histogram) rather than sampling a
single pixel, so it's robust to photo shadows, vignetting, and uneven
lighting -- a single-corner-pixel check was tried first and failed on real
photos (a shadowed corner caused an entire page to be misread as one blob).

For robust, general-purpose sequence recognition that doesn't depend on
visible gaps or image quality, the correct long-term approach is the CRNN +
CTC pipeline sketched in `crnn_extension.py`, which learns to read sequences
end-to-end without explicit segmentation.

## Extending to words and sentences (CRNN)

Single-character classification doesn't scale to full words or sentences
because you'd need to first segment the image into individual characters —
which is unreliable for cursive or touching handwriting.

`crnn_extension.py` sketches the standard solution used in production OCR
systems: a **CRNN (Convolutional Recurrent Neural Network)** trained with
**CTC (Connectionist Temporal Classification) loss**:

```
image (32 x W) --CNN--> feature sequence --BiLSTM--> per-timestep
    character probabilities --CTC--> decoded string
```

This avoids manual character segmentation entirely: the CNN extracts a
sequence of features along the image width, a bidirectional LSTM models
context across the sequence, and CTC loss lets the model learn alignment
between the image and the target text automatically during training.

To actually train this, you'd need a word/line-level dataset such as the
**IAM Handwriting Database** (image + transcript pairs) — the module
includes a training loop sketch and a greedy CTC decoder to get you
started; a beam-search decoder (optionally with a language model) would
improve accuracy further.

## Notes

- Increase `--epochs` and use a GPU for EMNIST `byclass` (62 classes) —
  it's a harder, larger dataset than MNIST.
- The color-inversion heuristic in `predict.py` assumes photos/scans have a
  light background; skip it if you're feeding in already-preprocessed
  MNIST/EMNIST-style images.