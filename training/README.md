# Reproducible Compact Model Training (`word-reference.onnx` & `cell-reference.onnx`)

This directory contains the PyTorch training, dataset preparation, calibration, Last-Layer Laplace Gaussian Process (GP), `tract-onnx`-compatible `Cast+Mul` INT8 quantization, surgical Weight-Space Programming (`wsp_edit.py`), and out-of-distribution benchmark scripts used to produce both compact ONNX models in this repository:

| Artifact | Architecture | Size (INT8 + GP) | Rust ONNX ABI |
| :--- | :--- | :---: | :--- |
| `words/models/word-reference.onnx` | `SeqWordNet` + Laplace GP | `850 KB` | `[1, 1, 48, 256] → [1, 2048]` |
| `penlock-scan/models/cell-reference.onnx` | `CellNetV5` + Laplace GP | `226 KB` | `[1, 1, 128, 128] → [1, 29]` |

---

## Setup

```bash
cd training
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Save the baseline teachers before overwriting the bundled models (for distillation):

```bash
mkdir -p data
git show main:words/models/word-reference.onnx > data/shipped-word-reference.onnx
git show main:penlock-scan/models/cell-reference.onnx > data/shipped-cell-reference.onnx
```

---

## 1. Prepare Public Real-Handwriting Datasets

All datasets are public human handwriting corpora (none of the repo sample photos are ever trained on):

```bash
python prepare_data.py                  # EMNIST ByClass (163K train / 27K test real letters)
python prepare_iam_words_clean.py       # IAM Words (57K train, 4.3K val, 4.3K test — val/test held out)
python prepare_kaggle_handwriting.py    # verbrannter/handwriting_recognition_from_kaggle (45K CC0 words)
python prepare_archival_handwriting.py  # Bentham archival + Medical Prescription handwritten words (4K)
python prepare_wild_handwriting.py      # IBM Handwriting Campaign + IMGUR5K real words (59K)
```

---

## 2. Train `word-reference.onnx` (`SeqWordNet` + Laplace GP, `850 KB`)

`SeqWordNet` combines an anisotropic SE-DW backbone preserving `T=32` horizontal frames, a 2-layer 1D Conformer-lite sequence encoder, a PARSeq-style 8-slot positional character cross-attention decoder, a `16 KB` `UINT8` `Gather` BIP39 spelling scorer, a 64-dim whole-word residual head, and a Last-Layer Laplace GP variance gate.

```bash
# Optional intermediate CNN ensemble teachers (v2 + v3):
python train_word.py
python train_word_v2_ctc.py
python train_word_v3_kaggle_ctc.py

# Train SeqWordNet v4 + Greedy Model Soup + Laplace GP + Cast+Mul INT8 ONNX export:
python train_word_v4_seq.py
```

Outputs `runs/word_v4_seq/word-seq-gp-int8.onnx` (`850 KB`) and `word-seq-gp-int8.calibration`.

---

## 3. Train `cell-reference.onnx` (`CellNetV5` + Laplace GP, `226 KB`)

`CellNetV5` crops the exact centered `[32:96, 32:96]` glyph region inside ONNX (`4×` higher effective resolution over `normalised()`'s centered `51×51` glyph), preserves a `4×4` spatial grid, and trains with simulated grey shaded-box Otsu binarization, stroke breaks, border speckles, EMNIST uppercase, and real human-drawn HASYv2 `#`/`-` symbols.

```bash
# Download & cache strictly held-out OOD benchmarks (Chars74K Hnd A-Z + 50/50 HASYv2 split):
python bench_cell_ood.py

# Train CellNetV4 anchor -> CellNetV5 (with disjoint HASYv2 train split + Model Soup + Laplace GP):
python train_cell_v4.py
python train_cell_v5_colab.py
```

Outputs `runs/cell_v5/cell-v5-gp-int8.onnx` (`226 KB`) and evaluates directly against held-out `Chars74K` (`1,430` unseen `A–Z`) and `HASYv2` test (`592` unseen symbols).

---

## 4. Surgical Weight-Space Programming (`wsp_edit.py`)

Both models are trained with Edit-Ready Training (ERT), enabling closed-form rank-1 updates to fix specific misclassifications in milliseconds without retraining:

```bash
python test_wsp_edit.py
```

---

## Notes on `tract-onnx 0.23.5` Quantization

Per-channel `DequantizeLinear(axis=0)` on 4D Conv weights hits a broadcasting bug in `tract-onnx 0.23.5`. `common.py::quantize_onnx_weights_int8` emits explicit `Cast(INT8→FP32) + Mul(reshaped_scale)` nodes (plus `UINT8→INT64` compression for constant index tables), which `tract-onnx` constant-folds at load time with `>0.99998` cosine fidelity and zero runtime dequantization overhead.
