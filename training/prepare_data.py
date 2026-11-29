"""Prepare real handwriting caches from Hugging Face EMNIST ByClass + IAM-line."""
from __future__ import annotations

import gzip
import re
import struct
from pathlib import Path
import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image

from common import canonical_canvas, load_bip39_words

DATA_DIR = Path(__file__).parent / "data"


def read_idx_images(gz_path: str) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)
    # EMNIST images are stored transposed (column-major); transpose to upright!
    return np.transpose(arr, (0, 2, 1)).copy()


def read_idx_labels(gz_path: str) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049
        return np.frombuffer(f.read(), dtype=np.uint8).copy()


def prepare_emnist() -> Path:
    out = DATA_DIR / "emnist_byclass_letters.npz"
    if out.exists():
        print(f"EMNIST cache exists: {out}")
        return out

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Use local_files_only=True so this runs fast and offline once downloaded
    files = {}
    for fn in [
        "emnist-byclass-train-images-idx3-ubyte.gz",
        "emnist-byclass-train-labels-idx1-ubyte.gz",
        "emnist-byclass-test-images-idx3-ubyte.gz",
        "emnist-byclass-test-labels-idx1-ubyte.gz",
    ]:
        files[fn] = hf_hub_download("Royc30ne/emnist-byclass", fn, repo_type="dataset", local_files_only=True)

    tr_img = read_idx_images(files["emnist-byclass-train-images-idx3-ubyte.gz"])
    tr_lbl = read_idx_labels(files["emnist-byclass-train-labels-idx1-ubyte.gz"])
    te_img = read_idx_images(files["emnist-byclass-test-images-idx3-ubyte.gz"])
    te_lbl = read_idx_labels(files["emnist-byclass-test-labels-idx1-ubyte.gz"])

    # In EMNIST ByClass: 0-9 = digits, 10-35 = A-Z (uppercase), 36-61 = a-z (lowercase)
    tr_mask = tr_lbl >= 10
    te_mask = te_lbl >= 10

    # Keep balanced subset per class (up to 4000 train, 800 test per class) so memory stays fast & compact
    rng = np.random.default_rng(42)
    def subsample(imgs, lbls, cap):
        keep_imgs, keep_lbls = [], []
        for c in range(10, 62):
            idx = np.nonzero(lbls == c)[0]
            if len(idx) > cap:
                idx = rng.choice(idx, size=cap, replace=False)
            keep_imgs.append(imgs[idx])
            keep_lbls.append(lbls[idx] - 10)  # 0..25 = A-Z, 26..51 = a-z
        return np.concatenate(keep_imgs, axis=0), np.concatenate(keep_lbls, axis=0).astype(np.uint8)

    tr_x, tr_y = subsample(tr_img[tr_mask], tr_lbl[tr_mask], cap=3500)
    te_x, te_y = subsample(te_img[te_mask], te_lbl[te_mask], cap=600)
    np.savez_compressed(out, train_images=tr_x, train_labels=tr_y, test_images=te_x, test_labels=te_y)
    print(f"Saved EMNIST letters cache: train={tr_x.shape}, test={te_x.shape} -> {out}")
    return out


def segment_line_into_word_crops(gray: np.ndarray, n_words: int) -> list[np.ndarray]:
    """Heuristic ink-projection segmentation of an IAM handwritten line into word crops."""
    h, w = gray.shape
    med = float(np.median(gray))
    lo = float(np.min(gray))
    if med - lo < 20:
        return []
    ink = gray < (med - 0.30 * (med - lo))
    col_ink = ink.sum(axis=0)
    # Find runs of non-empty columns
    has_ink = col_ink > 0
    # Close tiny intra-word gaps (up to ~0.18 * height), keep larger inter-word gaps
    gap_thresh = max(4, int(round(h * 0.20)))
    # Identify zero-runs (gaps)
    gaps = []
    in_gap = False
    start = 0
    for x in range(w):
        if not has_ink[x] and not in_gap:
            in_gap = True
            start = x
        elif has_ink[x] and in_gap:
            in_gap = False
            if start > 0:
                gaps.append((x - start, start, x))
    if n_words <= 1:
        xs = np.nonzero(has_ink)[0]
        if len(xs) < 8:
            return []
        return [gray[:, int(xs[0]) : int(xs[-1]) + 1]]

    # Choose the (n_words - 1) widest gaps above minimum width
    wide_gaps = [g for g in gaps if g[0] >= gap_thresh]
    if len(wide_gaps) < n_words - 1:
        # Fall back to widest gaps overall if at least 6px wide
        wide_gaps = [g for g in gaps if g[0] >= 6]
    if len(wide_gaps) < n_words - 1:
        return []
    # Keep top (n_words - 1) widest gaps, sorted left to right
    chosen = sorted(sorted(wide_gaps, key=lambda g: g[0], reverse=True)[: n_words - 1], key=lambda g: g[1])
    cuts = [0] + [(g[1] + g[2]) // 2 for g in chosen] + [w]
    crops = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = gray[:, a:b]
        if seg.shape[1] >= 12:
            crops.append(seg)
    return crops if len(crops) == n_words else []


def prepare_iam_words() -> Path:
    """Extract canonicalized 48x256 real handwritten word crops from Teklia/IAM-line.

    Saves:
      - labeled BIP39 matches (label in 0..2047)
      - unlabeled real English handwritten words (label = -1, used for teacher KL distillation!)
    """
    out = DATA_DIR / "iam_word_canvases.npz"
    if out.exists():
        print(f"IAM word cache exists: {out}")
        return out

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    words = load_bip39_words()
    word_to_id = {w: i for i, w in enumerate(words)}

    ds = load_dataset("Teklia/IAM-line")
    results = {}
    for split in ["train", "validation", "test"]:
        canvases = []
        labels = []
        matched = 0
        for row in ds[split]:
            text = row["text"]
            tokens = [t for t in text.strip().split() if t]
            if not tokens:
                continue
            gray = np.array(row["image"].convert("L"), dtype=np.uint8)
            crops = segment_line_into_word_crops(gray, len(tokens))
            if not crops:
                continue
            for crop, tok in zip(crops, tokens):
                clean = re.sub(r"[^a-z]", "", tok.lower())
                if len(clean) < 3 or len(clean) > 8:
                    continue
                wid = word_to_id.get(clean, -1)
                if wid >= 0:
                    matched += 1
                # Keep all BIP39 matches + up to 25k unlabeled real handwritten words for teacher KD
                if wid >= 0 or (split == "train" and len(canvases) < 28000):
                    canvases.append(canonical_canvas(crop))
                    labels.append(wid)
        results[f"{split}_canvases"] = np.stack(canvases, axis=0) if canvases else np.zeros((0, 48, 256), dtype=np.uint8)
        results[f"{split}_labels"] = np.array(labels, dtype=np.int32)
        print(f"IAM {split}: total_words={len(labels)}, bip39_matched={matched}")

    np.savez_compressed(out, **results)
    print(f"Saved IAM word canvases -> {out}")
    return out


if __name__ == "__main__":
    prepare_emnist()
    prepare_iam_words()
