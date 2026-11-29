"""Cache all 115,318 real handwritten words from priyank-m/IAM_words_text_recognition
into canonical stretch-fill-v2 (48x256) canvases for real-data training and evaluation."""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
from datasets import load_dataset

from common import canonical_canvas, load_bip39_words

DATA_DIR = Path(__file__).parent / "data"


def main() -> None:
    out = DATA_DIR / "iam_words_clean.npz"
    if out.exists():
        print(f"Already exists: {out}")
        return

    words = load_bip39_words()
    word_to_id = {w: i for i, w in enumerate(words)}
    ds = load_dataset("priyank-m/IAM_words_text_recognition")

    payload = {}
    for split in ["train", "val", "test"]:
        canvases = []
        labels = []
        matched = 0
        for row in ds[split]:
            txt = (row["text"] or "").strip()
            clean = re.sub(r"[^a-z]", "", txt.lower())
            if len(clean) < 2 or len(clean) > 12:
                continue
            wid = word_to_id.get(clean, -1)
            # In val/test keep all BIP39 words (+ 3000 non-BIP39 for KD/OOD checks); in train keep everything!
            if split == "train" or wid >= 0:
                gray = np.array(row["image"].convert("L"), dtype=np.uint8)
                if gray.shape[0] < 6 or gray.shape[1] < 8:
                    continue
                canvases.append(canonical_canvas(gray))
                labels.append(wid)
                if wid >= 0:
                    matched += 1
        arr_c = np.stack(canvases, axis=0) if canvases else np.zeros((0, 48, 256), dtype=np.uint8)
        arr_y = np.array(labels, dtype=np.int32)
        uniq = len(np.unique(arr_y[arr_y >= 0])) if matched else 0
        print(f"IAM-words {split:5s}: saved={len(arr_y):6d}  bip39_samples={matched:5d}  unique_bip39={uniq}/2048")
        payload[f"{split}_canvases"] = arr_c
        payload[f"{split}_labels"] = arr_y

    np.savez_compressed(out, **payload)
    print(f"Saved -> {out} ({out.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
