"""Extract real aged/degraded/messy English handwriting words from cached Hugging Face datasets:
  1. muhammad0-0hreden/bentham (860 real 18th-19th c. archival English manuscript lines)
  2. avi-kai/Medical_Prescription_Handwritten_Words (real handwritten prescription words)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset
from PIL import Image

from common import canonical_canvas, load_bip39_words
from prepare_data import segment_line_into_word_crops

DATA_DIR = Path(__file__).parent / "data"


def main() -> None:
    out_npz = DATA_DIR / "archival_handwriting_clean.npz"
    out_txt = DATA_DIR / "archival_handwriting_texts.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    words = load_bip39_words()
    w2i = {w: i for i, w in enumerate(words)}

    all_c: list[np.ndarray] = []
    all_y: list[int] = []
    all_t: list[str] = []

    # 1. Bentham Historical English Manuscripts (aged, stained, bleed-through paper)
    ds_b = load_dataset("muhammad0-0hreden/bentham")
    b_count = 0
    b_bip39 = 0
    for split in ds_b.keys():
        for row in ds_b[split]:
            im = row["image"]
            raw = str(row["text"] or "").strip()
            if im is None or not raw:
                continue
            gray = np.array(im.convert("L"), dtype=np.uint8)
            tokens = [t for t in raw.split() if t]
            if not tokens:
                continue
            crops = [gray] if len(tokens) == 1 else segment_line_into_word_crops(gray, len(tokens))
            for crop, tok in zip(crops, tokens):
                clean = re.sub(r"[^a-z]", "", tok.lower())
                if len(clean) < 3 or len(clean) > 10 or crop.shape[0] < 8 or crop.shape[1] < 10:
                    continue
                wid = w2i.get(clean, -1)
                if wid >= 0:
                    b_bip39 += 1
                all_c.append(canonical_canvas(crop))
                all_y.append(wid)
                all_t.append(clean)
                b_count += 1
    print(f"Bentham archival: extracted {b_count} real words (bip39_hits={b_bip39})")

    # 2. Medical Prescription Handwritten Words (word label is in filename when non-numeric)
    ds_m = load_dataset("avi-kai/Medical_Prescription_Handwritten_Words")
    m_count = 0
    for split in ds_m.keys():
        for row in ds_m[split]:
            im = row["image"]
            fn = getattr(im, "filename", "") or ""
            stem = Path(fn).stem
            clean = re.sub(r"[^a-z]", "", stem.lower())
            if len(clean) < 3 or len(clean) > 12:
                continue
            gray = np.array(im.convert("L"), dtype=np.uint8)
            if gray.shape[0] < 8 or gray.shape[1] < 10:
                continue
            all_c.append(canonical_canvas(gray))
            all_y.append(w2i.get(clean, -1))
            all_t.append(clean)
            m_count += 1
    print(f"Medical prescriptions: extracted {m_count} real labeled words")

    arr_c = np.stack(all_c, axis=0)
    arr_y = np.array(all_y, dtype=np.int32)
    np.savez_compressed(out_npz, canvases=arr_c, labels=arr_y)
    out_txt.write_text(json.dumps(all_t))
    print(f"Saved archival+messy cache: {len(all_t)} words (bip39_hits={(arr_y>=0).sum()}) -> {out_npz} ({out_npz.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
