"""Download 1 shard (~110K real human handwritten words, CC0) of
verbrannter/handwriting_recognition_from_kaggle and cache 45,000 clean stretch-fill-v2
canvases + exact lowercase texts for v3 Auxiliary CTC + Teacher Distillation."""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from common import canonical_canvas, load_bip39_words

DATA_DIR = Path(__file__).parent / "data"


def main() -> None:
    out_npz = DATA_DIR / "kaggle_handwriting_clean.npz"
    out_txt = DATA_DIR / "kaggle_handwriting_texts.json"
    if out_npz.exists() and out_txt.exists():
        print(f"Already cached: {out_npz}")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pq = hf_hub_download(
        "verbrannter/handwriting_recognition_from_kaggle",
        "data/train-00000-of-00003.parquet",
        repo_type="dataset",
    )
    print("Downloaded shard:", pq)
    ds = load_dataset("parquet", data_files={"train": pq}, split="train")
    print("Columns:", ds.column_names, "rows:", len(ds), "sample:", {k: (type(v).__name__ if k == "image" else v) for k, v in ds[0].items()})

    # Detect text column name dynamically
    text_col = next((c for c in ["text", "IDENTITY", "label", "identity"] if c in ds.column_names), None)
    img_col = next((c for c in ["image", "img"] if c in ds.column_names), None)
    assert text_col and img_col, f"unexpected columns: {ds.column_names}"

    words = load_bip39_words()
    w2i = {w: i for i, w in enumerate(words)}

    canvases = []
    labels = []
    texts = []
    bip39_hits = 0
    cap = 45000

    for row in ds:
        raw = str(row[text_col] or "").strip()
        if not raw or raw.upper() in ("UNREADABLE", "EMPTY", "NONE", "NAN"):
            continue
        clean = re.sub(r"[^a-z]", "", raw.lower())
        if len(clean) < 3 or len(clean) > 10:
            continue
        im = row[img_col]
        if im is None:
            continue
        gray = np.array(im.convert("L"), dtype=np.uint8)
        if gray.shape[0] < 10 or gray.shape[1] < 14:
            continue
        wid = w2i.get(clean, -1)
        if wid >= 0:
            bip39_hits += 1
        canvases.append(canonical_canvas(gray))
        labels.append(wid)
        texts.append(clean)
        if len(canvases) >= cap:
            break

    arr_c = np.stack(canvases, axis=0)
    arr_y = np.array(labels, dtype=np.int32)
    np.savez_compressed(out_npz, canvases=arr_c, labels=arr_y)
    out_txt.write_text(json.dumps(texts))
    print(f"Cached {len(texts)} real Kaggle handwritten words (bip39_hits={bip39_hits}) -> {out_npz} ({out_npz.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
