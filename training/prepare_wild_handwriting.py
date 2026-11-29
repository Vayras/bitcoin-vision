"""Download & canonicalize real in-the-wild handwriting datasets (IBM Handwriting + IMGUR5K + GNHK if cropped)
into exact Rust stretch-fill-v2 (48x256 uint8) for SeqWordNet v4 training.

Strictly keeps ONLY clean alphabetic words (no trailing punctuation drawn in the crop) so character-slot
and CTC supervision have 100% clean image-to-letter alignment.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from common import canonical_canvas, load_bip39_words

DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


def pil_to_gray_u8(img) -> np.ndarray:
    g = img.convert("L")
    arr = np.asarray(g, dtype=np.uint8)
    # Invert if dark background / light ink (rare in IMGUR5K chalkboards/dark-mode notes)
    h, w = arr.shape
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.median(border)) < 110.0:
        arr = 255 - arr
    return arr


def process_split(
    ds_id: str,
    split: str,
    text_key: str,
    img_key: str,
    word_to_idx: dict[str, int],
    max_samples: int,
    out_imgs: list[np.ndarray],
    out_y: list[int],
    out_texts: list[str],
    out_src: list[int],
    src_id: int,
) -> tuple[int, int]:
    t0 = time.time()
    print(f"Loading {ds_id} ({split})...", flush=True)
    ds = load_dataset(ds_id, split=split)
    kept = 0
    bip_hits = 0
    for i, row in enumerate(ds):
        if kept >= max_samples:
            break
        raw_txt = str(row.get(text_key, "") or "").strip()
        # Only keep pure ASCII alphabetic words length 2..14 so image & letters match cleanly
        if not raw_txt or not raw_txt.isascii() or not raw_txt.isalpha():
            continue
        w = raw_txt.lower()
        if len(w) < 2 or len(w) > 14:
            continue
        img = row.get(img_key)
        if img is None:
            continue
        iw, ih = img.size
        if iw < 12 or ih < 10 or iw > 4000 or ih > 2500:
            continue
        # Reject extreme vertical slivers or empty crops
        if ih > iw * 2.5:
            continue
        try:
            gray = pil_to_gray_u8(img)
            # Check there's actual ink contrast
            if int(gray.max()) - int(gray.min()) < 25:
                continue
            can = canonical_canvas(gray)
        except Exception:
            continue
        bi = word_to_idx.get(w, -1)
        out_imgs.append(can)
        out_y.append(bi)
        out_texts.append(w)
        out_src.append(src_id)
        kept += 1
        if bi >= 0:
            bip_hits += 1
        if kept % 5000 == 0:
            print(f"  {ds_id} ({split}): kept={kept} (bip39={bip_hits}) in {time.time()-t0:.1f}s", flush=True)
    print(f"Done {ds_id} ({split}): kept={kept}, bip39={bip_hits} in {time.time()-t0:.1f}s", flush=True)
    return kept, bip_hits


def main() -> None:
    bip39 = load_bip39_words()
    word_to_idx = {w: i for i, w in enumerate(bip39)}

    imgs: list[np.ndarray] = []
    ys: list[int] = []
    texts: list[str] = []
    srcs: list[int] = []

    # 1. Felix92/ibm-handwriting-campaign-word (real multi-writer English cursive/print)
    for sp in ("train", "validation", "test"):
        try:
            process_split(
                "Felix92/ibm-handwriting-campaign-word",
                sp,
                text_key="text",
                img_key="image",
                word_to_idx=word_to_idx,
                max_samples=45000,
                out_imgs=imgs,
                out_y=ys,
                out_texts=texts,
                out_src=srcs,
                src_id=1,
            )
        except Exception as e:
            print(f"  Skip IBM split {sp}: {e}")

    # 2. vklinhhh/imgur5k_words (real in-the-wild handwritten words from phone photos & notebooks)
    for sp in ("train", "validation", "test"):
        try:
            process_split(
                "vklinhhh/imgur5k_words",
                sp,
                text_key="label",
                img_key="image",
                word_to_idx=word_to_idx,
                max_samples=60000,
                out_imgs=imgs,
                out_y=ys,
                out_texts=texts,
                out_src=srcs,
                src_id=2,
            )
        except Exception as e:
            print(f"  Skip IMGUR5K split {sp}: {e}")

    arr = np.stack(imgs, axis=0)
    y_arr = np.array(ys, dtype=np.int32)
    src_arr = np.array(srcs, dtype=np.uint8)
    uniq_bip = len({texts[i] for i in range(len(texts)) if y_arr[i] >= 0})

    np.savez(DATA / "wild_handwriting_clean.npz", images=arr, labels=y_arr, sources=src_arr)
    (DATA / "wild_handwriting_texts.json").write_text(json.dumps(texts))
    print(
        f"\nSaved wild_handwriting_clean.npz: total={len(texts)}, "
        f"bip39_samples={int((y_arr >= 0).sum())}, unique_bip39={uniq_bip}/2048, "
        f"size_mb={arr.nbytes / 1e6:.1f}"
    )


if __name__ == "__main__":
    main()
