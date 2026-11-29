"""Build & run strictly held-out Out-of-Distribution (OOD) Penlock cell benchmarks:
  1. Chars74K Hnd Uppercase A-Z (BenjaminKost/english_handwritten_characters) — 100% held-out OOD!
  2. HASYv2 Real Human Symbols (=, #, -) (galilai-group/hasy-v2) — deterministic 50/50 train/test split!

Evaluates any list of ONNX cell models side-by-side and prints per-class & top-confusion diagnostics.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import numpy as np
import onnxruntime as ort
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from common import PENLOCK_ALPHABET, cell_to_tensor, normalize_cell_mask

DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
CACHE_OOD = DATA / "ood_cell_bench.npz"
CACHE_HASY_TRAIN = DATA / "hasy_symbols_train.npz"


def binarize_dark_on_light(pil_img) -> np.ndarray | None:
    arr = np.asarray(pil_img.convert("L"))
    h, w = arr.shape
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.median(border)) < 127.0:
        arr = 255 - arr
    thr = min(200.0, float(np.percentile(arr, 90)) * 0.80)
    mask = arr < thr
    if mask.sum() < 8:
        mask = arr < (float(arr.min()) + float(arr.max())) * 0.5
    if mask.sum() < 6:
        return None
    return mask


def prepare_ood_caches() -> None:
    if CACHE_OOD.exists() and CACHE_HASY_TRAIN.exists():
        print("Using cached OOD benchmark & HASYv2 train split.", flush=True)
        return

    t0 = time.time()
    # 1. Chars74K Hnd A-Z (100% held-out OOD!)
    print("Downloading BenjaminKost/english_handwritten_characters (Chars74K Hnd)...", flush=True)
    csv_path = hf_hub_download("BenjaminKost/english_handwritten_characters", "english.csv", repo_type="dataset")
    fname_to_lbl: dict[str, str] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            fname_to_lbl[Path(row["image"]).name] = row["label"].strip()
    ds1 = load_dataset("BenjaminKost/english_handwritten_characters", split="train")
    c74_imgs, c74_y = [], []
    for r in ds1:
        fn = Path(getattr(r["image"], "filename", "") or "").name
        lbl = fname_to_lbl.get(fn, "")
        if len(lbl) == 1 and "A" <= lbl <= "Z":
            mask = binarize_dark_on_light(r["image"])
            if mask is None:
                continue
            c74_imgs.append(normalize_cell_mask(mask))
            c74_y.append(PENLOCK_ALPHABET.index(lbl))
    print(f"  Chars74K Hnd A-Z: {len(c74_y)} glyphs in {time.time()-t0:.1f}s", flush=True)

    # 2. HASYv2 (=, #, - real human symbols directly from official Zenodo 15 MB tarball!)
    t1 = time.time()
    print("Downloading HASYv2.tar.bz2 from Zenodo...", flush=True)
    import tarfile, urllib.request
    from PIL import Image
    hasy_tar = DATA / "HASYv2.tar.bz2"
    if not hasy_tar.exists():
        urllib.request.urlretrieve("https://zenodo.org/records/259444/files/HASYv2.tar.bz2", str(hasy_tar))
    sym_map = {"=": 0, "\\#": 1, "#": 1, "-": 28, "\\minus": 28, "−": 28}
    hasy_tr_imgs, hasy_tr_y = [], []
    hasy_te_imgs, hasy_te_y = [], []
    per_sym_count: dict[int, int] = {}
    with tarfile.open(str(hasy_tar), "r:bz2") as tf:
        csv_member = next(m for m in tf.getmembers() if m.name.endswith("hasy-data-labels.csv"))
        rows = list(csv.DictReader(line.decode("utf-8") for line in tf.extractfile(csv_member)))
        # Build map of target filenames -> class id
        target_files: dict[str, int] = {}
        for row in rows:
            latex = row.get("latex", "").strip()
            if latex in sym_map:
                target_files[Path(row["path"]).name] = sym_map[latex]
        for m in tf.getmembers():
            bn = Path(m.name).name
            if bn not in target_files:
                continue
            cid = target_files[bn]
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            img = Image.open(fobj)
            mask = binarize_dark_on_light(img)
            if mask is None:
                continue
            can = normalize_cell_mask(mask)
            k = per_sym_count.get(cid, 0)
            per_sym_count[cid] = k + 1
            if k % 2 == 0:
                hasy_tr_imgs.append(can)
                hasy_tr_y.append(cid)
            else:
                hasy_te_imgs.append(can)
                hasy_te_y.append(cid)
    print(f"  HASYv2 symbols: train={len(hasy_tr_y)}, test={len(hasy_te_y)}, counts={per_sym_count} in {time.time()-t1:.1f}s", flush=True)

    np.savez(
        CACHE_OOD,
        c74_images=np.stack(c74_imgs, axis=0),
        c74_labels=np.array(c74_y, dtype=np.int32),
        hasy_images=np.stack(hasy_te_imgs, axis=0) if hasy_te_imgs else np.zeros((0, 128, 128), dtype=np.uint8),
        hasy_labels=np.array(hasy_te_y, dtype=np.int32),
    )
    np.savez(
        CACHE_HASY_TRAIN,
        images=np.stack(hasy_tr_imgs, axis=0) if hasy_tr_imgs else np.zeros((0, 128, 128), dtype=np.uint8),
        labels=np.array(hasy_tr_y, dtype=np.int32),
    )


def eval_onnx_on_canvases(onnx_path: Path, canvases: np.ndarray, labels: np.ndarray) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    preds, confs, nlls = [], [], []
    for i in range(len(labels)):
        x = cell_to_tensor(canvases[i])[None, ...]
        logits = sess.run(None, {inp: x})[0][0].astype(np.float64)
        sh = logits - logits.max()
        ex = np.exp(sh)
        probs = ex / ex.sum()
        pr = int(probs.argmax())
        preds.append(pr)
        confs.append(float(probs[pr]))
        nlls.append(float(-np.log(max(probs[labels[i]], 1e-12))))
    preds_a = np.array(preds, dtype=np.int32)
    errs: dict[str, int] = {}
    for gt, pr in zip(labels, preds_a):
        if gt != pr:
            k = f"{PENLOCK_ALPHABET[gt]}->{PENLOCK_ALPHABET[pr]}"
            errs[k] = errs.get(k, 0) + 1
    top_errs = sorted(errs.items(), key=lambda kv: -kv[1])[:10]
    return {
        "size_kb": onnx_path.stat().st_size / 1024.0,
        "acc": float((preds_a == labels).mean()),
        "correct": int((preds_a == labels).sum()),
        "total": int(len(labels)),
        "nll": float(np.mean(nlls)),
        "mean_conf": float(np.mean(confs)),
        "top_errs": top_errs,
    }


def main() -> None:
    prepare_ood_caches()
    d = np.load(CACHE_OOD)
    model_paths = []
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            p = Path(arg)
            model_paths.append((p.stem, p))
    else:
        repo = ROOT.parent
        for name, p in [
            ("shipped_1.5MB", ROOT / "data" / "shipped-cell-reference.onnx"),
            ("cell_v3_122KB", ROOT / "runs" / "cell_v3" / "cell-compact-gp-int8.onnx"),
            ("cell_v4_226KB", repo / "penlock-scan" / "models" / "cell-reference.onnx"),
        ]:
            if p.exists():
                model_paths.append((name, p))

    for split_name, imgs, lbls in [
        ("Chars74K Hnd A-Z (100% OOD)", d["c74_images"], d["c74_labels"]),
        ("HASYv2 Symbols =,#,- (50% OOD test)", d["hasy_images"], d["hasy_labels"]),
    ]:
        if len(lbls) == 0:
            continue
        print(f"\n=== {split_name} (N={len(lbls)}) ===", flush=True)
        for mname, mp in model_paths:
            res = eval_onnx_on_canvases(mp, imgs, lbls)
            print(
                f"  {mname:18s} ({res['size_kb']:6.1f} KB) | acc={res['acc']*100:6.2f}% ({res['correct']}/{res['total']}) "
                f"| nll={res['nll']:.4f} | conf={res['mean_conf']:.4f} | errs={res['top_errs'][:6]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
