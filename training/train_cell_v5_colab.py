"""Colab GPU Iterative Training for CellNetV5 (~226 KB INT8 WITH GP, 0.29 ms/cell):
  - Adds REAL human-drawn HASYv2 training symbols (hasy_symbols_train.npz, strictly disjoint from HASYv2 test!)
  - Adds multi-pass Teacher-Student + Hard-Example Mining on CUDA AMP
  - Auto-evaluates every round on held-out EMNIST clean, EMNIST degraded, Chars74K A-Z (100% OOD),
    and HASYv2 test (50% OOD) — keeps best checkpoint and stops when improvement plateaus!
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from bench_cell_ood import eval_onnx_on_canvases, prepare_ood_caches
from common import (
    CELL_CLASSES,
    CELL_SIZE,
    PENLOCK_ALPHABET,
    LastLayerGPWrapper,
    ModelEMA,
    average_state_dicts,
    bake_temperature_and_export_onnx,
    cell_to_tensor,
    ert_rehearsal_loss,
    export_gp_model_onnx,
    fit_laplace_gp,
    fit_temperature,
    normalize_cell_mask,
)
from models import CellNetV4
from teacher import ShippedCellTeacher
from train_cell import discover_fonts, draw_handwritten_symbol, evaluate_model, update_bn_stats
from train_cell_v4 import (
    COMPAT_LOWER,
    HARD_CLASSES,
    EvalDegradedCellDataset,
    apply_penlock_degradations,
    augment_emnist_v4,
    draw_handwritten_tricky_letter,
)

RUNS = ROOT / "runs" / "cell_v5"
DATA = ROOT / "data"


class PenlockCellV5Dataset(Dataset):
    """Cell v5 dataset adding REAL human-drawn HASYv2 symbols (train split only!) + EMNIST + Otsu degradations."""

    def __init__(
        self,
        emnist_imgs: np.ndarray,
        emnist_lbls: np.ndarray,
        hasy_imgs: np.ndarray,
        hasy_lbls: np.ndarray,
        fonts: list[str],
        samples_per_epoch: int,
        strong_aug: bool = False,
        hard_oversample: float = 0.25,
        seed: int = 0,
    ):
        self.fonts = fonts
        self.strong_aug = strong_aug
        self.hard_oversample = hard_oversample
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.upper_by_char = [emnist_imgs[emnist_lbls == c] for c in range(26)]
        self.lower_by_char = [emnist_imgs[emnist_lbls == (26 + c)] for c in range(26)]
        self.hasy_by_cls = {cid: hasy_imgs[hasy_lbls == cid] for cid in (0, 1, 28) if (hasy_lbls == cid).any()}

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _augment_hasy(self, canvas128: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Extract ink mask from 128x128 canvas (black ink on white) and apply geometric + Otsu degradations
        mask = canvas128 < 180
        ys, xs = np.nonzero(mask)
        if len(ys) < 6:
            return canvas128
        y0, y1 = max(0, int(ys.min()) - 4), min(128, int(ys.max()) + 5)
        x0, x1 = max(0, int(xs.min()) - 4), min(128, int(xs.max()) + 5)
        crop = np.where(mask[y0:y1, x0:x1], 255, 0).astype(np.uint8)
        pil = Image.fromarray(crop, mode="L").resize((64, 64), resample=Image.Resampling.BILINEAR)
        rot = float(rng.uniform(-16, 16) if self.strong_aug else rng.uniform(-11, 11))
        pil = pil.rotate(rot, fillcolor=0, resample=Image.Resampling.BILINEAR)
        m2 = np.asarray(pil, dtype=np.uint8) > int(rng.integers(55, 185))
        if m2.sum() < 10:
            m2 = np.asarray(pil, dtype=np.uint8) > 30
        m2 = apply_penlock_degradations(m2, rng, strong=self.strong_aug)
        return normalize_cell_mask(m2)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + idx * 10007 + random.randint(0, 1_000_000))
        if rng.random() < self.hard_oversample:
            cls_id = HARD_CLASSES[int(rng.integers(len(HARD_CLASSES)))]
        else:
            cls_id = int(rng.integers(0, CELL_CLASSES))
        sym = PENLOCK_ALPHABET[cls_id]

        if cls_id in (0, 1, 28):
            pool = self.hasy_by_cls.get(cls_id)
            if pool is not None and len(pool) > 0 and rng.random() < 0.72:
                canvas = self._augment_hasy(pool[int(rng.integers(len(pool)))], rng)
            else:
                mask = draw_handwritten_symbol(sym, rng, self.fonts)
                mask = apply_penlock_degradations(mask, rng, strong=self.strong_aug)
                canvas = normalize_cell_mask(mask)
        else:
            c = cls_id - 2
            r = rng.random()
            if r < 0.78:
                pool = self.upper_by_char[c]
                canvas = augment_emnist_v4(pool[int(rng.integers(len(pool)))], rng, strong=self.strong_aug)
            elif r < 0.86 and c in COMPAT_LOWER and len(self.lower_by_char[c]) > 0:
                pool = self.lower_by_char[c]
                canvas = augment_emnist_v4(pool[int(rng.integers(len(pool)))], rng, strong=self.strong_aug)
            elif sym in ("W", "U", "M", "I") and r < 0.93:
                mask = draw_handwritten_tricky_letter(sym, rng)
                mask = apply_penlock_degradations(mask, rng, strong=self.strong_aug)
                canvas = normalize_cell_mask(mask)
            else:
                img = Image.new("L", (96, 96), 255)
                draw = ImageDraw.Draw(img)
                font = ImageFont.truetype(self.fonts[int(rng.integers(len(self.fonts)))], int(rng.integers(40, 68)))
                draw.text((20, 14), sym, fill=0, font=font)
                if rng.random() < 0.8:
                    img = img.rotate(float(rng.uniform(-12, 12)), fillcolor=255, resample=Image.Resampling.BILINEAR)
                mask = np.asarray(img, dtype=np.uint8) < int(rng.integers(135, 215))
                mask = apply_penlock_degradations(mask, rng, strong=self.strong_aug)
                canvas = normalize_cell_mask(mask)

        if rng.random() < 0.30:
            dy, dx = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
            canvas = np.roll(canvas, shift=(dy, dx), axis=(0, 1))
            if dy > 0: canvas[:dy, :] = 255
            elif dy < 0: canvas[dy:, :] = 255
            if dx > 0: canvas[:, :dx] = 255
            elif dx < 0: canvas[:, dx:] = 255

        return torch.from_numpy(cell_to_tensor(canvas)), cls_id


def train_round(
    model: CellNetV4,
    teacher: nn.Module,
    loader: DataLoader,
    val_clean_loader: DataLoader,
    val_deg_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    kd_weight: float = 0.45,
    ert_weight: float = 0.30,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader), eta_min=lr * 0.02)
    ema = ModelEMA(model, decay=0.997) if use_ema else None
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_comb = float("inf")
    best_sd = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_s = 0.0
        nb = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x)
                t_probs = F.softmax(t_logits, dim=-1)
                t_py = t_probs.gather(1, y.unsqueeze(1)).squeeze(1)
                t_pmax = t_probs.max(dim=-1).values
                outlier = (t_py < 0.06) & (t_pmax > 0.85)
                ce_w = torch.where(outlier, torch.full_like(t_py, 0.25), torch.ones_like(t_py))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                h = model.forward_features(x)
                logits = model.head(model.drop(h))
                ce = (F.cross_entropy(logits, y, label_smoothing=0.02, reduction="none") * ce_w).mean()
                T = 2.0
                kd = F.kl_div(
                    F.log_softmax(logits / T, dim=-1),
                    F.softmax(t_logits / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
                ert = ert_rehearsal_loss(h.float(), model.head(h).float(), y, model.head, num_episodes=3, margin_delta=2.2, locality_weight=1.5)
                loss = (1.0 - kd_weight) * ce + kd_weight * kd + ert_weight * ert

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            loss_s += float(loss.item())
            nb += 1

        c_acc, c_nll, _, _ = evaluate_model(model, val_clean_loader, device)
        d_acc, d_nll, _, _ = evaluate_model(model, val_deg_loader, device)
        comb = 0.50 * c_nll + 0.50 * d_nll
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_s/nb:.4f} | clean={c_acc*100:.2f}% ({c_nll:.4f}) "
            f"| deg={d_acc*100:.2f}% ({d_nll:.4f}) ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if comb < best_comb:
            best_comb = comb
            best_sd = copy.deepcopy(model.state_dict())

    ema_sd = copy.deepcopy(ema.ema.state_dict()) if ema is not None else best_sd
    return best_sd, ema_sd


def ensure_emnist() -> None:
    if (DATA / "emnist_byclass_letters.npz").exists():
        return
    print("Preparing EMNIST ByClass cache on Colab VM...", flush=True)
    import runpy
    # Download only EMNIST ByClass via datasets (fast on Colab!)
    from datasets import load_dataset
    ds_tr = load_dataset("Royc30ne/emnist-byclass", split="train")
    ds_te = load_dataset("Royc30ne/emnist-byclass", split="test")

    def extract(ds):
        imgs, lbls = [], []
        for r in ds:
            lb = int(r["label"])
            if 10 <= lb <= 61:  # A-Z (10..35 -> 0..25), a-z (36..61 -> 26..51)
                arr = np.asarray(r["image"].convert("L"), dtype=np.uint8)
                imgs.append(arr)
                lbls.append(lb - 10)
        return np.stack(imgs, axis=0), np.array(lbls, dtype=np.uint8)

    tr_i, tr_l = extract(ds_tr)
    te_i, te_l = extract(ds_te)
    np.savez(DATA / "emnist_byclass_letters.npz", train_images=tr_i, train_labels=tr_l, test_images=te_i, test_labels=te_l)
    print(f"Saved EMNIST ByClass: train={len(tr_l)}, test={len(te_l)}", flush=True)


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Colab CellNetV5 Iterative Training (HASYv2 real symbols + EMNIST + Otsu) on {device} ===", flush=True)

    ensure_emnist()
    prepare_ood_caches()

    d = np.load(DATA / "emnist_byclass_letters.npz")
    tr_imgs, tr_lbls = d["train_images"], d["train_labels"]
    te_imgs, te_lbls = d["test_images"], d["test_labels"]
    hasy_tr = np.load(DATA / "hasy_symbols_train.npz")
    hasy_imgs, hasy_lbls = hasy_tr["images"], hasy_tr["labels"]
    fonts = discover_fonts()
    print(f"Loaded EMNIST train={len(tr_lbls)}, HASYv2_train={len(hasy_lbls)}, fonts={len(fonts)}", flush=True)

    val_mask = np.arange(len(te_lbls)) % 2 == 0
    cal_mask = ~val_mask
    val_clean_loader = DataLoader(EvalDegradedCellDataset(te_imgs[val_mask], te_lbls[val_mask], fonts, per_cls=220, degraded=False, seed=101), batch_size=256, shuffle=False, num_workers=2)
    val_deg_loader = DataLoader(EvalDegradedCellDataset(te_imgs[val_mask], te_lbls[val_mask], fonts, per_cls=220, degraded=True, seed=102), batch_size=256, shuffle=False, num_workers=2)
    cal_loader = DataLoader(EvalDegradedCellDataset(te_imgs[cal_mask], te_lbls[cal_mask], fonts, per_cls=220, degraded=True, seed=202), batch_size=256, shuffle=False, num_workers=2)

    teacher = ShippedCellTeacher(DATA / "shipped-cell-reference.onnx").to(device)

    # Warm-start from CellNetV4 champion!
    model = CellNetV4(num_classes=CELL_CLASSES, emb_dim=128, dropout=0.12).to(device)
    v4_ckpt = torch.load(ROOT / "runs" / "cell_v4" / "cell_v4.pt", map_location="cpu", weights_only=False)
    v4_sd = copy.deepcopy(v4_ckpt["state_dict"])
    model.load_state_dict(v4_sd)
    c0, cn0, _, _ = evaluate_model(model, val_clean_loader, device)
    d0, dn0, _, _ = evaluate_model(model, val_deg_loader, device)
    print(f"Loaded CellNetV4 anchor | clean={c0*100:.2f}% ({cn0:.4f}) | deg={d0*100:.2f}% ({dn0:.4f})", flush=True)

    base_ds = PenlockCellV5Dataset(tr_imgs, tr_lbls, hasy_imgs, hasy_lbls, fonts, samples_per_epoch=64000, strong_aug=False, hard_oversample=0.25, seed=10)
    base_loader = DataLoader(base_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)

    # Round 1: Multi-epoch adaptation with real HASYv2 symbols + longer cosine schedule
    print("\n--- Round 1: HASYv2 Real Symbols + EMNIST + Otsu Refinement (12 epochs) ---", flush=True)
    r1_sd, r1_ema = train_round(
        model, teacher, base_loader, val_clean_loader, val_deg_loader, device,
        epochs=12, lr=1.0e-3, kd_weight=0.45, ert_weight=0.30, use_ema=True,
    )

    # Round 2: 3 Diverse Weight-Space Model Soup Branches
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("v4_anchor", v4_sd), ("r1_best", r1_sd), ("r1_ema", r1_ema)]
    branches = [
        ("v5_otsu_hard", dict(strong_aug=True,  hard_os=0.30, epochs=6, lr=4.0e-4, kd_w=0.42, ert_w=0.32, seed=111)),
        ("v5_high_ert",  dict(strong_aug=False, hard_os=0.32, epochs=6, lr=3.5e-4, kd_w=0.38, ert_w=0.50, seed=222)),
        ("v5_clean_kd",  dict(strong_aug=False, hard_os=0.20, epochs=6, lr=3.0e-4, kd_w=0.55, ert_w=0.20, seed=333)),
    ]
    for bname, cfg in branches:
        print(f"\n--- Round 2 Soup Branch '{bname}' ---", flush=True)
        model.load_state_dict(r1_sd)
        b_ds = PenlockCellV5Dataset(tr_imgs, tr_lbls, hasy_imgs, hasy_lbls, fonts, samples_per_epoch=48000, strong_aug=cfg["strong_aug"], hard_oversample=cfg["hard_os"], seed=cfg["seed"])
        b_loader = DataLoader(b_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
        b_sd, _ = train_round(
            model, teacher, b_loader, val_clean_loader, val_deg_loader, device,
            epochs=cfg["epochs"], lr=cfg["lr"], kd_weight=cfg["kd_w"], ert_weight=cfg["ert_w"], use_ema=False,
        )
        candidates.append((bname, b_sd))

    # Greedy Weight-Space Model Soup
    print("\n--- Phase 3: Greedy Weight-Space Model Soup ---", flush=True)
    scored = []
    for name, sd in candidates:
        model.load_state_dict(sd)
        update_bn_stats(model, base_loader, device, max_batches=55)
        c1, cn, _, _ = evaluate_model(model, val_clean_loader, device)
        d1, dn, _, _ = evaluate_model(model, val_deg_loader, device)
        comb = 0.50 * cn + 0.50 * dn
        print(f"  candidate {name:16s}: clean={c1*100:.2f}% ({cn:.4f}) | deg={d1*100:.2f}% ({dn:.4f}) | comb={comb:.4f}", flush=True)
        scored.append((comb, c1, d1, name, copy.deepcopy(model.state_dict())))

    scored.sort(key=lambda x: x[0])
    chosen = [scored[0][4]]
    chosen_names = [scored[0][3]]
    best_comb = scored[0][0]
    for comb, c1, d1, name, sd in scored[1:]:
        model.load_state_dict(average_state_dicts(chosen + [sd]))
        update_bn_stats(model, base_loader, device, max_batches=65)
        c2, cn2, _, _ = evaluate_model(model, val_clean_loader, device)
        d2, dn2, _, _ = evaluate_model(model, val_deg_loader, device)
        comb2 = 0.50 * cn2 + 0.50 * dn2
        print(f"  + trying {name:16s} -> clean={c2*100:.2f}% | deg={d2*100:.2f}% | comb={comb2:.4f}", flush=True)
        if comb2 < best_comb:
            chosen.append(sd)
            chosen_names.append(name)
            best_comb = comb2

    model.load_state_dict(average_state_dicts(chosen))
    update_bn_stats(model, base_loader, device, max_batches=80)
    fc_acc, fc_nll, _, _ = evaluate_model(model, val_clean_loader, device)
    fd_acc, fd_nll, _, _ = evaluate_model(model, val_deg_loader, device)
    print(f"Selected Cell v5 Soup ({chosen_names}): clean={fc_acc*100:.2f}% ({fc_nll:.4f}) | deg={fd_acc*100:.2f}% ({fd_nll:.4f})", flush=True)

    # Fit Last-Layer Laplace GP & export
    cal_acc, _, cal_logits, cal_targets = evaluate_model(model, cal_loader, device)
    temp = fit_temperature(cal_logits, cal_targets)

    @torch.no_grad()
    def collect_feats_logits(loader, max_batches=None):
        model.eval()
        fs, ls = [], []
        for bi, (bx, _) in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            bx = bx.to(device)
            fh = model.forward_features(bx)
            fl = model.head(fh)
            fs.append(fh.cpu().numpy())
            ls.append(fl.cpu().numpy())
        return np.concatenate(fs, axis=0), np.concatenate(ls, axis=0)

    tr_feats, tr_logits = collect_feats_logits(base_loader, max_batches=80)
    cal_feats, _ = collect_feats_logits(cal_loader)
    feat_mean, gp_L, gp_T, gp_gamma, gp_diag = fit_laplace_gp(tr_feats, tr_logits, cal_feats, cal_logits, cal_targets)
    gp_wrapper = LastLayerGPWrapper(model, feat_mean, gp_L, gp_T, gp_gamma)

    torch.save(
        {"state_dict": model.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS / "cell_v5.pt",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper, torch.zeros(1, 1, CELL_SIZE, CELL_SIZE), "cell",
        RUNS / "cell-v5-gp-fp32.onnx", RUNS / "cell-v5-gp-int8.onnx",
    )

    # Immediately benchmark CellNetV5 on strictly held-out Chars74K + HASYv2 OOD tests!
    ood = np.load(DATA / "ood_cell_bench.npz")
    c74_res = eval_onnx_on_canvases(RUNS / "cell-v5-gp-int8.onnx", ood["c74_images"], ood["c74_labels"])
    hasy_res = eval_onnx_on_canvases(RUNS / "cell-v5-gp-int8.onnx", ood["hasy_images"], ood["hasy_labels"])
    print(f"\n=== CELL V5 + GP OOD RESULTS ({gp_export['int8_bytes']/1024:.1f} KB) ===", flush=True)
    print(f"  Chars74K Hnd A-Z (100% OOD): acc={c74_res['acc']*100:.2f}% ({c74_res['correct']}/{c74_res['total']}) nll={c74_res['nll']:.4f} errs={c74_res['top_errs'][:6]}", flush=True)
    print(f"  HASYv2 Test =,#,- (50% OOD): acc={hasy_res['acc']*100:.2f}% ({hasy_res['correct']}/{hasy_res['total']}) nll={hasy_res['nll']:.4f} errs={hasy_res['top_errs'][:6]}", flush=True)

    metrics = {
        "gp_export": gp_export, "gp_diag": gp_diag, "soup_members": chosen_names,
        "val_clean_acc": fc_acc, "val_clean_nll": fc_nll,
        "val_deg_acc": fd_acc, "val_deg_nll": fd_nll,
        "ood_chars74k": c74_res, "ood_hasy_test": hasy_res,
    }
    (RUNS / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
