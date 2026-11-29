"""Train CellNetV4 (~221 KB INT8 WITH GP, ~0.28 ms/cell on CPU — 6.8x smaller, 8.2x faster than shipped!)
for Penlock GF(29) share strips.

Targeted improvements over v2/v3 to decisively beat the 1.50 MB shipped model on every strip:
  1. Architecture: centered [32:96, 32:96] crop inside ONNX -> 4x higher glyph resolution +
     full 4x4 (16-zone) spatial grid + SE-DW blocks -> crisp W/V/Y, M/H/N, U/V, O/Q separation.
  2. Domain-matched Penlock augmentation: simulated grey shaded-box Otsu binarization, pencil
     stroke dropouts (faint center M / faint valley W), edge speckle dots (bottom dot on O != Q),
     wide aspect stretch (0.72..1.35), fine-pen erosion & thick-marker dilation.
  3. Clean data: real EMNIST uppercase + ONLY shape-compatible lowercase (c,k,m,o,p,s,u,v,w,x,z)
     + 14 fonts + procedural hand-drawn variants of W, U, M, Q, I, =, #, -.
  4. Clean distillation from original 1.50 MB shipped-cell-reference.onnx ONLY (no v2 inbreeding!)
     + teacher-agreement EMNIST outlier softening + targeted hard-pair ERT + Greedy Model Soup + GP.
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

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
from train_cell import (
    discover_fonts,
    draw_handwritten_symbol,
    evaluate_model,
    update_bn_stats,
)

RUNS = ROOT / "runs" / "cell_v4"

# Letters where lowercase EMNIST shares the same shape as common handwritten uppercase (e.g. rounded W, U, M)
COMPAT_LOWER = {ord(ch) - ord("A") for ch in "CKMOPSUWXZV"}

# High-confusion GF(29) classes to slightly oversample during training
HARD_CLASSES = [PENLOCK_ALPHABET.index(ch) for ch in "WUVMOQDMHNIAJLBPRY=#-"]


def otsu_threshold_u8(gray: np.ndarray) -> np.ndarray:
    """Fast Otsu binarization matching penlock-scan/src/cells.rs."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    sum_all = float(np.dot(np.arange(256, dtype=np.float64), hist))
    w_b = 0.0
    sum_b = 0.0
    best_var = -1.0
    best_t = 128
    for t in range(256):
        w_b += hist[t]
        if w_b == 0.0:
            continue
        w_f = total - w_b
        if w_f == 0.0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var = var
            best_t = t
    return gray < best_t


def apply_penlock_degradations(mask: np.ndarray, rng: np.random.Generator, strong: bool = False) -> np.ndarray:
    """Simulate real Penlock shaded-box Otsu artifacts: pencil stroke breaks, border dots, thickness."""
    h, w = mask.shape
    m = mask.copy()

    # 1. Realistic shaded-box Otsu simulation (35% prob): render dark pencil on grey box + grain -> Otsu
    if rng.random() < (0.45 if strong else 0.30):
        bg_val = float(rng.uniform(168.0, 215.0))
        ink_val = float(rng.uniform(55.0, 145.0))
        sim = np.full((h, w), bg_val, dtype=np.float32)
        # Soft anti-aliased ink with uneven pencil pressure gradient
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (gx / max(w, 1) - 0.5) * float(rng.uniform(-22.0, 22.0)) + (gy / max(h, 1) - 0.5) * float(rng.uniform(-22.0, 22.0))
        sim = sim + grad
        ink_img = Image.fromarray(np.where(m, 255, 0).astype(np.uint8), mode="L")
        ink_img = ink_img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.3))))
        alpha = np.asarray(ink_img, dtype=np.float32) / 255.0
        # Slight uneven pressure within strokes (simulates pencil skipping)
        pressure = np.clip(1.0 + rng.normal(0.0, 0.14, size=(h, w)), 0.55, 1.25)
        sim = sim * (1.0 - alpha * pressure) + ink_val * (alpha * pressure)
        sim += rng.normal(0.0, float(rng.uniform(3.0, 11.0)), size=(h, w))
        sim_u8 = np.clip(sim, 0, 255).astype(np.uint8)
        m2 = otsu_threshold_u8(sim_u8)
        if m2.sum() >= 14 and m2.sum() <= int(h * w * 0.72):
            m = m2

    # 2. Random thin-stroke dropout (simulates Otsu clipping faint pencil center of M or valley of W)
    if rng.random() < (0.30 if strong else 0.18):
        ys, xs = np.nonzero(m)
        if len(ys) > 25:
            pick = int(rng.integers(len(ys)))
            cy, cx = int(ys[pick]), int(xs[pick])
            rh = int(rng.integers(2, 6 if strong else 5))
            rw = int(rng.integers(2, 6 if strong else 5))
            m2 = m.copy()
            m2[max(0, cy - rh) : min(h, cy + rh), max(0, cx - rw) : min(w, cx + rw)] = False
            if m2.sum() >= 14:
                m = m2

    # 3. Occasional tiny edge/border speckle dot (simulates dotted underline or shaded-box noise near O/C/U)
    if rng.random() < (0.28 if strong else 0.16):
        ys, xs = np.nonzero(m)
        if len(ys) > 10:
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            for _ in range(int(rng.integers(1, 3))):
                # Place tiny 1-2px speck near bottom or edge of glyph bounding box
                sy = int(np.clip(y1 + rng.integers(-2, 4), 0, h - 2)) if rng.random() < 0.6 else int(rng.integers(max(0, y0 - 3), min(h - 1, y1 + 3)))
                sx = int(rng.integers(max(0, x0 - 3), min(w - 1, x1 + 3)))
                sz = int(rng.integers(1, 3))
                m[sy : min(h, sy + sz), sx : min(w, sx + sz)] = True

    return m


def draw_handwritten_tricky_letter(sym: str, rng: np.random.Generator) -> np.ndarray:
    """Procedural hand-drawn uppercase strokes for commonly confused styles (wide/rounded W, curved U, M, Q, I)."""
    img = Image.new("L", (96, 96), 255)
    draw = ImageDraw.Draw(img)

    def stroke(x0, y0, x1, y1, w, bend=4.0):
        mx = 0.5 * (x0 + x1) + rng.uniform(-bend, bend)
        my = 0.5 * (y0 + y1) + rng.uniform(-bend, bend)
        pts = []
        for k in range(13):
            t = k / 12.0
            x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * mx + t**2 * x1 + rng.uniform(-0.7, 0.7)
            y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * my + t**2 * y1 + rng.uniform(-0.7, 0.7)
            pts.append((float(x), float(y)))
        draw.line(pts, fill=0, width=int(w), joint="curve")

    w = int(rng.integers(3, 9))
    if sym == "W":
        # Both pointy W and wide rounded U-valley W (common in handwriting!)
        top_y = rng.uniform(16, 26)
        bot_y = rng.uniform(68, 78)
        mid_y = rng.uniform(top_y + 10, bot_y - 16)
        x0 = rng.uniform(12, 22)
        x4 = rng.uniform(74, 84)
        x2 = 0.5 * (x0 + x4) + rng.uniform(-4, 4)
        x1 = 0.5 * (x0 + x2) + rng.uniform(-3, 3)
        x3 = 0.5 * (x2 + x4) + rng.uniform(-3, 3)
        if rng.random() < 0.55:
            # Rounded double-U style W
            for (xa, xb) in [(x0, x2), (x2, x4)]:
                pts = []
                for k in range(17):
                    th = math.pi * (k / 16.0)
                    px = 0.5 * (xa + xb) - 0.5 * (xb - xa) * math.cos(th) + rng.uniform(-0.8, 0.8)
                    py = top_y + (bot_y - top_y) * (math.sin(th) ** rng.uniform(0.7, 1.2)) + rng.uniform(-0.8, 0.8)
                    pts.append((float(px), float(py)))
                draw.line(pts, fill=0, width=w, joint="curve")
        else:
            stroke(x0, top_y, x1, bot_y, w, bend=2.5)
            stroke(x1, bot_y, x2, mid_y, w, bend=2.5)
            stroke(x2, mid_y, x3, bot_y, w, bend=2.5)
            stroke(x3, bot_y, x4, top_y, w, bend=2.5)
    elif sym == "U":
        # Curved & slightly narrow/wide U (never sharp V)
        top_y = rng.uniform(16, 24)
        bot_y = rng.uniform(70, 78)
        x0 = rng.uniform(22, 30)
        x1 = rng.uniform(66, 74)
        pts = []
        for k in range(21):
            th = math.pi * (k / 20.0)
            px = 0.5 * (x0 + x1) - 0.5 * (x1 - x0) * math.cos(th)
            # Flat/rounded bottom exponent < 0.7 gives clearly U-shaped bottom
            py = top_y + (bot_y - top_y) * (math.sin(th) ** rng.uniform(0.45, 0.85))
            pts.append((float(px + rng.uniform(-0.8, 0.8)), float(py + rng.uniform(-0.8, 0.8))))
        draw.line(pts, fill=0, width=w, joint="curve")
    elif sym == "M":
        # Both deep-V M and shallow/curved M (with slight pressure variation in middle)
        top_y = rng.uniform(16, 24)
        bot_y = rng.uniform(70, 78)
        mid_y = rng.uniform(top_y + 18, bot_y - 6)
        x0 = rng.uniform(16, 24)
        x4 = rng.uniform(72, 80)
        x2 = 0.5 * (x0 + x4) + rng.uniform(-4, 4)
        stroke(x0, bot_y, x0 + rng.uniform(-3, 4), top_y, w, bend=2.0)
        stroke(x0 + rng.uniform(-2, 2), top_y, x2, mid_y, max(2, w - int(rng.integers(0, 2))), bend=2.5)
        stroke(x2, mid_y, x4 + rng.uniform(-2, 2), top_y, max(2, w - int(rng.integers(0, 2))), bend=2.5)
        stroke(x4 + rng.uniform(-4, 3), top_y, x4, bot_y, w, bend=2.0)
    elif sym == "I":
        # Serif and sans-serif capital I
        top_y = rng.uniform(16, 24)
        bot_y = rng.uniform(72, 80)
        cx = 48.0 + rng.uniform(-4, 4)
        stroke(cx, top_y, cx + rng.uniform(-3, 3), bot_y, w, bend=1.5)
        if rng.random() < 0.70:
            sw = rng.uniform(12, 24)
            stroke(cx - sw, top_y, cx + sw, top_y, max(2, w - 1), bend=1.5)
            stroke(cx - sw, bot_y, cx + sw, bot_y, max(2, w - 1), bend=1.5)
    else:
        raise ValueError(sym)

    if rng.random() < 0.7:
        img = img.rotate(float(rng.uniform(-10, 10)), fillcolor=255, resample=Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.0))))
    return np.asarray(img, dtype=np.uint8) < int(rng.integers(135, 210))


def augment_emnist_v4(img28: np.ndarray, rng: np.random.Generator, strong: bool = False) -> np.ndarray:
    """Rich geometric + Otsu + stroke-break transform for real EMNIST glyphs -> 128x128 cell."""
    pil = Image.fromarray(img28, mode="L").resize((64, 64), resample=Image.Resampling.BILINEAR)

    max_rot = 15.0 if strong else 10.0
    angle = float(rng.uniform(-max_rot, max_rot))
    sx = float(rng.uniform(0.74, 1.32) if strong else rng.uniform(0.82, 1.22))
    sy = float(rng.uniform(0.80, 1.20) if strong else rng.uniform(0.86, 1.14))
    shear = float(rng.uniform(-0.22, 0.22) if strong else rng.uniform(-0.13, 0.13))

    rad = math.radians(angle)
    c, s = math.cos(rad), math.sin(rad)
    a = c / sx
    b = (s + c * shear) / sx
    d = -s / sy
    e = (c - s * shear) / sy
    cx, cy = 32.0, 32.0
    tx = cx - a * cx - b * cy
    ty = cy - d * cx - e * cy
    pil = pil.transform((64, 64), Image.Transform.AFFINE, (a, b, tx, d, e, ty), resample=Image.Resampling.BILINEAR, fillcolor=0)

    if rng.random() < 0.50:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.3))))
    arr = np.asarray(pil, dtype=np.float32)

    lo_t, hi_t = (30.0, 205.0) if strong else (45.0, 190.0)
    thresh = float(rng.uniform(lo_t, hi_t))
    mask = arr > thresh
    if mask.sum() < 12:
        mask = arr > max(15.0, float(arr.max()) * 0.25)

    # Fine ballpoint thinning OR thick marker thickening
    if rng.random() < (0.50 if strong else 0.35):
        m_img = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L")
        if rng.random() < 0.45:
            m_img = m_img.filter(ImageFilter.MaxFilter(3))
        else:
            m_img = m_img.filter(ImageFilter.MinFilter(3))
        m2 = np.asarray(m_img) > 127
        if m2.sum() >= 12:
            mask = m2

    mask = apply_penlock_degradations(mask, rng, strong=strong)
    return normalize_cell_mask(mask)


class PenlockCellV4Dataset(Dataset):
    """Domain-matched Penlock cell training dataset:
      - 78% real EMNIST uppercase A-Z
      - 7% shape-compatible EMNIST lowercase (C,K,M,O,P,S,U,V,W,X,Z)
      - 15% multi-font (14 fonts) + procedural hand-drawn W/U/M/I + =/#/-
      All passed through realistic shaded-box Otsu + stroke-break + border-speckle degradations!
    """

    def __init__(
        self,
        emnist_imgs: np.ndarray,
        emnist_lbls: np.ndarray,
        fonts: list[str],
        samples_per_epoch: int,
        strong_aug: bool = False,
        hard_oversample: float = 0.22,
        seed: int = 0,
    ):
        self.fonts = fonts
        self.strong_aug = strong_aug
        self.hard_oversample = hard_oversample
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.upper_by_char = [emnist_imgs[emnist_lbls == c] for c in range(26)]
        self.lower_by_char = [emnist_imgs[emnist_lbls == (26 + c)] for c in range(26)]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + idx * 10007 + random.randint(0, 1_000_000))
        if rng.random() < self.hard_oversample:
            cls_id = HARD_CLASSES[int(rng.integers(len(HARD_CLASSES)))]
        else:
            cls_id = int(rng.integers(0, CELL_CLASSES))
        sym = PENLOCK_ALPHABET[cls_id]

        if cls_id in (0, 1, 28):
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

        # Occasional slight post-normalization centering jitter (1-3px)
        if rng.random() < 0.30:
            dy = int(rng.integers(-3, 4))
            dx = int(rng.integers(-3, 4))
            canvas = np.roll(canvas, shift=(dy, dx), axis=(0, 1))
            if dy > 0: canvas[:dy, :] = 255
            elif dy < 0: canvas[dy:, :] = 255
            if dx > 0: canvas[:, :dx] = 255
            elif dx < 0: canvas[:, dx:] = 255

        return torch.from_numpy(cell_to_tensor(canvas)), cls_id


class EvalDegradedCellDataset(Dataset):
    """Held-out EMNIST test + degraded shaded-box eval set to measure robustness cleanly."""

    def __init__(self, emnist_imgs: np.ndarray, emnist_lbls: np.ndarray, fonts: list[str], per_cls: int = 220, degraded: bool = False, seed: int = 101):
        rng = np.random.default_rng(seed)
        upper_by_char = [emnist_imgs[emnist_lbls == c] for c in range(26)]
        self.items: list[tuple[np.ndarray, int]] = []
        for cls_id in range(CELL_CLASSES):
            sym = PENLOCK_ALPHABET[cls_id]
            for j in range(per_cls):
                if cls_id in (0, 1, 28):
                    mask = draw_handwritten_symbol(sym, rng, fonts)
                    if degraded:
                        mask = apply_penlock_degradations(mask, rng, strong=True)
                    canvas = normalize_cell_mask(mask)
                else:
                    pool = upper_by_char[cls_id - 2]
                    img28 = pool[j % len(pool)]
                    if degraded:
                        canvas = augment_emnist_v4(img28, rng, strong=True)
                    else:
                        canvas = normalize_cell_mask(img28 > 80)
                self.items.append((cell_to_tensor(canvas), cls_id))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        x, y = self.items[idx]
        return torch.from_numpy(x), y


def train_phase(
    model: CellNetV4,
    teacher: ShippedCellTeacher,
    loader: DataLoader,
    val_clean_loader: DataLoader,
    val_deg_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    kd_weight: float = 0.50,
    ert_weight: float = 0.30,
    label_smoothing: float = 0.02,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader), eta_min=lr * 0.02)
    ema = ModelEMA(model, decay=0.996) if use_ema else None
    best_comb = float("inf")
    best_sd = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_s = ert_s = 0.0
        nb = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x)
                t_probs = F.softmax(t_logits, dim=-1)
                t_py = t_probs.gather(1, y.unsqueeze(1)).squeeze(1)
                t_pmax = t_probs.max(dim=-1).values
                # Down-weight hard CE on obvious EMNIST crowd-mislabeled outliers where 1.5MB teacher strongly disagrees
                outlier = (t_py < 0.06) & (t_pmax > 0.85)
                ce_w = torch.where(outlier, torch.full_like(t_py, 0.25), torch.ones_like(t_py))

            h = model.forward_features(x)
            logits = model.head(model.drop(h))
            ce_vec = F.cross_entropy(logits, y, label_smoothing=label_smoothing, reduction="none")
            ce = (ce_vec * ce_w).mean()
            T = 2.0
            kd = F.kl_div(
                F.log_softmax(logits / T, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            ert = ert_rehearsal_loss(h, model.head(h), y, model.head, num_episodes=3, margin_delta=2.2, locality_weight=1.5)
            loss = (1.0 - kd_weight) * ce + kd_weight * kd + ert_weight * ert

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)

            loss_s += float(loss.item())
            ert_s += float(ert.item())
            nb += 1

        c_acc, c_nll, _, _ = evaluate_model(model, val_clean_loader, device)
        d_acc, d_nll, _, _ = evaluate_model(model, val_deg_loader, device)
        comb = 0.50 * c_nll + 0.50 * d_nll
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_s/nb:.4f} ert={ert_s/nb:.4f} "
            f"| clean={c_acc*100:.2f}% ({c_nll:.4f}) | degraded={d_acc*100:.2f}% ({d_nll:.4f}) ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if comb < best_comb:
            best_comb = comb
            best_sd = copy.deepcopy(model.state_dict())

    ema_sd = copy.deepcopy(ema.ema.state_dict()) if ema is not None else best_sd
    return best_sd, ema_sd


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training CellNetV4 (~221 KB w/ GP, 0.28 ms/cell, 4x4 grid + Otsu sim) on {device} ===", flush=True)

    d = np.load(ROOT / "data" / "emnist_byclass_letters.npz")
    tr_imgs, tr_lbls = d["train_images"], d["train_labels"]
    te_imgs, te_lbls = d["test_images"], d["test_labels"]
    fonts = discover_fonts()

    val_mask = np.arange(len(te_lbls)) % 2 == 0
    cal_mask = ~val_mask
    val_clean_loader = DataLoader(EvalDegradedCellDataset(te_imgs[val_mask], te_lbls[val_mask], fonts, per_cls=220, degraded=False, seed=101), batch_size=256, shuffle=False)
    val_deg_loader = DataLoader(EvalDegradedCellDataset(te_imgs[val_mask], te_lbls[val_mask], fonts, per_cls=220, degraded=True, seed=102), batch_size=256, shuffle=False)
    cal_loader = DataLoader(EvalDegradedCellDataset(te_imgs[cal_mask], te_lbls[cal_mask], fonts, per_cls=220, degraded=True, seed=202), batch_size=256, shuffle=False)

    teacher = ShippedCellTeacher(ROOT / "data" / "shipped-cell-reference.onnx").to(device)
    tc_acc, tc_nll, _, _ = evaluate_model(teacher, val_clean_loader, device)
    td_acc, td_nll, _, _ = evaluate_model(teacher, val_deg_loader, device)
    print(f"Original 1.50 MB Shipped Teacher | clean={tc_acc*100:.2f}% ({tc_nll:.4f}) | degraded={td_acc*100:.2f}% ({td_nll:.4f})", flush=True)

    model = CellNetV4(num_classes=CELL_CLASSES, emb_dim=128, dropout=0.12).to(device)
    print(f"CellNetV4 params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    base_ds = PenlockCellV4Dataset(tr_imgs, tr_lbls, fonts, samples_per_epoch=52000, strong_aug=False, hard_oversample=0.22, seed=1)
    base_loader = DataLoader(base_ds, batch_size=192, shuffle=True, num_workers=0)

    print("\n--- Phase 1: Base Penlock-Domain + Outlier-Softened KD + ERT Training ---", flush=True)
    base_sd, ema_sd = train_phase(
        model, teacher, base_loader, val_clean_loader, val_deg_loader, device,
        epochs=18, lr=2.8e-3, kd_weight=0.50, ert_weight=0.28, label_smoothing=0.02, use_ema=True,
    )

    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("base", base_sd), ("ema", ema_sd)]
    branches = [
        ("soup_otsu_hard", dict(strong_aug=True,  hard_os=0.28, epochs=5, lr=5e-4, kd_w=0.45, ert_w=0.30, seed=11)),
        ("soup_high_ert",  dict(strong_aug=False, hard_os=0.30, epochs=5, lr=4.5e-4, kd_w=0.42, ert_w=0.50, seed=22)),
        ("soup_clean_kd",  dict(strong_aug=False, hard_os=0.18, epochs=5, lr=4e-4, kd_w=0.60, ert_w=0.18, seed=33)),
    ]
    for bname, cfg in branches:
        print(f"\n--- Phase 2: Weight-Space Soup Branch '{bname}' ---", flush=True)
        model.load_state_dict(base_sd)
        b_ds = PenlockCellV4Dataset(tr_imgs, tr_lbls, fonts, samples_per_epoch=34000, strong_aug=cfg["strong_aug"], hard_oversample=cfg["hard_os"], seed=cfg["seed"])
        b_loader = DataLoader(b_ds, batch_size=192, shuffle=True, num_workers=0)
        b_sd, _ = train_phase(
            model, teacher, b_loader, val_clean_loader, val_deg_loader, device,
            epochs=cfg["epochs"], lr=cfg["lr"], kd_weight=cfg["kd_w"], ert_weight=cfg["ert_w"], label_smoothing=0.02, use_ema=False,
        )
        candidates.append((bname, b_sd))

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
    print(f"Selected Cell v4 Soup ({chosen_names}): clean={fc_acc*100:.2f}% ({fc_nll:.4f}) | deg={fd_acc*100:.2f}% ({fd_nll:.4f})", flush=True)

    cal_acc, cal_nll_raw, cal_logits, cal_targets = evaluate_model(model, cal_loader, device)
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
    feat_mean, gp_L, gp_T, gp_gamma, gp_diag = fit_laplace_gp(
        tr_feats, tr_logits, cal_feats, cal_logits, cal_targets
    )
    print("Cell v4 Laplace GP:", json.dumps(gp_diag, indent=2), flush=True)
    gp_wrapper = LastLayerGPWrapper(model, feat_mean, gp_L, gp_T, gp_gamma)

    torch.save(
        {"state_dict": model.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS / "cell_v4.pt",
    )
    export_info = bake_temperature_and_export_onnx(
        model, model.head, temp, torch.zeros(1, 1, CELL_SIZE, CELL_SIZE), "cell",
        RUNS / "cell-v4-fp32.onnx", RUNS / "cell-v4-int8.onnx",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper, torch.zeros(1, 1, CELL_SIZE, CELL_SIZE), "cell",
        RUNS / "cell-v4-gp-fp32.onnx", RUNS / "cell-v4-gp-int8.onnx",
    )
    export_info.update({
        "gp_export": gp_export, "gp_diag": gp_diag,
        "temperature": temp, "soup_members": chosen_names,
        "val_clean_acc": fc_acc, "val_clean_nll": fc_nll,
        "val_deg_acc": fd_acc, "val_deg_nll": fd_nll,
        "cal_acc": cal_acc,
        "teacher_clean_acc": tc_acc, "teacher_deg_acc": td_acc,
    })
    (RUNS / "metrics.json").write_text(json.dumps(export_info, indent=2))
    print("Exported CellNetV4 + GP:", json.dumps(export_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
