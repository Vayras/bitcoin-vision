"""Train CompactCellNet (<= 200 KB INT8, ~4x faster on CPU) using real EMNIST handwriting,
teacher distillation from cell-reference.onnx, Edit-Ready Training (ERT), and Model Soup."""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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
from models import CompactCellNet
from teacher import ShippedCellTeacher

ROOT = Path(__file__).parent
REPO = ROOT.parent
RUNS = ROOT / "runs" / "cell"

# High-confusion GF(29) pairs for Edit-Ready Training focus
HARD_CONFUSION_CHARS = [
    ("U", "V"), ("O", "Q"), ("I", "L"), ("=", "-"), ("M", "N"),
    ("C", "G"), ("B", "P"), ("B", "R"), ("E", "F"), ("K", "X"),
    ("T", "J"), ("D", "O"), ("H", "N"), ("S", "Z"), ("W", "M"),
]


def discover_fonts() -> list[str]:
    candidates = [
        REPO / "forms/fonts/PatrickHand-Regular.ttf",
        REPO / "forms/fonts/Caveat-Variable.ttf",
        REPO / "forms/fonts/IBMPlexMono-Regular.ttf",
        REPO / "forms/fonts/IBMPlexSans-Variable.ttf",
        Path("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Chalkboard.ttc"),
        Path("/System/Library/Fonts/Supplemental/ChalkboardSE.ttc"),
        Path("/System/Library/Fonts/Supplemental/Chalkduster.ttf"),
        Path("/System/Library/Fonts/Supplemental/Comic Sans MS.ttf"),
        Path("/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf"),
        Path("/System/Library/Fonts/MarkerFelt.ttc"),
        Path("/System/Library/Fonts/Noteworthy.ttc"),
        Path("/System/Library/Fonts/Supplemental/Courier New.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    found = []
    for p in candidates:
        if p.exists():
            try:
                ImageFont.truetype(str(p), 42)
                found.append(str(p))
            except Exception:
                pass
    return found


def draw_handwritten_symbol(sym: str, rng: np.random.Generator, fonts: list[str]) -> np.ndarray:
    """Generate realistic organic handwritten `=`, `#`, `-` (plus occasional font glyphs)."""
    use_font = rng.random() < 0.30 and len(fonts) > 0
    if use_font:
        img = Image.new("L", (96, 96), 255)
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype(fonts[int(rng.integers(len(fonts)))], int(rng.integers(38, 66)))
        draw.text((22, 16), sym, fill=0, font=font)
        if rng.random() < 0.7:
            img = img.rotate(float(rng.uniform(-10, 10)), fillcolor=255, resample=Image.Resampling.BILINEAR)
        arr = np.array(img, dtype=np.uint8)
        return arr < int(rng.integers(140, 210))

    # Organic hand-drawn strokes with jitter, tilt, pressure variation, and slight curvature
    img = Image.new("L", (96, 96), 255)
    draw = ImageDraw.Draw(img)

    def hand_line(x0, y0, x1, y1, width):
        steps = 6
        pts = []
        ctrl_x = (x0 + x1) * 0.5 + rng.uniform(-3.0, 3.0)
        ctrl_y = (y0 + y1) * 0.5 + rng.uniform(-3.0, 3.0)
        for t in np.linspace(0, 1, steps):
            x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * ctrl_x + t**2 * x1 + rng.uniform(-0.8, 0.8)
            y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * ctrl_y + t**2 * y1 + rng.uniform(-0.8, 0.8)
            pts.append((float(x), float(y)))
        draw.line(pts, fill=0, width=int(width), joint="curve")

    w = int(rng.integers(3, 9))
    if sym == "-":
        length = rng.uniform(28, 58)
        tilt = rng.uniform(-7, 7)
        cx, cy = 48.0, 48.0
        hand_line(cx - length / 2, cy - tilt / 2, cx + length / 2, cy + tilt / 2, w)
    elif sym == "=":
        gap = rng.uniform(11, 24)
        l1 = rng.uniform(28, 56)
        l2 = l1 * rng.uniform(0.80, 1.15)
        tilt = rng.uniform(-6, 6)
        dx = rng.uniform(-5, 5)
        hand_line(48 - l1 / 2, 48 - gap / 2 - tilt / 2, 48 + l1 / 2, 48 - gap / 2 + tilt / 2, w)
        hand_line(48 - l2 / 2 + dx, 48 + gap / 2 - tilt / 2, 48 + l2 / 2 + dx, 48 + gap / 2 + tilt / 2, max(2, w + int(rng.integers(-1, 2))))
    elif sym == "#":
        slant = rng.uniform(-6, 18)  # people draw # upright or slanted right
        vgap = rng.uniform(10, 26)
        hgap = rng.uniform(10, 26)
        vh = rng.uniform(38, 66)
        hw = rng.uniform(36, 66)
        w_thin = int(rng.integers(2, 7))
        # Two vertical-ish strokes
        for s in (-0.5, 0.5):
            cx = 48 + s * vgap + rng.uniform(-2.5, 2.5)
            hand_line(cx + slant * 0.5, 48 - vh / 2, cx - slant * 0.5, 48 + vh / 2, w_thin)
        # Two horizontal-ish strokes
        for s in (-0.5, 0.5):
            cy = 48 + s * hgap + rng.uniform(-2.5, 2.5)
            tilt = rng.uniform(-7, 7)
            hand_line(48 - hw / 2, cy - tilt / 2, 48 + hw / 2, cy + tilt / 2, max(2, w_thin + int(rng.integers(-1, 2))))
    else:
        raise ValueError(sym)

    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.1))))
    arr = np.array(img, dtype=np.uint8)
    return arr < int(rng.integers(130, 215))


def augment_emnist_to_cell(img28: np.ndarray, rng: np.random.Generator, strong: bool = False) -> np.ndarray:
    """Transform a real 28x28 EMNIST handwritten character into a realistic 128x128 Penlock cell."""
    # EMNIST is white ink on black (0..255); convert to PIL for realistic affine & blur before Otsu-like binarization
    pil = Image.fromarray(img28, mode="L").resize((64, 64), resample=Image.Resampling.BILINEAR)

    max_rot = 14.0 if strong else 9.0
    angle = float(rng.uniform(-max_rot, max_rot))
    sx = float(rng.uniform(0.82, 1.18) if strong else rng.uniform(0.88, 1.12))
    sy = float(rng.uniform(0.85, 1.15) if strong else rng.uniform(0.90, 1.10))
    shear = float(rng.uniform(-0.18, 0.18) if strong else rng.uniform(-0.10, 0.10))

    # Build affine matrix around center (32, 32)
    rad = math.radians(angle)
    c, s = math.cos(rad), math.sin(rad)
    # Inverse affine for PIL
    a = c / sx
    b = (s + c * shear) / sx
    d = -s / sy
    e = (c - s * shear) / sy
    cx, cy = 32.0, 32.0
    tx = cx - a * cx - b * cy
    ty = cy - d * cx - e * cy
    pil = pil.transform((64, 64), Image.Transform.AFFINE, (a, b, tx, d, e, ty), resample=Image.Resampling.BILINEAR, fillcolor=0)

    # Simulate pen thickness / Otsu binarization threshold shift
    if rng.random() < 0.45:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.2))))
    arr = np.array(pil, dtype=np.float32)

    # Threshold jitter simulates thin fine-tip ballpoint vs thick marker under Otsu
    lo_t, hi_t = (35.0, 200.0) if strong else (50.0, 185.0)
    thresh = float(rng.uniform(lo_t, hi_t))
    mask = arr > thresh
    if mask.sum() < 12:
        mask = arr > max(15.0, float(arr.max()) * 0.25)

    # Simulate fine-tip ballpoint thinning (erosion) as well as bold/blurred thickening
    if rng.random() < (0.45 if strong else 0.30):
        m_img = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L")
        if rng.random() < 0.35:
            m_img = m_img.filter(ImageFilter.MaxFilter(3))
        else:
            m_img = m_img.filter(ImageFilter.MinFilter(3))
        m2 = np.array(m_img) > 127
        if m2.sum() >= 10:
            mask = m2

    return normalize_cell_mask(mask)


class RealPenlockCellDataset(Dataset):
    """Real EMNIST ByClass uppercase (A-Z) + real handwritten stroke symbols (=, #, -)."""

    def __init__(
        self,
        emnist_imgs: np.ndarray,
        emnist_lbls: np.ndarray,
        fonts: list[str],
        samples_per_epoch: int,
        strong_aug: bool = False,
        seed: int = 0,
        eval_mode: bool = False,
    ):
        self.fonts = fonts
        self.strong_aug = strong_aug
        self.eval_mode = eval_mode
        self.seed = seed

        # Group real EMNIST uppercase (0..25) and lowercase (26..51)
        self.upper_by_char: list[np.ndarray] = []
        self.lower_by_char: list[np.ndarray] = []
        for c in range(26):
            self.upper_by_char.append(emnist_imgs[emnist_lbls == c])
            self.lower_by_char.append(emnist_imgs[emnist_lbls == (26 + c)])

        # Pre-generate deterministic class schedule for balanced sampling (ensures ERT pairs!)
        self.samples_per_epoch = samples_per_epoch
        rng = np.random.default_rng(seed)
        if eval_mode:
            # Fixed balanced eval set across all 29 classes
            per_cls = samples_per_epoch // CELL_CLASSES
            self.eval_items: list[tuple[np.ndarray, int]] = []
            for cls_id in range(CELL_CLASSES):
                sym = PENLOCK_ALPHABET[cls_id]
                for j in range(per_cls):
                    if cls_id in (0, 1, 28):
                        mask = draw_handwritten_symbol(sym, rng, fonts)
                        canvas = normalize_cell_mask(mask)
                    else:
                        pool = self.upper_by_char[cls_id - 2]
                        img28 = pool[j % len(pool)]
                        canvas = normalize_cell_mask(img28 > 80)
                    self.eval_items.append((cell_to_tensor(canvas), cls_id))
        else:
            self.eval_items = []

    def __len__(self) -> int:
        return len(self.eval_items) if self.eval_mode else self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.eval_mode:
            x, y = self.eval_items[idx]
            return torch.from_numpy(x), y

        rng = np.random.default_rng(self.seed + idx * 10007 + random.randint(0, 1_000_000))
        # Uniform over all 29 GF(29) classes (with slight oversampling of =, #, - and hard pairs)
        cls_id = int(rng.integers(0, CELL_CLASSES))
        sym = PENLOCK_ALPHABET[cls_id]

        if cls_id in (0, 1, 28):
            mask = draw_handwritten_symbol(sym, rng, self.fonts)
            canvas = normalize_cell_mask(mask)
        else:
            c = cls_id - 2
            # 90% real EMNIST uppercase, 5% real EMNIST lowercase (for writers who write lowercase), 5% PatrickHand/Caveat
            r = rng.random()
            if r < 0.90:
                pool = self.upper_by_char[c]
                img28 = pool[int(rng.integers(len(pool)))]
                canvas = augment_emnist_to_cell(img28, rng, strong=self.strong_aug)
            elif r < 0.95 and len(self.lower_by_char[c]) > 0:
                pool = self.lower_by_char[c]
                img28 = pool[int(rng.integers(len(pool)))]
                canvas = augment_emnist_to_cell(img28, rng, strong=self.strong_aug)
            else:
                # Light font mix (including PatrickHand used in penlock-scan's round-trip test)
                img = Image.new("L", (96, 96), 255)
                draw = ImageDraw.Draw(img)
                font = ImageFont.truetype(self.fonts[int(rng.integers(len(self.fonts)))], int(rng.integers(42, 68)))
                draw.text((22, 14), sym, fill=0, font=font)
                if rng.random() < 0.7:
                    img = img.rotate(float(rng.uniform(-8, 8)), fillcolor=255, resample=Image.Resampling.BILINEAR)
                canvas = normalize_cell_mask(np.array(img, dtype=np.uint8) < int(rng.integers(140, 210)))

        return torch.from_numpy(cell_to_tensor(canvas)), cls_id


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x).cpu().numpy()
        all_logits.append(logits)
        all_targets.append(y.numpy())
    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    acc = float(np.mean(logits.argmax(axis=1) == targets))
    # NLL
    shifted = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(shifted).sum(axis=1))
    nll = float(np.mean(lse - shifted[np.arange(len(targets)), targets]))
    return acc, nll, logits, targets


@torch.no_grad()
def update_bn_stats(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int = 80) -> None:
    """Exact cumulative-average BatchNorm recalibration (same as torch.optim.swa_utils.update_bn)."""
    momenta = {}
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            momenta[m] = m.momentum
            m.momentum = None
    model.train()
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        model(x.to(device))
    for m, mom in momenta.items():
        m.momentum = mom
    model.eval()


def train_phase(
    model: CompactCellNet,
    teacher: ShippedCellTeacher,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    kd_weight: float = 0.45,
    kd_temp: float = 2.0,
    ert_weight: float = 0.25,
    label_smoothing: float = 0.03,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.02)
    ema = ModelEMA(model, decay=0.992) if use_ema else None

    best_nll = 1e9
    best_sd = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        ert_sum = 0.0
        n_batches = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            feats = model.forward_features(x)
            logits = model.head(model.drop(feats))

            # 1. Ground-truth cross entropy
            ce = F.cross_entropy(logits, y, label_smoothing=label_smoothing)

            # 2. Teacher distillation from shipped cell-reference.onnx
            with torch.no_grad():
                t_logits = teacher(x)
            kd = F.kl_div(
                F.log_softmax(logits / kd_temp, dim=-1),
                F.softmax(t_logits / kd_temp, dim=-1),
                reduction="batchmean",
            ) * (kd_temp ** 2)

            # 3. Edit-Ready Training (ERT) closed-form rank-one edit rehearsal
            ert = ert_rehearsal_loss(
                feats,
                model.head(feats),
                y,
                model.head,
                num_episodes=3,
                margin_delta=2.0,
                locality_weight=1.5,
            )

            loss = (1.0 - kd_weight) * ce + kd_weight * kd + ert_weight * ert

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)

            loss_sum += float(loss.item())
            ert_sum += float(ert.item())
            n_batches += 1

        val_acc, val_nll, _, _ = evaluate_model(model, val_loader, device)
        dt = time.time() - t0
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_sum/n_batches:.4f} ert={ert_sum/n_batches:.4f} "
            f"| val_acc={val_acc*100:.2f}% val_nll={val_nll:.4f} ({dt:.1f}s)"
        )
        if val_nll < best_nll:
            best_nll = val_nll
            best_sd = copy.deepcopy(model.state_dict())

    ema_sd = copy.deepcopy(ema.ema.state_dict()) if ema is not None else best_sd
    return best_sd, ema_sd


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training CompactCellNet on {device} ===")

    d = np.load(ROOT / "data" / "emnist_byclass_letters.npz")
    tr_imgs, tr_lbls = d["train_images"], d["train_labels"]
    te_imgs, te_lbls = d["test_images"], d["test_labels"]
    fonts = discover_fonts()
    print(f"Loaded real EMNIST ByClass: train={len(tr_lbls)}, test={len(te_lbls)}, fonts={len(fonts)}")

    # Split official EMNIST test set into val (first half per class) and calibration (second half)
    val_mask = np.arange(len(te_lbls)) % 2 == 0
    cal_mask = ~val_mask

    val_ds = RealPenlockCellDataset(te_imgs[val_mask], te_lbls[val_mask], fonts, samples_per_epoch=29 * 250, eval_mode=True, seed=101)
    cal_ds = RealPenlockCellDataset(te_imgs[cal_mask], te_lbls[cal_mask], fonts, samples_per_epoch=29 * 250, eval_mode=True, seed=202)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    cal_loader = DataLoader(cal_ds, batch_size=256, shuffle=False, num_workers=0)

    teacher = ShippedCellTeacher(REPO / "penlock-scan/models/cell-reference.onnx").to(device)
    t_acc, t_nll, _, _ = evaluate_model(teacher, val_loader, device)
    print(f"Shipped teacher cell-reference.onnx on real EMNIST+sym val: acc={t_acc*100:.2f}%, nll={t_nll:.4f}")

    # Phase 1: Base ERT + Teacher Distillation training
    base_train_ds = RealPenlockCellDataset(tr_imgs, tr_lbls, fonts, samples_per_epoch=48000, strong_aug=False, seed=1)
    base_loader = DataLoader(base_train_ds, batch_size=192, shuffle=True, num_workers=0)

    model = CompactCellNet(num_classes=CELL_CLASSES, dropout=0.12).to(device)
    print(f"CompactCellNet params: {sum(p.numel() for p in model.parameters()):,}")

    print("\n--- Phase 1: Base ERT + Distillation Training ---")
    base_sd, ema_sd = train_phase(
        model, teacher, base_loader, val_loader, device,
        epochs=14, lr=2.5e-3, kd_weight=0.45, ert_weight=0.25, label_smoothing=0.03,
    )

    # Phase 2: Weight-Space Ensembling (Model Soup) — spawn 3 diverse short trajectories from base_sd
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("base", base_sd), ("ema", ema_sd)]

    branch_configs = [
        ("soup_strong_aug", dict(strong_aug=True, epochs=4, lr=6e-4, kd_weight=0.40, ert_weight=0.30, label_smoothing=0.02, seed=11)),
        ("soup_high_ert",   dict(strong_aug=False, epochs=4, lr=5e-4, kd_weight=0.35, ert_weight=0.50, label_smoothing=0.02, seed=22)),
        ("soup_clean_kd",   dict(strong_aug=False, epochs=4, lr=4e-4, kd_weight=0.55, ert_weight=0.15, label_smoothing=0.01, seed=33)),
    ]

    for bname, cfg in branch_configs:
        print(f"\n--- Phase 2: Weight-Space Soup Branch '{bname}' ---")
        model.load_state_dict(base_sd)
        b_ds = RealPenlockCellDataset(tr_imgs, tr_lbls, fonts, samples_per_epoch=32000, strong_aug=cfg["strong_aug"], seed=cfg["seed"])
        b_loader = DataLoader(b_ds, batch_size=192, shuffle=True, num_workers=0)
        b_sd, _ = train_phase(
            model, teacher, b_loader, val_loader, device,
            epochs=cfg["epochs"], lr=cfg["lr"], kd_weight=cfg["kd_weight"],
            ert_weight=cfg["ert_weight"], label_smoothing=cfg["label_smoothing"], use_ema=False,
        )
        candidates.append((bname, b_sd))

    # Phase 3: Greedy Weight-Space Model Soup selection on val NLL
    print("\n--- Phase 3: Greedy Weight-Space Model Soup ---")
    scored = []
    for name, sd in candidates:
        model.load_state_dict(sd)
        update_bn_stats(model, base_loader, device, max_batches=50)
        acc, nll, _, _ = evaluate_model(model, val_loader, device)
        print(f"  candidate {name:16s}: val_acc={acc*100:.2f}%, val_nll={nll:.4f}")
        scored.append((nll, acc, name, copy.deepcopy(model.state_dict())))

    scored.sort(key=lambda x: x[0])
    chosen = [scored[0][3]]
    chosen_names = [scored[0][2]]
    best_soup_nll = scored[0][0]
    best_soup_acc = scored[0][1]

    for nll, acc, name, sd in scored[1:]:
        trial_sd = average_state_dicts(chosen + [sd])
        model.load_state_dict(trial_sd)
        update_bn_stats(model, base_loader, device, max_batches=60)
        t_acc2, t_nll2, _, _ = evaluate_model(model, val_loader, device)
        print(f"  + trying {name:16s} -> soup_acc={t_acc2*100:.2f}%, soup_nll={t_nll2:.4f}")
        if t_nll2 < best_soup_nll:
            chosen.append(sd)
            chosen_names.append(name)
            best_soup_nll = t_nll2
            best_soup_acc = t_acc2

    final_sd = average_state_dicts(chosen)
    model.load_state_dict(final_sd)
    update_bn_stats(model, base_loader, device, max_batches=80)
    print(f"Selected Weight-Space Soup ({chosen_names}): val_acc={best_soup_acc*100:.2f}%, val_nll={best_soup_nll:.4f}")

    # Phase 4: Temperature + Last-Layer Laplace GP calibration on held-out calibration split & ONNX export
    cal_acc, cal_nll_raw, cal_logits, cal_targets = evaluate_model(model, cal_loader, device)
    temp = fit_temperature(cal_logits, cal_targets)
    sc = cal_logits / temp
    sc -= sc.max(axis=1, keepdims=True)
    cal_nll_post = float(np.mean(np.log(np.exp(sc).sum(axis=1)) - sc[np.arange(len(cal_targets)), cal_targets]))
    print(f"Calibration split: acc={cal_acc*100:.2f}%, raw_nll={cal_nll_raw:.4f} -> calibrated_nll={cal_nll_post:.4f} (T={temp:.3f})")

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
    print("Cell Last-Layer Laplace GP diagnostics:", json.dumps(gp_diag, indent=2))
    gp_wrapper = LastLayerGPWrapper(model, feat_mean, gp_L, gp_T, gp_gamma)

    torch.save(
        {"state_dict": model.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS / "compact_cell.pt",
    )
    export_info = bake_temperature_and_export_onnx(
        model,
        model.head,
        temp,
        torch.zeros(1, 1, CELL_SIZE, CELL_SIZE),
        "cell",
        RUNS / "cell-compact-fp32.onnx",
        RUNS / "cell-compact-int8.onnx",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper,
        torch.zeros(1, 1, CELL_SIZE, CELL_SIZE),
        "cell",
        RUNS / "cell-compact-gp-fp32.onnx",
        RUNS / "cell-compact-gp-int8.onnx",
    )
    export_info.update({
        "gp_export": gp_export,
        "gp_diag": gp_diag,
        "temperature": temp,
        "soup_members": chosen_names,
        "val_acc": best_soup_acc,
        "val_nll": best_soup_nll,
        "cal_acc": cal_acc,
        "cal_nll": cal_nll_post,
        "teacher_val_acc": t_acc,
        "teacher_val_nll": t_nll,
    })
    (RUNS / "metrics.json").write_text(json.dumps(export_info, indent=2))
    print("Exported:", json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
