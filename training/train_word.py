"""Train CompactWordNet (<= 0.95 MB INT8, ~2.6x faster on CPU) using real IAM handwritten
words + real EMNIST-byclass letter-stitched BIP39 words (all 2048 classes), teacher distillation
from shipped word-reference.onnx, Edit-Ready Training (ERT), and Weight-Space Model Soup."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import (
    WORD_CLASSES,
    WORD_HEIGHT,
    WORD_WIDTH,
    ModelEMA,
    average_state_dicts,
    bake_temperature_and_export_onnx,
    canonical_canvas,
    canvas_to_tensor,
    ert_rehearsal_loss,
    fit_temperature,
    load_bip39_words,
)
from models import CompactWordNet
from teacher import ShippedWordTeacher

ROOT = Path(__file__).parent
REPO = ROOT.parent
RUNS = ROOT / "runs" / "word"


class RealHandwritingWordSynthesizer:
    """Composes real human handwritten characters from EMNIST ByClass into full BIP39 words.

    Every glyph stroke comes from a real human writer (NIST SD19 / EMNIST ByClass).
    """

    def __init__(self, emnist_imgs: np.ndarray, emnist_lbls: np.ndarray):
        # 0..25 = uppercase A..Z, 26..51 = lowercase a..z
        self.upper: list[list[np.ndarray]] = [[] for _ in range(26)]
        self.lower: list[list[np.ndarray]] = [[] for _ in range(26)]
        # Pre-crop tight bounding boxes of real EMNIST glyphs once for super fast stitching
        for img, lbl in zip(emnist_imgs, emnist_lbls):
            ys, xs = np.nonzero(img > 40)
            if len(xs) < 6:
                continue
            crop = img[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
            c = int(lbl)
            if c < 26:
                self.upper[c].append(crop)
            else:
                self.lower[c - 26].append(crop)

        # Natural relative vertical metrics for lowercase letters (height, y_offset from x-height top)
        # Ascenders: b, d, f, h, k, l, t  |  Descenders: g, j, p, q, y
        self.ascenders = set("bdfhklt")
        self.descenders = set("gjpqy")

    def render_word(self, word: str, rng: np.random.Generator, strong_aug: bool = False) -> np.ndarray:
        # Case style: 78% all lowercase, 14% Title Case, 8% ALL CAPS
        r_case = rng.random()
        if r_case < 0.78:
            case_mode = "lower"
        elif r_case < 0.92:
            case_mode = "title"
        else:
            case_mode = "upper"

        # Shared writer-style parameters across the word
        x_height = int(rng.integers(24, 34))
        spacing_mean = float(rng.uniform(-2.5, 5.5))  # negative = touching/cursive overlap!
        slant = float(rng.uniform(-0.22, 0.22) if strong_aug else rng.uniform(-0.14, 0.14))
        word_angle = float(rng.uniform(-5.0, 5.0) if strong_aug else rng.uniform(-3.0, 3.0))
        ink_darkness = float(rng.uniform(0.55, 0.96))
        # Cover full real phone-camera exposure range: dim indoor paper (95) to bright scan (253)
        paper_bg = float(rng.uniform(95.0, 253.0)) if rng.random() < 0.65 else float(rng.uniform(210.0, 253.0))

        glyphs = []
        total_w = 12
        for i, ch in enumerate(word):
            ci = ord(ch) - ord("a")
            use_upper = (case_mode == "upper") or (case_mode == "title" and i == 0)
            pool = self.upper[ci] if (use_upper or not self.lower[ci]) else self.lower[ci]
            g = pool[int(rng.integers(len(pool)))]

            gh, gw = g.shape
            if use_upper:
                target_h = int(round(x_height * rng.uniform(1.30, 1.55)))
                y_off = int(round(x_height * 0.45)) - target_h + x_height
            elif ch in self.ascenders:
                target_h = int(round(x_height * rng.uniform(1.25, 1.55)))
                y_off = x_height - target_h + int(round(x_height * 0.45))
            elif ch in self.descenders:
                target_h = int(round(x_height * rng.uniform(1.25, 1.55)))
                y_off = int(round(x_height * 0.45))
            else:
                target_h = int(round(x_height * rng.uniform(0.88, 1.12)))
                y_off = int(round(x_height * 0.45)) + (x_height - target_h)

            target_h = max(10, target_h)
            target_w = max(5, int(round(gw * (target_h / max(1, gh)) * rng.uniform(0.85, 1.18))))
            g_res = np.array(
                Image.fromarray(g, mode="L").resize((target_w, target_h), resample=Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            y_jit = int(round(rng.uniform(-2.2, 2.2)))
            glyphs.append((g_res, y_off + y_jit))
            gap = int(round(spacing_mean + rng.uniform(-1.5, 2.0)))
            total_w += target_w + gap

        canvas_h = int(round(x_height * 2.5)) + 16
        canvas_w = max(32, total_w + 16)
        ink_map = np.zeros((canvas_h, canvas_w), dtype=np.float32)

        x_cursor = 8
        for g_res, y_pos in glyphs:
            gh, gw = g_res.shape
            y0 = max(0, min(canvas_h - gh, y_pos + 6))
            x0 = max(0, min(canvas_w - gw, x_cursor))
            patch = ink_map[y0 : y0 + gh, x0 : x0 + gw]
            ink_map[y0 : y0 + gh, x0 : x0 + gw] = np.maximum(patch, g_res[: patch.shape[0], : patch.shape[1]])
            gap = int(round(spacing_mean + rng.uniform(-1.5, 2.0)))
            x_cursor = max(0, x0 + gw + gap)

        # Convert ink intensity to realistic dark-ink-on-paper grayscale image
        img_f = paper_bg * (1.0 - ink_map * ink_darkness)

        # Subtle illumination gradient across paper
        if rng.random() < 0.7:
            gx = np.linspace(rng.uniform(-18, 18), rng.uniform(-18, 18), canvas_w, dtype=np.float32)[None, :]
            gy = np.linspace(rng.uniform(-10, 10), rng.uniform(-10, 10), canvas_h, dtype=np.float32)[:, None]
            img_f = img_f + gx + gy

        # Optional faint notebook ruled line or dot-grid dots
        r_paper = rng.random()
        if r_paper < 0.22:
            line_y = int(round(x_height * 1.45 + 6 + rng.uniform(-2, 3)))
            if 1 <= line_y < canvas_h - 1:
                line_val = paper_bg - rng.uniform(15, 45)
                img_f[line_y : line_y + 1, :] = np.minimum(img_f[line_y : line_y + 1, :], line_val)
        elif r_paper < 0.37:
            step = int(rng.integers(14, 24))
            ox = int(rng.integers(0, step))
            oy = int(rng.integers(0, step))
            dot_val = paper_bg - rng.uniform(18, 48)
            for yy in range(oy, canvas_h - 1, step):
                for xx in range(ox, canvas_w - 1, step):
                    img_f[yy : yy + 2, xx : xx + 2] = np.minimum(img_f[yy : yy + 2, xx : xx + 2], dot_val)

        # Sensor noise
        if rng.random() < 0.6:
            img_f = img_f + rng.normal(0.0, float(rng.uniform(1.5, 6.0)), img_f.shape).astype(np.float32)

        pil = Image.fromarray(np.clip(img_f, 0, 255).astype(np.uint8), mode="L")
        # Slant + slight rotation
        if abs(slant) > 0.02:
            pil = pil.transform(
                pil.size,
                Image.Transform.AFFINE,
                (1.0, slant, -slant * canvas_h * 0.5, 0.0, 1.0, 0.0),
                resample=Image.Resampling.BILINEAR,
                fillcolor=int(round(paper_bg)),
            )
        if abs(word_angle) > 0.5:
            pil = pil.rotate(word_angle, fillcolor=int(round(paper_bg)), resample=Image.Resampling.BILINEAR)
        if rng.random() < (0.45 if strong_aug else 0.25):
            pil = pil.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.0))))

        return canonical_canvas(np.array(pil, dtype=np.uint8))


def augment_canvas(canvas_u8: np.ndarray, rng: np.random.Generator, strong: bool = False) -> np.ndarray:
    """Real phone-camera exposure, contrast, lighting gradient, and geometric jitter on 48x256 canvas.

    Preserves the exact 2px white border (255) that canonical_canvas (stretch-fill-v2) always writes.
    """
    arr = canvas_u8.astype(np.float32)
    interior = arr[2:-2, 2:-2]

    # 1. Realistic phone-camera paper exposure & ink contrast (bright scan -> dim indoor gray paper ~95-160)
    if rng.random() < (0.80 if strong else 0.65):
        # Target paper brightness + ink floor
        paper_scale = float(rng.uniform(0.38, 1.02) if strong else rng.uniform(0.42, 1.02))
        gamma = float(rng.uniform(0.75, 1.40) if strong else rng.uniform(0.82, 1.25))
        interior = 255.0 * np.power(np.clip(interior / 255.0, 0.0, 1.0), gamma) * paper_scale
        # Subtle illumination gradient across the word crop
        if rng.random() < 0.60:
            gh, gw = interior.shape
            gx = np.linspace(rng.uniform(-16, 16), rng.uniform(-16, 16), gw, dtype=np.float32)[None, :]
            gy = np.linspace(rng.uniform(-10, 10), rng.uniform(-10, 10), gh, dtype=np.float32)[:, None]
            interior = interior + gx + gy
        # Occasional raised black level (washed-out / low-contrast ink photo)
        if rng.random() < 0.35:
            floor = float(rng.uniform(5.0, 38.0))
            interior = floor + interior * (1.0 - floor / 255.0)
    else:
        alpha = float(rng.uniform(0.80, 1.25) if strong else rng.uniform(0.88, 1.15))
        beta = float(rng.uniform(-16, 16) if strong else rng.uniform(-10, 10))
        interior = 255.0 - (255.0 - interior) * alpha + beta

    # Occasional faint dot-grid dots inside interior
    if rng.random() < 0.18:
        gh, gw = interior.shape
        step = int(rng.integers(14, 26))
        ox, oy = int(rng.integers(0, step)), int(rng.integers(0, step))
        dot_drop = float(rng.uniform(12.0, 38.0))
        for yy in range(oy, gh - 1, step):
            for xx in range(ox, gw - 1, step):
                interior[yy : yy + 2, xx : xx + 2] -= dot_drop

    if rng.random() < 0.55:
        interior = interior + rng.normal(0.0, float(rng.uniform(1.0, 5.5)), interior.shape).astype(np.float32)

    out = np.full_like(canvas_u8, 255, dtype=np.uint8)
    out[2:-2, 2:-2] = np.clip(interior, 0, 255).astype(np.uint8)

    if rng.random() < (0.45 if strong else 0.25):
        pil = Image.fromarray(out[2:-2, 2:-2], mode="L")
        dx = int(rng.integers(-4, 5))
        dy = int(rng.integers(-2, 3))
        bg_fill = int(np.median(out[2:-2, 2:-2]))
        if dx != 0 or dy != 0:
            pil = pil.transform(
                pil.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy),
                resample=Image.Resampling.BILINEAR, fillcolor=bg_fill,
            )
        if rng.random() < 0.45:
            pil = pil.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.9))))
        out[2:-2, 2:-2] = np.array(pil, dtype=np.uint8)
    return out


class PairAwareRealWordDataset(Dataset):
    """Yields batches containing BOTH:
    - Real IAM handwritten words (exact BIP39 labeled + unlabeled real words for teacher KD)
    - Real EMNIST-stitched handwritten BIP39 words covering ALL 2,048 classes,
      grouped in pairs so Edit-Ready Training (ERT) always has rich (support, query) pairs!
    """

    def __init__(
        self,
        words: list[str],
        iam_canvases: np.ndarray,
        iam_labels: np.ndarray,
        synth: RealHandwritingWordSynthesizer,
        num_pairs_per_epoch: int = 24000,
        iam_ratio: float = 0.45,
        strong_aug: bool = False,
        seed: int = 0,
    ):
        self.words = words
        self.iam_canvases = iam_canvases
        self.iam_labels = iam_labels
        self.synth = synth
        self.num_pairs = num_pairs_per_epoch
        self.iam_ratio = iam_ratio
        self.strong_aug = strong_aug
        self.seed = seed

        # Index real IAM BIP39 samples by word_id for fast paired retrieval
        self.iam_by_word: dict[int, np.ndarray] = {}
        pos_idx = np.nonzero(iam_labels >= 0)[0]
        for wid in np.unique(iam_labels[pos_idx]):
            self.iam_by_word[int(wid)] = np.nonzero(iam_labels == wid)[0]
        self.iam_pos_idx = pos_idx
        self.iam_unlbl_idx = np.nonzero(iam_labels < 0)[0]

    def __len__(self) -> int:
        # Each item returns a PAIR of (canvas, label), collated into 2*batch_size samples!
        return self.num_pairs

    def _sample_word_instance(self, wid: int, rng: np.random.Generator) -> np.ndarray:
        # Prefer real IAM crop when available (65% of the time), else real EMNIST-stitched handwriting
        if wid in self.iam_by_word and rng.random() < 0.65:
            pool = self.iam_by_word[wid]
            c = self.iam_canvases[int(pool[int(rng.integers(len(pool)))])]
            return augment_canvas(c, rng, strong=self.strong_aug)
        return self.synth.render_word(self.words[wid], rng, strong_aug=self.strong_aug)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + idx * 10007 + random.randint(0, 1_000_000))
        r = rng.random()
        if r < self.iam_ratio * 0.45 and len(self.iam_unlbl_idx) > 1:
            # Unlabeled real IAM English handwritten words (pure teacher KL distillation on real cursive!)
            i1 = int(self.iam_unlbl_idx[int(rng.integers(len(self.iam_unlbl_idx)))])
            i2 = int(self.iam_unlbl_idx[int(rng.integers(len(self.iam_unlbl_idx)))])
            c1 = augment_canvas(self.iam_canvases[i1], rng, strong=self.strong_aug)
            c2 = augment_canvas(self.iam_canvases[i2], rng, strong=self.strong_aug)
            return torch.from_numpy(canvas_to_tensor(c1)), -1, torch.from_numpy(canvas_to_tensor(c2)), -1

        if r < self.iam_ratio and len(self.iam_pos_idx) > 0:
            # Real IAM BIP39 word paired with a second realization (IAM or EMNIST-stitched)
            i1 = int(self.iam_pos_idx[int(rng.integers(len(self.iam_pos_idx)))])
            wid = int(self.iam_labels[i1])
            c1 = augment_canvas(self.iam_canvases[i1], rng, strong=self.strong_aug)
            c2 = self._sample_word_instance(wid, rng)
            return torch.from_numpy(canvas_to_tensor(c1)), wid, torch.from_numpy(canvas_to_tensor(c2)), wid

        # Uniform across ALL 2,048 BIP39 classes — guarantees 100% vocabulary coverage & ERT pairs!
        wid = int(rng.integers(0, WORD_CLASSES))
        c1 = self._sample_word_instance(wid, rng)
        c2 = self._sample_word_instance(wid, rng)
        return torch.from_numpy(canvas_to_tensor(c1)), wid, torch.from_numpy(canvas_to_tensor(c2)), wid


def collate_pairs(batch):
    x1, y1, x2, y2 = zip(*batch)
    x = torch.stack(list(x1) + list(x2), dim=0)
    y = torch.tensor(list(y1) + list(y2), dtype=torch.long)
    return x, y


class EvalCanvasDataset(Dataset):
    def __init__(self, canvases: np.ndarray, labels: np.ndarray):
        self.canvases = canvases
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return torch.from_numpy(canvas_to_tensor(self.canvases[idx])), int(self.labels[idx])


@torch.no_grad()
def evaluate_word_model(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        logits = model(x.to(device)).cpu().numpy()
        all_logits.append(logits)
        all_targets.append(y.numpy())
    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    top1 = float(np.mean(logits.argmax(axis=1) == targets))
    t5 = np.argpartition(-logits, 5, axis=1)[:, :5]
    top5 = float(np.mean([y in row for y, row in zip(targets, t5)]))
    shifted = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(shifted).sum(axis=1))
    nll = float(np.mean(lse - shifted[np.arange(len(targets)), targets]))
    return top1, top5, nll, logits, targets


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
    model: CompactWordNet,
    teacher: ShippedWordTeacher,
    train_loader: DataLoader,
    val_iam_loader: DataLoader,
    val_all2048_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    kd_weight: float = 0.55,
    kd_temp: float = 2.5,
    ert_weight: float = 0.20,
    label_smoothing: float = 0.04,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    total_steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.02)
    ema = ModelEMA(model, decay=0.994) if use_ema else None

    best_score = 1e9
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

            # 1. Teacher distillation on ALL samples (including unlabeled real IAM words!)
            with torch.no_grad():
                t_logits = teacher(x)
            kd = F.kl_div(
                F.log_softmax(logits / kd_temp, dim=-1),
                F.softmax(t_logits / kd_temp, dim=-1),
                reduction="batchmean",
            ) * (kd_temp ** 2)

            # 2. Ground-truth CE + Edit-Ready Training on labeled BIP39 samples
            lbl_mask = y >= 0
            if lbl_mask.any():
                ce = F.cross_entropy(logits[lbl_mask], y[lbl_mask], label_smoothing=label_smoothing)
                ert = ert_rehearsal_loss(
                    feats[lbl_mask],
                    model.head(feats[lbl_mask]),
                    y[lbl_mask],
                    model.head,
                    num_episodes=3,
                    margin_delta=2.0,
                    locality_weight=1.5,
                )
            else:
                ce = logits.new_tensor(0.0)
                ert = logits.new_tensor(0.0)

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

        iam_t1, iam_t5, iam_nll, _, _ = evaluate_word_model(model, val_iam_loader, device)
        all_t1, all_t5, all_nll, _, _ = evaluate_word_model(model, val_all2048_loader, device)
        dt = time.time() - t0
        comb_nll = 0.65 * iam_nll + 0.35 * all_nll
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_sum/n_batches:.4f} ert={ert_sum/n_batches:.4f} "
            f"| IAM_val={iam_t1*100:.2f}% (t5={iam_t5*100:.2f}%, nll={iam_nll:.3f}) "
            f"| all2048={all_t1*100:.2f}% (nll={all_nll:.3f}) ({dt:.1f}s)"
        )
        if comb_nll < best_score:
            best_score = comb_nll
            best_sd = copy.deepcopy(model.state_dict())

    ema_sd = copy.deepcopy(ema.ema.state_dict()) if ema is not None else best_sd
    return best_sd, ema_sd


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training CompactWordNet (emb=256, <=0.95 MB INT8) on {device} ===")

    words = load_bip39_words()
    emnist = np.load(ROOT / "data" / "emnist_byclass_letters.npz")
    iam = np.load(ROOT / "data" / "iam_words_clean.npz")

    train_synth = RealHandwritingWordSynthesizer(emnist["train_images"], emnist["train_labels"])
    test_synth = RealHandwritingWordSynthesizer(emnist["test_images"], emnist["test_labels"])

    # Build deterministic 2,048-class EMNIST-test real-handwriting validation set (1 sample per BIP39 word)
    rng_val = np.random.default_rng(777)
    all2048_canvases = np.stack([test_synth.render_word(w, rng_val, strong_aug=False) for w in words], axis=0)
    all2048_labels = np.arange(WORD_CLASSES, dtype=np.int32)

    val_iam_loader = DataLoader(EvalCanvasDataset(iam["val_canvases"], iam["val_labels"]), batch_size=256, shuffle=False)
    test_iam_loader = DataLoader(EvalCanvasDataset(iam["test_canvases"], iam["test_labels"]), batch_size=256, shuffle=False)
    val_all2048_loader = DataLoader(EvalCanvasDataset(all2048_canvases, all2048_labels), batch_size=256, shuffle=False)

    teacher = ShippedWordTeacher(REPO / "words/models/word-reference.onnx").to(device)
    t_iam1, t_iam5, t_iam_nll, _, _ = evaluate_word_model(teacher, val_iam_loader, device)
    t_all1, t_all5, t_all_nll, _, _ = evaluate_word_model(teacher, val_all2048_loader, device)
    t_test1, t_test5, t_test_nll, _, _ = evaluate_word_model(teacher, test_iam_loader, device)
    print(
        f"Shipped teacher (11.74 MB) | IAM_val={t_iam1*100:.2f}% (t5={t_iam5*100:.2f}%, nll={t_iam_nll:.3f}) "
        f"| IAM_test={t_test1*100:.2f}% (t5={t_test5*100:.2f}%) | all2048={t_all1*100:.2f}%"
    )

    model = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256, dropout=0.12).to(device)
    print(f"CompactWordNet params: {sum(p.numel() for p in model.parameters()):,}")

    # Phase 1: Base ERT + Real-Data Teacher Distillation (paired batches: 96 pairs = 192 samples/batch)
    base_ds = PairAwareRealWordDataset(
        words, iam["train_canvases"], iam["train_labels"], train_synth,
        num_pairs_per_epoch=28000, iam_ratio=0.45, strong_aug=False, seed=1,
    )
    base_loader = DataLoader(base_ds, batch_size=96, shuffle=True, collate_fn=collate_pairs, num_workers=0)

    print("\n--- Phase 1: Base ERT + Teacher Distillation Training ---")
    base_sd, ema_sd = train_phase(
        model, teacher, base_loader, val_iam_loader, val_all2048_loader, device,
        epochs=20, lr=3e-3, kd_weight=0.55, kd_temp=2.5, ert_weight=0.20, label_smoothing=0.04,
    )

    # Phase 2: Weight-Space Model Soup — spawn 3 diverse trajectories from shared base_sd
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("base", base_sd), ("ema", ema_sd)]
    branch_configs = [
        ("soup_iam_real",  dict(iam_ratio=0.65, strong_aug=False, epochs=5, lr=7e-4, kd_weight=0.55, ert_weight=0.20, label_smoothing=0.03, seed=11)),
        ("soup_high_ert",  dict(iam_ratio=0.45, strong_aug=False, epochs=5, lr=6e-4, kd_weight=0.45, ert_weight=0.40, label_smoothing=0.02, seed=22)),
        ("soup_robust",    dict(iam_ratio=0.50, strong_aug=True,  epochs=5, lr=6e-4, kd_weight=0.50, ert_weight=0.25, label_smoothing=0.03, seed=33)),
    ]

    for bname, cfg in branch_configs:
        print(f"\n--- Phase 2: Weight-Space Soup Branch '{bname}' ---")
        model.load_state_dict(base_sd)
        b_ds = PairAwareRealWordDataset(
            words, iam["train_canvases"], iam["train_labels"], train_synth,
            num_pairs_per_epoch=20000, iam_ratio=cfg["iam_ratio"], strong_aug=cfg["strong_aug"], seed=cfg["seed"],
        )
        b_loader = DataLoader(b_ds, batch_size=96, shuffle=True, collate_fn=collate_pairs, num_workers=0)
        b_sd, _ = train_phase(
            model, teacher, b_loader, val_iam_loader, val_all2048_loader, device,
            epochs=cfg["epochs"], lr=cfg["lr"], kd_weight=cfg["kd_weight"],
            ert_weight=cfg["ert_weight"], label_smoothing=cfg["label_smoothing"], use_ema=False,
        )
        candidates.append((bname, b_sd))

    # Phase 3: Greedy Weight-Space Model Soup selection on combined real IAM + 2048-class val NLL
    print("\n--- Phase 3: Greedy Weight-Space Model Soup ---")
    scored = []
    for name, sd in candidates:
        model.load_state_dict(sd)
        update_bn_stats(model, base_loader, device, max_batches=50)
        iam1, iam5, iam_nll, _, _ = evaluate_word_model(model, val_iam_loader, device)
        all1, _, all_nll, _, _ = evaluate_word_model(model, val_all2048_loader, device)
        comb = 0.65 * iam_nll + 0.35 * all_nll
        print(f"  candidate {name:16s}: IAM_val={iam1*100:.2f}% (nll={iam_nll:.3f}) | all2048={all1*100:.2f}% (nll={all_nll:.3f}) | comb={comb:.4f}")
        scored.append((comb, iam1, all1, name, copy.deepcopy(model.state_dict())))

    scored.sort(key=lambda x: x[0])
    chosen = [scored[0][4]]
    chosen_names = [scored[0][3]]
    best_comb = scored[0][0]

    for comb, _, _, name, sd in scored[1:]:
        trial_sd = average_state_dicts(chosen + [sd])
        model.load_state_dict(trial_sd)
        update_bn_stats(model, base_loader, device, max_batches=60)
        iam1, _, iam_nll, _, _ = evaluate_word_model(model, val_iam_loader, device)
        all1, _, all_nll, _, _ = evaluate_word_model(model, val_all2048_loader, device)
        t_comb = 0.65 * iam_nll + 0.35 * all_nll
        print(f"  + trying {name:16s} -> IAM_val={iam1*100:.2f}% (nll={iam_nll:.3f}) | all2048={all1*100:.2f}% | comb={t_comb:.4f}")
        if t_comb < best_comb:
            chosen.append(sd)
            chosen_names.append(name)
            best_comb = t_comb

    final_sd = average_state_dicts(chosen)
    model.load_state_dict(final_sd)
    update_bn_stats(model, base_loader, device, max_batches=80)

    # Phase 4: Calibrate temperature on real IAM val, evaluate on untouched real IAM test
    val_t1, val_t5, val_nll_raw, val_logits, val_targets = evaluate_word_model(model, val_iam_loader, device)
    temp = fit_temperature(val_logits, val_targets)
    test_t1, test_t5, test_nll_raw, test_logits, test_targets = evaluate_word_model(model, test_iam_loader, device)
    all_t1, all_t5, all_nll_raw, _, _ = evaluate_word_model(model, val_all2048_loader, device)

    sc = test_logits / temp
    sc -= sc.max(axis=1, keepdims=True)
    test_nll_cal = float(np.mean(np.log(np.exp(sc).sum(axis=1)) - sc[np.arange(len(test_targets)), test_targets]))
    print(
        f"\nSelected Weight-Space Soup ({chosen_names}) | T={temp:.3f}\n"
        f"  Real IAM test ({len(test_targets)} words): top1={test_t1*100:.2f}%, top5={test_t5*100:.2f}%, cal_nll={test_nll_cal:.4f} (teacher top1={t_test1*100:.2f}%)\n"
        f"  All 2048 EMNIST-test words: top1={all_t1*100:.2f}%, top5={all_t5*100:.2f}% (teacher top1={t_all1*100:.2f}%)"
    )

    torch.save({"state_dict": model.state_dict(), "temperature": temp, "soup": chosen_names}, RUNS / "compact_word.pt")
    export_info = bake_temperature_and_export_onnx(
        model,
        model.head,
        temp,
        torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH),
        "word",
        RUNS / "word-compact-fp32.onnx",
        RUNS / "word-compact-int8.onnx",
    )

    # Write matching calibration files bound to both FP32 and INT8 SHA-256 digests
    for tag, sha in [("fp32", export_info["fp32_sha256"]), ("int8", export_info["int8_sha256"])]:
        cal_text = (
            f"temperature={temp:.4f}\n"
            f"min_prob=0.3\n"
            f"min_margin=0.8\n"
            f"model_sha256={sha}\n"
            f"canon_rule=stretch-fill-v2\n"
            f"prior=flat\n"
            f"decision_temperature=1.25\n"
            f"check_below=0.98\n"
        )
        (RUNS / f"word-compact-{tag}.calibration").write_text(cal_text)

    export_info.update({
        "temperature": temp,
        "soup_members": chosen_names,
        "iam_val_top1": val_t1,
        "iam_val_top5": val_t5,
        "iam_test_top1": test_t1,
        "iam_test_top5": test_t5,
        "iam_test_cal_nll": test_nll_cal,
        "all2048_top1": all_t1,
        "all2048_top5": all_t5,
        "teacher_iam_test_top1": t_test1,
        "teacher_all2048_top1": t_all1,
    })
    (RUNS / "metrics.json").write_text(json.dumps(export_info, indent=2))
    print("Exported:", json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
