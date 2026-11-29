"""v4 Architecture Upgrade: Train SeqWordNet (~836 KB INT8 WITH GP — 160 KB smaller than v3!)
combining:
  1. Anisotropic SE-DW backbone preserving T=32 horizontal frames (4x finer than v3's T=8)
  2. 2-layer 1D Conformer-lite sequence encoder (local DWConv k=5 + global MHSA)
  3. PARSeq-style 8-slot positional character cross-attention + slot self-attention decoder
  4. Exact 2,048-word character-by-character Gather spelling scorer (16 KB uint8 table!)
     + compact 64-dim whole-word visual residual head + Last-Layer Laplace GP
  5. Trained across ALL 6 real human handwriting corpora:
       IAM (57K) + IBM Handwriting + IMGUR5K + Kaggle CC0 (45K) + Bentham/Med (4K) + EMNIST (163K)
     with Exact 8-Slot Character CE + T=32 Aux CTC + 3-Model Ensemble Teacher KD + Hard-Neg ERT
     + Greedy Weight-Space Model Soup.

100% drop-in compatible with bitcoin-vision's Rust [1, 1, 48, 256] -> [1, 2048] ONNX ABI!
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from common import (
    WORD_CLASSES,
    WORD_HEIGHT,
    WORD_WIDTH,
    LastLayerGPWrapper,
    ModelEMA,
    average_state_dicts,
    bake_temperature_and_export_onnx,
    canvas_to_tensor,
    ert_rehearsal_loss,
    export_gp_model_onnx,
    fit_laplace_gp,
    fit_temperature,
    load_bip39_words,
)
from models import CompactWordNet, SeqWordNet
from teacher import ShippedWordTeacher
from train_word import (
    EvalCanvasDataset,
    RealHandwritingWordSynthesizer,
    augment_canvas,
    evaluate_word_model,
    update_bn_stats,
)
from train_word_v2_ctc import build_hard_confusion_neighbors

RUNS_V2 = ROOT / "runs" / "word_v2"
RUNS_V3 = ROOT / "runs" / "word_v3"
RUNS_V4 = ROOT / "runs" / "word_v4_seq"


class EnsembleWordTeacher(nn.Module):
    """3-model diverse ensemble teacher: v2 + v3 + shipped 11.74 MB CNN (~90.5%+ on IAM!)."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.t_ship = ShippedWordTeacher(ROOT / "data" / "shipped-word-reference.onnx")
        self.t_v2 = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256, dropout=0.0)
        ck2 = torch.load(RUNS_V2 / "compact_word.pt", map_location="cpu", weights_only=False)
        self.t_v2.load_state_dict(ck2["state_dict"])
        self.temp_v2 = float(ck2.get("temperature", 1.2))

        self.t_v3 = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256, dropout=0.0)
        ck3 = torch.load(RUNS_V3 / "compact_word.pt", map_location="cpu", weights_only=False)
        self.t_v3.load_state_dict(ck3["state_dict"])
        self.temp_v3 = float(ck3.get("temperature", 1.2))

        self.eval().to(device)
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calibrated probability-space log-mixture (sharper & cleaner than raw logit average)
        p_v2 = F.softmax(self.t_v2(x) / self.temp_v2, dim=-1)
        p_v3 = F.softmax(self.t_v3(x) / self.temp_v3, dim=-1)
        p_sh = F.softmax(self.t_ship(x), dim=-1)
        p_mix = (0.42 * p_v2 + 0.43 * p_v3 + 0.15 * p_sh).clamp_min(1e-7)
        return torch.log(p_mix)


class SeqWordNetWithAuxCTC(nn.Module):
    """Training wrapper attaching a discarded-at-export T=32 CTC head to SeqWordNet."""

    def __init__(self, core: SeqWordNet):
        super().__init__()
        self.core = core
        # 27 classes: 0 = CTC blank, 1..26 = 'a'..'z'
        self.ctc_head = nn.Linear(core.d_model, 27)

    def forward(self, x: torch.Tensor):
        word_logits, char_logits, enc, h = self.core.forward_all(x)
        # Recompute res & spell separately? Actually expose via helper for dual auxiliary supervision
        ctc_logits = self.ctc_head(enc)  # (B, 32, 27)
        return word_logits, char_logits, ctc_logits, h


def encode_slot_targets(texts: list[str], n_slots: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode words of len <= 8 into [B, 8] targets (0..25='a'..'z', 26=<pad>) and valid mask."""
    B = len(texts)
    targets = torch.full((B, n_slots), 26, dtype=torch.long)
    mask = torch.zeros(B, dtype=torch.bool)
    for i, w in enumerate(texts):
        if 1 <= len(w) <= n_slots and w.isalpha() and w.isascii():
            mask[i] = True
            for pos, ch in enumerate(w):
                targets[i, pos] = ord(ch) - ord("a")
    return targets, mask


def encode_ctc_targets(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode words of any length into flattened CTC target tensor (1..26='a'..'z')."""
    flat: list[int] = []
    lengths: list[int] = []
    for w in texts:
        ids = [ord(ch) - ord("a") + 1 for ch in w if "a" <= ch <= "z"]
        if not ids:
            ids = [1]
        flat.extend(ids)
        lengths.append(len(ids))
    return torch.tensor(flat, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def augment_seq_canvas(canvas: np.ndarray, rng: np.random.Generator, strong: bool = False) -> np.ndarray:
    """Extends augment_canvas with tiny stroke dropouts (Random Erasing) for sequence robustness."""
    c = augment_canvas(canvas, rng, strong=strong)
    # Occasional tiny ink dropout (simulates ballpoint skip or dot-grid interference)
    if rng.random() < (0.22 if strong else 0.12):
        c = c.copy()
        eh = int(rng.integers(4, 10))
        ew = int(rng.integers(4, 12))
        ey = int(rng.integers(3, max(4, WORD_HEIGHT - eh - 3)))
        ex = int(rng.integers(3, max(4, WORD_WIDTH - ew - 3)))
        fill = int(np.percentile(c[2:-2, 2:-2], 85))
        c[ey : ey + eh, ex : ex + ew] = fill
    return c


class SixCorpusSeqDataset(Dataset):
    """Unified multi-corpus real handwriting dataset for SeqWordNet v4:
      1. IAM real handwritten words (57,416 train words)
      2. Wild real handwritten words: IBM Handwriting Campaign + IMGUR5K in-the-wild phone photos
      3. Kaggle CC0 block-print/uppercase (45,000) + Bentham archival & Med Rx (3,956)
      4. EMNIST ByClass real-letter stitched BIP39 words + Hard-Negative pairs (all 2,048 words)
    """

    def __init__(
        self,
        words: list[str],
        iam_imgs: np.ndarray,
        iam_y: np.ndarray,
        iam_txt: list[str],
        wild_imgs: np.ndarray,
        wild_y: np.ndarray,
        wild_txt: list[str],
        extra_imgs: np.ndarray,
        extra_y: np.ndarray,
        extra_txt: list[str],
        synth: RealHandwritingWordSynthesizer,
        hard_neighbors: dict[int, list[int]],
        num_samples: int = 56000,
        ratios: tuple[float, float, float, float] = (0.28, 0.24, 0.14, 0.34),
        strong_aug: bool = False,
        seed: int = 0,
    ):
        self.words = words
        self.iam_imgs, self.iam_y, self.iam_txt = iam_imgs, iam_y, iam_txt
        self.wild_imgs, self.wild_y, self.wild_txt = wild_imgs, wild_y, wild_txt
        self.extra_imgs, self.extra_y, self.extra_txt = extra_imgs, extra_y, extra_txt
        self.synth = synth
        self.hard_neighbors = hard_neighbors
        self.hard_keys = sorted(hard_neighbors.keys())
        self.num_samples = num_samples
        self.ratios = ratios
        self.strong_aug = strong_aug
        self.seed = seed

        # Index real BIP39 instances across ALL real corpora (IAM + IBM + IMGUR5K + Kaggle + Bentham)!
        self.real_bip_pools: dict[int, list[tuple[int, int]]] = {}
        for src_id, y_arr in [(0, iam_y), (1, wild_y), (2, extra_y)]:
            pos = np.nonzero(y_arr >= 0)[0]
            for idx in pos:
                wid = int(y_arr[idx])
                self.real_bip_pools.setdefault(wid, []).append((src_id, int(idx)))

        self.iam_pos = np.nonzero(iam_y >= 0)[0]
        self.iam_neg = np.nonzero(iam_y < 0)[0]
        self.wild_pos = np.nonzero(wild_y >= 0)[0]
        self.wild_neg = np.nonzero(wild_y < 0)[0]
        print(
            f"SixCorpusSeqDataset: real BIP39 word coverage = {len(self.real_bip_pools)}/2048 unique words "
            f"(IAM_pos={len(self.iam_pos)}, Wild_pos={len(self.wild_pos)}, Wild_total={len(wild_y)}, Extra_total={len(extra_y)})"
        )

    def __len__(self) -> int:
        return self.num_samples

    def _get_real_by_ref(self, src_id: int, idx: int) -> np.ndarray:
        if src_id == 0:
            return self.iam_imgs[idx]
        if src_id == 1:
            return self.wild_imgs[idx]
        return self.extra_imgs[idx]

    def _sample_bip39(self, wid: int, rng: np.random.Generator) -> tuple[np.ndarray, int, str]:
        pool = self.real_bip_pools.get(wid)
        if pool is not None and rng.random() < 0.70:
            src_id, idx = pool[int(rng.integers(len(pool)))]
            c = augment_seq_canvas(self._get_real_by_ref(src_id, idx), rng, strong=self.strong_aug)
            return c, wid, self.words[wid]
        c = self.synth.render_word(self.words[wid], rng, strong_aug=self.strong_aug)
        return c, wid, self.words[wid]

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx * 10007 + random.randint(0, 1_000_000))
        r = rng.random()
        p_iam, p_wild, p_extra, _ = self.ratios

        if r < p_iam:
            # 60% IAM BIP39, 40% IAM non-BIP39 real cursive words
            if rng.random() < 0.60:
                i = int(self.iam_pos[int(rng.integers(len(self.iam_pos)))])
            else:
                i = int(self.iam_neg[int(rng.integers(len(self.iam_neg)))])
            c = augment_seq_canvas(self.iam_imgs[i], rng, strong=self.strong_aug)
            return torch.from_numpy(canvas_to_tensor(c)), int(self.iam_y[i]), self.iam_txt[i]

        r -= p_iam
        if r < p_wild and len(self.wild_y) > 0:
            # 50% Wild BIP39 (IBM + IMGUR5K!), 50% Wild non-BIP39 (trains 8-slot chars + CTC!)
            if len(self.wild_pos) > 0 and rng.random() < 0.50:
                i = int(self.wild_pos[int(rng.integers(len(self.wild_pos)))])
            else:
                i = int(rng.integers(len(self.wild_y)))
            c = augment_seq_canvas(self.wild_imgs[i], rng, strong=self.strong_aug)
            return torch.from_numpy(canvas_to_tensor(c)), int(self.wild_y[i]), self.wild_txt[i]

        r -= p_wild
        if r < p_extra and len(self.extra_y) > 0:
            # Kaggle CC0 + Bentham archival + Med Rx
            i = int(rng.integers(len(self.extra_y)))
            c = augment_seq_canvas(self.extra_imgs[i], rng, strong=self.strong_aug)
            return torch.from_numpy(canvas_to_tensor(c)), int(self.extra_y[i]), self.extra_txt[i]

        # Balanced uniform coverage of ALL 2,048 BIP39 words + hard confusion neighbors!
        if rng.random() < 0.35:
            w1 = self.hard_keys[int(rng.integers(len(self.hard_keys)))]
            wid = self.hard_neighbors[w1][int(rng.integers(len(self.hard_neighbors[w1])))] if rng.random() < 0.5 else w1
        else:
            wid = int(rng.integers(WORD_CLASSES))
        c, y, txt = self._sample_bip39(wid, rng)
        return torch.from_numpy(canvas_to_tensor(c)), y, txt


def collate_seq(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    txts = [b[2] for b in batch]
    return xs, ys, txts


@torch.no_grad()
def eval_seq_model(
    core: SeqWordNet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Returns (top1, top5, nll, spell_only_top1, logits, targets)."""
    core.eval()
    all_l, all_sp, all_t = [], [], []
    for bx, by in loader:
        bx = bx.to(device, non_blocking=True)
        wl, cl, _, _ = core.forward_all(bx)
        # Also track pure character-spelling accuracy!
        clp = torch.log_softmax(cl, dim=-1).reshape(bx.shape[0], -1)
        sp = clp[:, core.word_char_idx.to(torch.int64)].sum(dim=-1)
        all_l.append(wl.cpu().numpy())
        all_sp.append(sp.cpu().numpy())
        all_t.append(by.numpy())
    logits = np.concatenate(all_l, axis=0)
    sp_logits = np.concatenate(all_sp, axis=0)
    targets = np.concatenate(all_t, axis=0)
    t1 = float((logits.argmax(axis=1) == targets).mean())
    sp_t1 = float((sp_logits.argmax(axis=1) == targets).mean())
    top5_idx = np.argpartition(-logits, 5, axis=1)[:, :5]
    t5 = float(np.any(top5_idx == targets[:, None], axis=1).mean())
    sh = logits - logits.max(axis=1, keepdims=True)
    nll = float(np.mean(np.log(np.exp(sh).sum(axis=1)) - sh[np.arange(len(targets)), targets]))
    return t1, t5, nll, sp_t1, logits, targets


def train_seq_phase(
    wrapper: SeqWordNetWithAuxCTC,
    teacher: EnsembleWordTeacher,
    loader: DataLoader,
    val_iam_loader: DataLoader,
    val_dim_loader: DataLoader,
    val_all_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    warmup_epochs: int = 2,
    slot_weight: float = 1.6,
    ctc_weight: float = 0.35,
    kd_weight: float = 0.32,
    ert_weight: float = 0.15,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    opt = torch.optim.AdamW(wrapper.parameters(), lr=lr, weight_decay=1.5e-2)
    total_steps = epochs * len(loader)
    warmup_steps = max(1, warmup_epochs * len(loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = ModelEMA(wrapper.core, decay=0.997) if use_ema else None
    best_score = float("inf")
    best_sd = copy.deepcopy(wrapper.core.state_dict())

    for ep in range(1, epochs + 1):
        t0 = time.time()
        wrapper.train()
        loss_s = slot_s = ctc_s = ert_s = 0.0
        nb = 0
        for bx, by, txts in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(bx)

            word_logits, char_logits, ctc_logits, h = wrapper(bx)

            # 1. Exact 8-slot character cross-entropy (applies to ALL real words len <= 8!)
            slot_tgt, slot_mask = encode_slot_targets(txts, n_slots=8)
            if slot_mask.any():
                sm = slot_mask.to(device)
                st = slot_tgt[slot_mask].to(device)
                l_slot = F.cross_entropy(
                    char_logits[sm].reshape(-1, 27),
                    st.reshape(-1),
                    label_smoothing=0.03,
                )
            else:
                l_slot = word_logits.new_zeros(())

            # 2. Auxiliary T=32 CTC loss on Conformer encoder (applies to ALL words of any length!)
            ctc_tgt, ctc_lens = encode_ctc_targets(txts)
            ctc_logp = F.log_softmax(ctc_logits, dim=-1).transpose(0, 1).cpu()  # (T=32, B, 27)
            in_lens = torch.full((bx.shape[0],), ctc_logp.shape[0], dtype=torch.long)
            l_ctc = F.ctc_loss(ctc_logp, ctc_tgt, in_lens, ctc_lens, blank=0, zero_infinity=True).to(device)

            # 3. Whole-word BIP39 CE + Ensemble Teacher KD + Residual auxiliary CE + ERT
            bip = by >= 0
            if bip.any():
                wl_b = word_logits[bip]
                yb = by[bip]
                tl_b = t_logits[bip]
                ce_word = F.cross_entropy(wl_b, yb, label_smoothing=0.04)
                T = 2.0
                kd_word = F.kl_div(
                    F.log_softmax(wl_b / T, dim=-1),
                    F.softmax(tl_b / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
                # Keep residual branch healthy and editable
                res_b = wrapper.core.head(h[bip])
                ce_res = F.cross_entropy(res_b, yb, label_smoothing=0.05)
                l_ert = ert_rehearsal_loss(
                    h[bip], res_b, yb, wrapper.core.head,
                    num_episodes=2, margin_delta=2.0, locality_weight=1.5,
                )
                l_bip = (1.0 - kd_weight) * ce_word + kd_weight * kd_word + 0.15 * ce_res
            else:
                l_bip = word_logits.new_zeros(())
                l_ert = word_logits.new_zeros(())

            # Tiny teacher regularization on non-BIP39 so residual head stays smooth
            nbip = ~bip
            if nbip.any():
                T = 2.5
                kd_u = F.kl_div(
                    F.log_softmax(word_logits[nbip] / T, dim=-1),
                    F.softmax(t_logits[nbip] / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
            else:
                kd_u = word_logits.new_zeros(())

            loss = l_bip + slot_weight * l_slot + ctc_weight * l_ctc + 0.05 * kd_u + ert_weight * l_ert

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 3.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(wrapper.core)

            loss_s += float(loss.item())
            slot_s += float(l_slot.item())
            ctc_s += float(l_ctc.item())
            ert_s += float(l_ert.item())
            nb += 1

        v_t1, v_t5, v_nll, v_sp, _, _ = eval_seq_model(wrapper.core, val_iam_loader, device)
        d_t1, _, d_nll, _, _, _ = eval_seq_model(wrapper.core, val_dim_loader, device)
        a_t1, _, a_nll, _, _, _ = eval_seq_model(wrapper.core, val_all_loader, device)
        comb = 0.45 * v_nll + 0.35 * d_nll + 0.20 * a_nll
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_s/nb:.3f} slot={slot_s/nb:.3f} ctc={ctc_s/nb:.3f} "
            f"| IAM_val={v_t1*100:.2f}% (sp={v_sp*100:.2f}%, t5={v_t5*100:.2f}%, nll={v_nll:.3f}) "
            f"| IAM_dim={d_t1*100:.2f}% | all2048={a_t1*100:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if comb < best_score:
            best_score = comb
            best_sd = copy.deepcopy(wrapper.core.state_dict())

    ema_sd = copy.deepcopy(ema.ema.state_dict()) if ema is not None else best_sd
    return best_sd, ema_sd


def main() -> None:
    RUNS_V4.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training SeqWordNet v4 (~836 KB INT8 w/ GP, 6 Real Corpora) on {device} ===", flush=True)

    words = load_bip39_words()
    hard_neighbors = build_hard_confusion_neighbors(words)

    # 1. Load IAM (57K train, 4.3K val, 4.3K test — val/test strictly held out!)
    iam = np.load(ROOT / "data" / "iam_words_clean.npz")
    iam_tr_imgs, iam_tr_y = iam["train_canvases"], iam["train_labels"]
    iam_tr_txt = json.loads((ROOT / "data" / "iam_train_texts.json").read_text())
    val_imgs, val_y = iam["val_canvases"], iam["val_labels"]
    test_imgs, test_y = iam["test_canvases"], iam["test_labels"]

    # 2. Load Wild Handwriting (IBM Handwriting + IMGUR5K phone photos)
    wild_npz = ROOT / "data" / "wild_handwriting_clean.npz"
    if wild_npz.exists():
        wd = np.load(wild_npz)
        wild_imgs, wild_y = wd["images"], wd["labels"]
        wild_txt = json.loads((ROOT / "data" / "wild_handwriting_texts.json").read_text())
    else:
        wild_imgs = np.zeros((0, WORD_HEIGHT, WORD_WIDTH), dtype=np.uint8)
        wild_y = np.zeros((0,), dtype=np.int32)
        wild_txt = []

    # 3. Load Kaggle CC0 + Bentham archival + Med Rx
    kag = np.load(ROOT / "data" / "kaggle_handwriting_clean.npz")
    kag_txt = json.loads((ROOT / "data" / "kaggle_handwriting_texts.json").read_text())
    extra_imgs_list = [kag["canvases"]]
    extra_y_list = [kag["labels"]]
    extra_txt = list(kag_txt)
    arc_npz = ROOT / "data" / "archival_handwriting_clean.npz"
    if arc_npz.exists():
        arc = np.load(arc_npz)
        arc_txt = json.loads((ROOT / "data" / "archival_handwriting_texts.json").read_text())
        extra_imgs_list.append(arc["canvases"])
        extra_y_list.append(arc["labels"])
        extra_txt.extend(arc_txt)
    extra_imgs = np.concatenate(extra_imgs_list, axis=0)
    extra_y = np.concatenate(extra_y_list, axis=0)

    # 4. Load EMNIST ByClass real human letters (train/test strictly split)
    emn = np.load(ROOT / "data" / "emnist_byclass_letters.npz")
    tr_synth = RealHandwritingWordSynthesizer(emn["train_images"], emn["train_labels"])
    te_synth = RealHandwritingWordSynthesizer(emn["test_images"], emn["test_labels"])

    # Evaluation loaders (identical to v2 & v3 for exact apples-to-apples comparison!)
    rng_ev = np.random.default_rng(777)
    all2048_imgs = np.stack([te_synth.render_word(w, rng_ev, strong_aug=False) for w in words], axis=0)
    all2048_y = np.arange(WORD_CLASSES, dtype=np.int32)

    val_dim_imgs = val_imgs.copy()
    val_dim_imgs[:, 2:-2, 2:-2] = np.clip(val_dim_imgs[:, 2:-2, 2:-2].astype(np.float32) * 0.52, 0, 255).astype(np.uint8)

    val_iam_loader = DataLoader(EvalCanvasDataset(val_imgs, val_y), batch_size=256, shuffle=False)
    val_dim_loader = DataLoader(EvalCanvasDataset(val_dim_imgs, val_y), batch_size=256, shuffle=False)
    test_iam_loader = DataLoader(EvalCanvasDataset(test_imgs, test_y), batch_size=256, shuffle=False)
    val_all_loader = DataLoader(EvalCanvasDataset(all2048_imgs, all2048_y), batch_size=256, shuffle=False)

    # 5. Load 3-model ensemble teacher
    teacher = EnsembleWordTeacher(device)
    t_t1, t_t5, t_nll, _, _ = evaluate_word_model(teacher, val_iam_loader, device)
    td_t1, _, _, _, _ = evaluate_word_model(teacher, val_dim_loader, device)
    print(f"3-Model Ensemble Teacher | IAM_val={t_t1*100:.2f}% (t5={t_t5*100:.2f}%, nll={t_nll:.3f}) | IAM_dim={td_t1*100:.2f}%", flush=True)

    # 6. Build SeqWordNet (d_model=128, emb_dim=64 -> ~836 KB INT8 WITH GP!)
    core = SeqWordNet(words, d_model=128, emb_dim=64, n_layers=2, dropout=0.12).to(device)
    wrapper = SeqWordNetWithAuxCTC(core).to(device)
    print(f"SeqWordNet params: {sum(p.numel() for p in core.parameters()):,}", flush=True)

    # Phase 1: Base Multi-Corpus Training (26 epochs)
    print("\n--- Phase 1: Base 6-Corpus Sequence + 8-Slot + CTC + Ensemble KD Training ---", flush=True)
    base_ds = SixCorpusSeqDataset(
        words, iam_tr_imgs, iam_tr_y, iam_tr_txt,
        wild_imgs, wild_y, wild_txt,
        extra_imgs, extra_y, extra_txt,
        tr_synth, hard_neighbors,
        num_samples=56000, ratios=(0.28, 0.24, 0.14, 0.34), strong_aug=False, seed=42,
    )
    base_loader = DataLoader(base_ds, batch_size=192, shuffle=True, num_workers=0, collate_fn=collate_seq)
    base_sd, ema_sd = train_seq_phase(
        wrapper, teacher, base_loader, val_iam_loader, val_dim_loader, val_all_loader,
        device, epochs=26, lr=2.5e-3, warmup_epochs=2,
        slot_weight=1.6, ctc_weight=0.35, kd_weight=0.32, ert_weight=0.15, use_ema=True,
    )
    torch.save({"state_dict": base_sd, "ema_state_dict": ema_sd}, RUNS_V4 / "seq_word_phase1.pt")

    # Phase 2: Weight-Space Model Soup — 3 diverse 5-epoch refinement branches
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("base", base_sd), ("ema", ema_sd)]
    branches = [
        ("soup_real_heavy", dict(ratios=(0.36, 0.28, 0.14, 0.22), strong_aug=False, lr=4.5e-4, slot_w=1.8, kd_w=0.25, ert_w=0.15, seed=101)),
        ("soup_dim_robust", dict(ratios=(0.30, 0.26, 0.16, 0.28), strong_aug=True,  lr=4.5e-4, slot_w=1.6, kd_w=0.28, ert_w=0.18, seed=202)),
        ("soup_hard_ert",   dict(ratios=(0.30, 0.24, 0.14, 0.32), strong_aug=False, lr=3.5e-4, slot_w=1.8, kd_w=0.22, ert_w=0.35, seed=303)),
    ]
    for bname, cfg in branches:
        print(f"\n--- Phase 2: Weight-Space Soup Branch '{bname}' ---", flush=True)
        core.load_state_dict(base_sd)
        b_ds = SixCorpusSeqDataset(
            words, iam_tr_imgs, iam_tr_y, iam_tr_txt,
            wild_imgs, wild_y, wild_txt,
            extra_imgs, extra_y, extra_txt,
            tr_synth, hard_neighbors,
            num_samples=40000, ratios=cfg["ratios"], strong_aug=cfg["strong_aug"], seed=cfg["seed"],
        )
        b_loader = DataLoader(b_ds, batch_size=192, shuffle=True, num_workers=0, collate_fn=collate_seq)
        b_sd, _ = train_seq_phase(
            wrapper, teacher, b_loader, val_iam_loader, val_dim_loader, val_all_loader,
            device, epochs=5, lr=cfg["lr"], warmup_epochs=1,
            slot_weight=cfg["slot_w"], ctc_weight=0.30, kd_weight=cfg["kd_w"], ert_weight=cfg["ert_w"], use_ema=False,
        )
        candidates.append((bname, b_sd))

    # Phase 3: Greedy Weight-Space Model Soup
    print("\n--- Phase 3: Greedy Weight-Space Model Soup ---", flush=True)
    bn_loader = DataLoader(base_ds, batch_size=256, shuffle=True, num_workers=0, collate_fn=collate_seq)

    def refresh_bn(m: nn.Module, max_batches: int = 45):
        m.train()
        orig = []
        for mod in m.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                orig.append((mod, mod.momentum))
                mod.reset_running_stats()
                mod.momentum = None
        with torch.no_grad():
            for bi, (bx, _, _) in enumerate(bn_loader):
                if bi >= max_batches:
                    break
                m(bx.to(device, non_blocking=True))
        for mod, mom in orig:
            mod.momentum = mom
        m.eval()

    scored = []
    for name, sd in candidates:
        core.load_state_dict(sd)
        refresh_bn(core, max_batches=45)
        v1, _, vn, vsp, _, _ = eval_seq_model(core, val_iam_loader, device)
        d1, _, dn, _, _, _ = eval_seq_model(core, val_dim_loader, device)
        a1, _, an, _, _, _ = eval_seq_model(core, val_all_loader, device)
        comb = 0.45 * vn + 0.35 * dn + 0.20 * an
        print(f"  candidate {name:16s}: IAM_val={v1*100:.2f}% (sp={vsp*100:.2f}%) | IAM_dim={d1*100:.2f}% | all2048={a1*100:.2f}% | comb={comb:.4f}", flush=True)
        scored.append((comb, name, copy.deepcopy(core.state_dict())))

    scored.sort(key=lambda x: x[0])
    chosen = [scored[0][2]]
    chosen_names = [scored[0][1]]
    best_comb = scored[0][0]
    for comb, name, sd in scored[1:]:
        core.load_state_dict(average_state_dicts(chosen + [sd]))
        refresh_bn(core, max_batches=55)
        v1, _, vn, _, _, _ = eval_seq_model(core, val_iam_loader, device)
        d1, _, dn, _, _, _ = eval_seq_model(core, val_dim_loader, device)
        a1, _, an, _, _, _ = eval_seq_model(core, val_all_loader, device)
        c2 = 0.45 * vn + 0.35 * dn + 0.20 * an
        print(f"  + trying {name:16s} -> IAM_val={v1*100:.2f}% | IAM_dim={d1*100:.2f}% | all2048={a1*100:.2f}% | comb={c2:.4f}", flush=True)
        if c2 < best_comb:
            chosen.append(sd)
            chosen_names.append(name)
            best_comb = c2

    core.load_state_dict(average_state_dicts(chosen))
    refresh_bn(core, max_batches=70)

    # Phase 4: Temperature + Last-Layer Laplace GP calibration & ONNX export
    val_t1, val_t5, _, val_sp, val_logits, val_targets = eval_seq_model(core, val_iam_loader, device)
    dim_t1, dim_t5, _, _, _, _ = eval_seq_model(core, val_dim_loader, device)
    test_t1, test_t5, _, test_sp, test_logits, test_targets = eval_seq_model(core, test_iam_loader, device)
    all_t1, all_t5, _, _, _, _ = eval_seq_model(core, val_all_loader, device)
    temp = fit_temperature(val_logits, val_targets)

    @torch.no_grad()
    def collect_feats_logits(loader, max_batches=None):
        core.eval()
        fs, ls = [], []
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            bx = batch[0].to(device)
            fh, fl = core.forward_features_and_logits(bx)
            fs.append(fh.cpu().numpy())
            ls.append(fl.cpu().numpy())
        return np.concatenate(fs, axis=0), np.concatenate(ls, axis=0)

    tr_feats, tr_logits = collect_feats_logits(bn_loader, max_batches=100)
    val_feats, _ = collect_feats_logits(val_iam_loader)
    feat_mean, gp_L, gp_T, gp_gamma, gp_diag = fit_laplace_gp(
        tr_feats, tr_logits, val_feats, val_logits, val_targets
    )
    print("SeqWordNet v4 Laplace GP diagnostics:", json.dumps(gp_diag, indent=2), flush=True)
    gp_wrapper = LastLayerGPWrapper(core, feat_mean, gp_L, gp_T, gp_gamma)

    sc = test_logits / temp
    sc -= sc.max(axis=1, keepdims=True)
    test_nll_cal = float(np.mean(np.log(np.exp(sc).sum(axis=1)) - sc[np.arange(len(test_targets)), test_targets]))
    print(
        f"\n=== SeqWordNet v4 FINAL ({chosen_names}) | T={temp:.3f}, GP_T={gp_T:.3f}, gamma={gp_gamma:.4f} ===\n"
        f"  IAM_val  ({len(val_targets)}): top1={val_t1*100:.2f}% (spell={val_sp*100:.2f}%), top5={val_t5*100:.2f}%\n"
        f"  IAM_dim  ({len(val_targets)}): top1={dim_t1*100:.2f}%, top5={dim_t5*100:.2f}%\n"
        f"  IAM_test ({len(test_targets)}): top1={test_t1*100:.2f}% (spell={test_sp*100:.2f}%), top5={test_t5*100:.2f}%, cal_nll={test_nll_cal:.4f}\n"
        f"  all2048  (2048): top1={all_t1*100:.2f}%, top5={all_t5*100:.2f}%",
        flush=True,
    )

    torch.save(
        {"state_dict": core.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS_V4 / "seq_word_v4.pt",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper, torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH), "word",
        RUNS_V4 / "word-seq-gp-fp32.onnx", RUNS_V4 / "word-seq-gp-int8.onnx",
    )
    for tag, sha in [("fp32", gp_export["fp32_sha256"]), ("int8", gp_export["int8_sha256"])]:
        (RUNS_V4 / f"word-seq-gp-{tag}.calibration").write_text(
            f"temperature={gp_T:.4f}\nmin_prob=0.3\nmin_margin=0.8\n"
            f"model_sha256={sha}\ncanon_rule=stretch-fill-v2\nprior=flat\n"
            f"decision_temperature=1.25\ncheck_below=0.98\n"
        )
    metrics = {
        "gp_export": gp_export, "gp_diag": gp_diag,
        "temperature": temp, "soup_members": chosen_names,
        "iam_val_top1": val_t1, "iam_val_top5": val_t5, "iam_val_spell_top1": val_sp,
        "iam_dim_top1": dim_t1, "iam_dim_top5": dim_t5,
        "iam_test_top1": test_t1, "iam_test_top5": test_t5, "iam_test_spell_top1": test_sp,
        "iam_test_cal_nll": test_nll_cal,
        "all2048_top1": all_t1, "all2048_top5": all_t5,
    }
    (RUNS_V4 / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Exported SeqWordNet v4 + GP:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
