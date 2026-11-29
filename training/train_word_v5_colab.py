"""Colab T4 Iterative Teacher-Student + Hard-Mining Loop for SeqWordNet v5 (850 KB INT8 WITH GP):
  1. Ensures all 6 real handwriting corpora are cached on Colab VM (IAM + IBM + IMGUR5K + Kaggle CC0 + Bentham/Med + EMNIST)
  2. Round 1: Trains a high-capacity SeqWordNet-XL Teacher (d_model=192, 4 Conformer layers, emb_dim=128)
     with pure ground-truth 8-slot CE + T=32 CTC + BIP39 CE (no weak teacher ceiling!)
  3. Round 2: Distills our 850 KB SeqWordNet v5 (warm-started from v4's 93.77% checkpoint) from
     the XL Teacher + 3-branch Greedy Weight-Space Model Soup
  4. Round 3 (automatic loop): Mines the hardest real training words where Round 2 has highest loss
     and runs a targeted hard-mining + high-ERT soup pass anchored with Round 2, keeping only strict wins!
  5. Fits Last-Layer Laplace GP and exports 850 KB drop-in INT8 ONNX + calibration!
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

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
    canvas_to_tensor,
    ert_rehearsal_loss,
    export_gp_model_onnx,
    fit_laplace_gp,
    fit_temperature,
    load_bip39_words,
)
from models import SeqWordNet
from train_word import EvalCanvasDataset, RealHandwritingWordSynthesizer
from train_word_v2_ctc import build_hard_confusion_neighbors
from train_word_v4_seq import (
    SeqWordNetWithAuxCTC,
    SixCorpusSeqDataset,
    augment_seq_canvas,
    collate_seq,
    encode_ctc_targets,
    encode_slot_targets,
    eval_seq_model,
)

DATA = ROOT / "data"
RUNS_V4 = ROOT / "runs" / "word_v4_seq"
RUNS_V5 = ROOT / "runs" / "word_v5_seq"


def ensure_all_word_datasets() -> None:
    """Download & canonicalize all 6 real handwriting corpora on Colab's fast cloud link if missing."""
    steps = [
        (DATA / "iam_words_clean.npz", ROOT / "prepare_iam_words_clean.py"),
        (DATA / "kaggle_handwriting_clean.npz", ROOT / "prepare_kaggle_handwriting.py"),
        (DATA / "archival_handwriting_clean.npz", ROOT / "prepare_archival_handwriting.py"),
        (DATA / "wild_handwriting_clean.npz", ROOT / "prepare_wild_handwriting.py"),
    ]
    env = dict(os.environ)
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    for target, script in steps:
        if target.exists():
            print(f"Found cached {target.name}", flush=True)
            continue
        print(f"Preparing {target.name} via {script.name}...", flush=True)
        subprocess.run([sys.executable, "-u", str(script)], check=True, env=env)


class HardMinedDataset(Dataset):
    """Wraps SixCorpusSeqDataset and mixes in 25% hard-mined real IAM/Wild crops."""

    def __init__(
        self,
        base_ds: SixCorpusSeqDataset,
        hard_imgs: np.ndarray,
        hard_y: np.ndarray,
        hard_txt: list[str],
        hard_ratio: float = 0.25,
        strong_aug: bool = False,
        seed: int = 777,
    ):
        self.base_ds = base_ds
        self.hard_imgs = hard_imgs
        self.hard_y = hard_y
        self.hard_txt = hard_txt
        self.hard_ratio = hard_ratio
        self.strong_aug = strong_aug
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx * 10007 + random.randint(0, 1_000_000))
        if len(self.hard_y) > 0 and rng.random() < self.hard_ratio:
            i = int(rng.integers(len(self.hard_y)))
            c = augment_seq_canvas(self.hard_imgs[i], rng, strong=self.strong_aug)
            return torch.from_numpy(canvas_to_tensor(c)), int(self.hard_y[i]), self.hard_txt[i]
        return self.base_ds[idx]


def refresh_bn(m: nn.Module, loader: DataLoader, device: torch.device, max_batches: int = 50) -> None:
    m.train()
    orig = []
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            orig.append((mod, mod.momentum))
            mod.reset_running_stats()
            mod.momentum = None
    with torch.no_grad():
        for bi, (bx, _, _) in enumerate(loader):
            if bi >= max_batches:
                break
            m(bx.to(device, non_blocking=True))
    for mod, mom in orig:
        mod.momentum = mom
    m.eval()


def train_seq_cuda(
    wrapper: SeqWordNetWithAuxCTC,
    teacher: nn.Module | None,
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
    kd_weight: float = 0.40,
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
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = ModelEMA(wrapper.core, decay=0.998) if use_ema else None
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_score = float("inf")
    best_sd = copy.deepcopy(wrapper.core.state_dict())

    for ep in range(1, epochs + 1):
        t0 = time.time()
        wrapper.train()
        loss_s = slot_s = ctc_s = 0.0
        nb = 0
        for bx, by, txts in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            t_logits = None
            t_char_logits = None
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    t_logits, t_char_logits, _, _ = teacher.forward_all(bx)
                    t_logits = t_logits.float()
                    t_char_logits = t_char_logits.float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                word_logits, char_logits, ctc_logits, h = wrapper(bx)

            # Compute losses in FP32 for numerical stability
            wl_f = word_logits.float()
            cl_f = char_logits.float()
            h_f = h.float()

            slot_tgt, slot_mask = encode_slot_targets(txts, n_slots=8)
            if slot_mask.any():
                sm = slot_mask.to(device)
                st = slot_tgt[slot_mask].to(device)
                l_slot = F.cross_entropy(cl_f[sm].reshape(-1, 27), st.reshape(-1), label_smoothing=0.03)
                if t_char_logits is not None:
                    Tc = 2.0
                    kd_slot = F.kl_div(
                        F.log_softmax(cl_f[sm] / Tc, dim=-1),
                        F.softmax(t_char_logits[sm] / Tc, dim=-1),
                        reduction="batchmean",
                    ) * (Tc * Tc) / 8.0
                    l_slot = 0.70 * l_slot + 0.30 * kd_slot
            else:
                l_slot = wl_f.new_zeros(())

            ctc_tgt, ctc_lens = encode_ctc_targets(txts)
            ctc_logp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1).cpu()
            in_lens = torch.full((bx.shape[0],), ctc_logp.shape[0], dtype=torch.long)
            l_ctc = F.ctc_loss(ctc_logp, ctc_tgt, in_lens, ctc_lens, blank=0, zero_infinity=True).to(device)

            bip = by >= 0
            if bip.any():
                wl_b = wl_f[bip]
                yb = by[bip]
                ce_word = F.cross_entropy(wl_b, yb, label_smoothing=0.04)
                if t_logits is not None:
                    Tw = 2.0
                    kd_word = F.kl_div(
                        F.log_softmax(wl_b / Tw, dim=-1),
                        F.softmax(t_logits[bip] / Tw, dim=-1),
                        reduction="batchmean",
                    ) * (Tw * Tw)
                    l_bip = (1.0 - kd_weight) * ce_word + kd_weight * kd_word
                else:
                    l_bip = ce_word
                res_b = wrapper.core.head(h_f[bip])
                ce_res = F.cross_entropy(res_b, yb, label_smoothing=0.05)
                l_ert = ert_rehearsal_loss(h_f[bip], res_b, yb, wrapper.core.head, num_episodes=2, margin_delta=2.0, locality_weight=1.5)
                l_bip = l_bip + 0.15 * ce_res
            else:
                l_bip = wl_f.new_zeros(())
                l_ert = wl_f.new_zeros(())

            nbip = ~bip
            if t_logits is not None and nbip.any():
                Tu = 2.5
                kd_u = F.kl_div(
                    F.log_softmax(wl_f[nbip] / Tu, dim=-1),
                    F.softmax(t_logits[nbip] / Tu, dim=-1),
                    reduction="batchmean",
                ) * (Tu * Tu)
            else:
                kd_u = wl_f.new_zeros(())

            loss = l_bip + slot_weight * l_slot + ctc_weight * l_ctc + 0.08 * kd_u + ert_weight * l_ert

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 3.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(wrapper.core)

            loss_s += float(loss.item())
            slot_s += float(l_slot.item())
            ctc_s += float(l_ctc.item())
            nb += 1

        v1, v5, vn, vsp, _, _ = eval_seq_model(wrapper.core, val_iam_loader, device)
        d1, _, dn, _, _, _ = eval_seq_model(wrapper.core, val_dim_loader, device)
        a1, _, an, _, _, _ = eval_seq_model(wrapper.core, val_all_loader, device)
        comb = 0.45 * vn + 0.35 * dn + 0.20 * an
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_s/nb:.3f} slot={slot_s/nb:.3f} ctc={ctc_s/nb:.3f} "
            f"| IAM_val={v1*100:.2f}% (sp={vsp*100:.2f}%, t5={v5*100:.2f}%, nll={vn:.3f}) "
            f"| IAM_dim={d1*100:.2f}% | all2048={a1*100:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if comb < best_score:
            best_score = comb
            best_sd = copy.deepcopy(wrapper.core.state_dict())

    ema_sd = copy.deepcopy(ema.ema.state_dict()) if ema is not None else best_sd
    return best_sd, ema_sd


@torch.no_grad()
def mine_hard_real_words(
    core: SeqWordNet,
    imgs: np.ndarray,
    labels: np.ndarray,
    texts: list[str],
    device: torch.device,
    top_frac: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Score all real BIP39 training crops and return the hardest top_frac by CE loss."""
    pos_idx = np.nonzero(labels >= 0)[0]
    core.eval()
    losses = np.zeros(len(pos_idx), dtype=np.float32)
    bs = 256
    for s in range(0, len(pos_idx), bs):
        sl = pos_idx[s : s + bs]
        xs = torch.from_numpy(np.stack([canvas_to_tensor(imgs[i]) for i in sl], axis=0)).to(device)
        ys = torch.tensor(labels[sl], dtype=torch.long, device=device)
        wl = core(xs)
        losses[s : s + len(sl)] = F.cross_entropy(wl, ys, reduction="none").cpu().numpy()
    k = max(1000, int(len(pos_idx) * top_frac))
    hard_rel = np.argpartition(-losses, k)[:k]
    hard_idx = pos_idx[hard_rel]
    print(f"Mined {len(hard_idx)} hard real BIP39 training words (mean loss={losses[hard_rel].mean():.3f} vs overall {losses.mean():.3f})", flush=True)
    return imgs[hard_idx], labels[hard_idx], [texts[int(i)] for i in hard_idx]


def main() -> None:
    RUNS_V5.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Colab SeqWordNet v5 Iterative XL-Teacher + Student + Hard-Mining on {device} ===", flush=True)

    ensure_all_word_datasets()
    words = load_bip39_words()
    hard_neighbors = build_hard_confusion_neighbors(words)

    iam = np.load(DATA / "iam_words_clean.npz")
    iam_tr_imgs, iam_tr_y = iam["train_canvases"], iam["train_labels"]
    iam_tr_txt = json.loads((DATA / "iam_train_texts.json").read_text())
    val_imgs, val_y = iam["val_canvases"], iam["val_labels"]
    test_imgs, test_y = iam["test_canvases"], iam["test_labels"]

    wd = np.load(DATA / "wild_handwriting_clean.npz")
    wild_imgs, wild_y = wd["images"], wd["labels"]
    wild_txt = json.loads((DATA / "wild_handwriting_texts.json").read_text())

    kag = np.load(DATA / "kaggle_handwriting_clean.npz")
    kag_txt = json.loads((DATA / "kaggle_handwriting_texts.json").read_text())
    arc = np.load(DATA / "archival_handwriting_clean.npz")
    arc_txt = json.loads((DATA / "archival_handwriting_texts.json").read_text())
    extra_imgs = np.concatenate([kag["canvases"], arc["canvases"]], axis=0)
    extra_y = np.concatenate([kag["labels"], arc["labels"]], axis=0)
    extra_txt = kag_txt + arc_txt

    emn = np.load(DATA / "emnist_byclass_letters.npz")
    tr_synth = RealHandwritingWordSynthesizer(emn["train_images"], emn["train_labels"])
    te_synth = RealHandwritingWordSynthesizer(emn["test_images"], emn["test_labels"])

    rng_ev = np.random.default_rng(777)
    all2048_imgs = np.stack([te_synth.render_word(w, rng_ev, strong_aug=False) for w in words], axis=0)
    all2048_y = np.arange(WORD_CLASSES, dtype=np.int32)
    val_dim_imgs = val_imgs.copy()
    val_dim_imgs[:, 2:-2, 2:-2] = np.clip(val_dim_imgs[:, 2:-2, 2:-2].astype(np.float32) * 0.52, 0, 255).astype(np.uint8)

    val_iam_loader = DataLoader(EvalCanvasDataset(val_imgs, val_y), batch_size=256, shuffle=False, num_workers=2)
    val_dim_loader = DataLoader(EvalCanvasDataset(val_dim_imgs, val_y), batch_size=256, shuffle=False, num_workers=2)
    test_iam_loader = DataLoader(EvalCanvasDataset(test_imgs, test_y), batch_size=256, shuffle=False, num_workers=2)
    val_all_loader = DataLoader(EvalCanvasDataset(all2048_imgs, all2048_y), batch_size=256, shuffle=False, num_workers=2)

    base_ds = SixCorpusSeqDataset(
        words, iam_tr_imgs, iam_tr_y, iam_tr_txt,
        wild_imgs, wild_y, wild_txt,
        extra_imgs, extra_y, extra_txt,
        tr_synth, hard_neighbors,
        num_samples=48000, ratios=(0.28, 0.26, 0.14, 0.32), strong_aug=False, seed=42,
    )
    base_loader = DataLoader(base_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_seq)

    # =========================================================================
    # ROUND 1: Train High-Capacity SeqWordNet-XL Teacher (no weak teacher ceiling!)
    # =========================================================================
    xl_ckpt_path = RUNS_V5 / "teacher_xl.pt"
    teacher_xl = SeqWordNet(words, d_model=192, emb_dim=128, n_layers=4, dropout=0.14).to(device)
    print(f"\n=== ROUND 1: SeqWordNet-XL Teacher ({sum(p.numel() for p in teacher_xl.parameters()):,} params) ===", flush=True)
    if xl_ckpt_path.exists():
        teacher_xl.load_state_dict(torch.load(xl_ckpt_path, map_location="cpu", weights_only=False)["state_dict"])
    else:
        xl_wrap = SeqWordNetWithAuxCTC(teacher_xl).to(device)
        xl_best, xl_ema = train_seq_cuda(
            xl_wrap, None, base_loader, val_iam_loader, val_dim_loader, val_all_loader,
            device, epochs=28, lr=2.2e-3, warmup_epochs=2, slot_weight=1.7, ctc_weight=0.35, kd_weight=0.0, ert_weight=0.10, use_ema=True,
        )
        # Soup best + ema for even stronger XL teacher
        teacher_xl.load_state_dict(average_state_dicts([xl_best, xl_ema]))
        refresh_bn(teacher_xl, base_loader, device, max_batches=50)
        torch.save({"state_dict": teacher_xl.state_dict()}, xl_ckpt_path)

    teacher_xl.eval()
    for p in teacher_xl.parameters():
        p.requires_grad_(False)
    xt1, xt5, xnll, xsp, _, _ = eval_seq_model(teacher_xl, val_iam_loader, device)
    xd1, _, _, _, _, _ = eval_seq_model(teacher_xl, val_dim_loader, device)
    xte1, xte5, _, _, _, _ = eval_seq_model(teacher_xl, test_iam_loader, device)
    print(f"SeqWordNet-XL Teacher | IAM_val={xt1*100:.2f}% (nll={xnll:.3f}) | IAM_dim={xd1*100:.2f}% | IAM_test={xte1*100:.2f}% (t5={xte5*100:.2f}%)", flush=True)

    # =========================================================================
    # ROUND 2: Distill 850 KB SeqWordNet v5 from XL Teacher (warm-start from v4!)
    # =========================================================================
    print("\n=== ROUND 2: Distilling 850 KB SeqWordNet v5 from XL Teacher ===", flush=True)
    v4_sd = copy.deepcopy(torch.load(RUNS_V4 / "seq_word_v4.pt", map_location="cpu", weights_only=False)["state_dict"])
    core = SeqWordNet(words, d_model=128, emb_dim=64, n_layers=2, dropout=0.12).to(device)
    core.load_state_dict(v4_sd)
    v4_v1, _, v4_vn, _, _, _ = eval_seq_model(core, val_iam_loader, device)
    v4_te1, _, _, _, _, _ = eval_seq_model(core, test_iam_loader, device)
    print(f"Loaded v4 anchor | IAM_val={v4_v1*100:.2f}% (nll={v4_vn:.3f}) | IAM_test={v4_te1*100:.2f}%", flush=True)

    wrap = SeqWordNetWithAuxCTC(core).to(device)
    r2_best, r2_ema = train_seq_cuda(
        wrap, teacher_xl, base_loader, val_iam_loader, val_dim_loader, val_all_loader,
        device, epochs=18, lr=8.0e-4, warmup_epochs=2, slot_weight=1.7, ctc_weight=0.35, kd_weight=0.45, ert_weight=0.15, use_ema=True,
    )

    # =========================================================================
    # ROUND 3: Hard-Example Mining + Diverse Model Soup Branches
    # =========================================================================
    print("\n=== ROUND 3: Hard-Example Mining + Weight-Space Model Soup ===", flush=True)
    core.load_state_dict(r2_best)
    all_real_imgs = np.concatenate([iam_tr_imgs, wild_imgs], axis=0)
    all_real_y = np.concatenate([iam_tr_y, wild_y], axis=0)
    all_real_txt = list(iam_tr_txt) + list(wild_txt)
    hard_imgs, hard_y, hard_txt = mine_hard_real_words(core, all_real_imgs, all_real_y, all_real_txt, device, top_frac=0.22)

    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("v4_anchor", v4_sd), ("r2_best", r2_best), ("r2_ema", r2_ema)]
    branches = [
        ("v5_hard_mined", dict(hard_ratio=0.30, strong_aug=False, lr=3.5e-4, kd_w=0.45, ert_w=0.20, seed=501)),
        ("v5_dim_robust", dict(hard_ratio=0.20, strong_aug=True,  lr=3.5e-4, kd_w=0.45, ert_w=0.18, seed=602)),
        ("v5_high_ert",   dict(hard_ratio=0.25, strong_aug=False, lr=3.0e-4, kd_w=0.40, ert_w=0.35, seed=703)),
    ]
    for bname, cfg in branches:
        print(f"\n--- Round 3 Soup Branch '{bname}' ---", flush=True)
        core.load_state_dict(r2_best)
        b_base = SixCorpusSeqDataset(
            words, iam_tr_imgs, iam_tr_y, iam_tr_txt,
            wild_imgs, wild_y, wild_txt,
            extra_imgs, extra_y, extra_txt,
            tr_synth, hard_neighbors,
            num_samples=48000, ratios=(0.32, 0.28, 0.14, 0.26), strong_aug=cfg["strong_aug"], seed=cfg["seed"],
        )
        b_ds = HardMinedDataset(b_base, hard_imgs, hard_y, hard_txt, hard_ratio=cfg["hard_ratio"], strong_aug=cfg["strong_aug"], seed=cfg["seed"])
        b_loader = DataLoader(b_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_seq)
        b_sd, _ = train_seq_cuda(
            wrap, teacher_xl, b_loader, val_iam_loader, val_dim_loader, val_all_loader,
            device, epochs=6, lr=cfg["lr"], warmup_epochs=1, slot_weight=1.8, ctc_weight=0.30, kd_weight=cfg["kd_w"], ert_weight=cfg["ert_w"], use_ema=False,
        )
        candidates.append((bname, b_sd))

    # Greedy Weight-Space Model Soup
    print("\n--- Phase 4: Greedy Weight-Space Model Soup ---", flush=True)
    scored = []
    for name, sd in candidates:
        core.load_state_dict(sd)
        refresh_bn(core, base_loader, device, max_batches=50)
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
        refresh_bn(core, base_loader, device, max_batches=60)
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
    refresh_bn(core, base_loader, device, max_batches=75)

    # Final Evaluation + Laplace GP + Export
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

    tr_feats, tr_logits = collect_feats_logits(base_loader, max_batches=100)
    val_feats, _ = collect_feats_logits(val_iam_loader)
    feat_mean, gp_L, gp_T, gp_gamma, gp_diag = fit_laplace_gp(tr_feats, tr_logits, val_feats, val_logits, val_targets)
    gp_wrapper = LastLayerGPWrapper(core, feat_mean, gp_L, gp_T, gp_gamma)

    sc = test_logits / temp
    sc -= sc.max(axis=1, keepdims=True)
    test_nll_cal = float(np.mean(np.log(np.exp(sc).sum(axis=1)) - sc[np.arange(len(test_targets)), test_targets]))
    print(
        f"\n=== SeqWordNet v5 FINAL ({chosen_names}) | T={temp:.3f}, GP_T={gp_T:.3f}, gamma={gp_gamma:.4f} ===\n"
        f"  IAM_val  ({len(val_targets)}): top1={val_t1*100:.2f}% (spell={val_sp*100:.2f}%), top5={val_t5*100:.2f}%\n"
        f"  IAM_dim  ({len(val_targets)}): top1={dim_t1*100:.2f}%, top5={dim_t5*100:.2f}%\n"
        f"  IAM_test ({len(test_targets)}): top1={test_t1*100:.2f}% (spell={test_sp*100:.2f}%), top5={test_t5*100:.2f}%, cal_nll={test_nll_cal:.4f}\n"
        f"  all2048  (2048): top1={all_t1*100:.2f}%, top5={all_t5*100:.2f}%",
        flush=True,
    )

    torch.save(
        {"state_dict": core.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS_V5 / "seq_word_v5.pt",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper, torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH), "word",
        RUNS_V5 / "word-seq-gp-fp32.onnx", RUNS_V5 / "word-seq-gp-int8.onnx",
    )
    for tag, sha in [("fp32", gp_export["fp32_sha256"]), ("int8", gp_export["int8_sha256"])]:
        (RUNS_V5 / f"word-seq-gp-{tag}.calibration").write_text(
            f"temperature={gp_T:.4f}\nmin_prob=0.3\nmin_margin=0.8\n"
            f"model_sha256={sha}\ncanon_rule=stretch-fill-v2\nprior=flat\n"
            f"decision_temperature=1.25\ncheck_below=0.98\n"
        )
    metrics = {
        "gp_export": gp_export, "gp_diag": gp_diag, "soup_members": chosen_names,
        "teacher_xl_iam_val": xt1, "teacher_xl_iam_test": xte1,
        "iam_val_top1": val_t1, "iam_val_top5": val_t5, "iam_val_spell_top1": val_sp,
        "iam_dim_top1": dim_t1, "iam_dim_top5": dim_t5,
        "iam_test_top1": test_t1, "iam_test_top5": test_t5, "iam_test_spell_top1": test_sp,
        "iam_test_cal_nll": test_nll_cal,
        "all2048_top1": all_t1, "all2048_top5": all_t5,
    }
    (RUNS_V5 / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Exported SeqWordNet v5 + GP:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
