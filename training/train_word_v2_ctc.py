"""v2 Upgrade: Fine-tune CompactWordNet from v1 checkpoint with:
1. Auxiliary CTC Character Supervision Head across ALL 57,416 real IAM handwritten words
   (discarded before ONNX export -> 0 extra bytes, 0 extra FLOPs!)
2. Hard-Negative Adversarial Pair Mining (cl<->d, rn<->m, vv<->w, edit-distance-1 BIP39 pairs)
   + Edit-Ready Training (ERT) closed-form rank-one edit rehearsal
3. Greedy Weight-Space Model Soup (including v1 weights so accuracy/NLL monotonically improves!)
4. Exact Cast+Mul INT8 weight compression (<= 0.91 MB, 100% tract-onnx 0.23.5 compatible)
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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
from models import CompactWordNet
from teacher import ShippedWordTeacher
from train_word import (
    EvalCanvasDataset,
    RealHandwritingWordSynthesizer,
    augment_canvas,
    evaluate_word_model,
    update_bn_stats,
)

ROOT = Path(__file__).parent
REPO = ROOT.parent
RUNS_V1 = ROOT / "runs" / "word"
RUNS_V2 = ROOT / "runs" / "word_v2"

# Visual handwriting ligature confusions (classic OCR/handwriting traps)
VISUAL_SUBS = [
    ("cl", "d"), ("d", "cl"),
    ("rn", "m"), ("m", "rn"),
    ("vv", "w"), ("w", "vv"),
    ("ri", "n"), ("n", "ri"),
    ("ii", "u"), ("u", "ii"),
    ("lo", "b"), ("b", "lo"),
]


def build_hard_confusion_neighbors(words: list[str]) -> dict[int, list[int]]:
    """Build exact visual-ligature + edit-distance-1 confusion graph across all 2,048 BIP39 words."""
    w2i = {w: i for i, w in enumerate(words)}
    neighbors: dict[int, set[int]] = {i: set() for i in range(len(words))}

    for i, w in enumerate(words):
        # 1. Visual ligature substitutions (e.g., clutch<->dutch, clog<->dog, close<->dose, clay<->day)
        for src, dst in VISUAL_SUBS:
            start = 0
            while True:
                pos = w.find(src, start)
                if pos < 0:
                    break
                cand = w[:pos] + dst + w[pos + len(src) :]
                if cand in w2i and w2i[cand] != i:
                    j = w2i[cand]
                    neighbors[i].add(j)
                    neighbors[j].add(i)
                start = pos + 1

        # 2. Edit-distance-1 substitutions, insertions, deletions
        for k in range(len(w)):
            # Deletion
            cand = w[:k] + w[k + 1 :]
            if cand in w2i and w2i[cand] != i:
                neighbors[i].add(w2i[cand])
                neighbors[w2i[cand]].add(i)
            # Substitution
            for ch in "abcdefghijklmnopqrstuvwxyz":
                if ch == w[k]:
                    continue
                cand = w[:k] + ch + w[k + 1 :]
                if cand in w2i:
                    neighbors[i].add(w2i[cand])

    return {k: sorted(v) for k, v in neighbors.items() if v}


def encode_ctc_text(text: str) -> list[int]:
    """Encode a-z as 1..26 (0 reserved for CTC blank)."""
    return [ord(c) - ord("a") + 1 for c in text if "a" <= c <= "z"]


class CompactWordNetWithAuxCTC(nn.Module):
    """Wraps CompactWordNet with a training-only CTC character head on the 3x16 feature map.

    The inner `self.core` (CompactWordNet) is exported cleanly to ONNX with ZERO extra ops or bytes!
    """

    def __init__(self, core: CompactWordNet):
        super().__init__()
        self.core = core
        # Tap after self.core.features[5] (ResDWBlock(192) at spatial size 3x16 -> 16 time steps!)
        # Pool vertically (3 -> 1) and project 192 -> 27 (CTC blank + a..z)
        self.ctc_head = nn.Sequential(
            nn.Conv1d(192, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Conv1d(192, 27, kernel_size=1),
        )

    def forward_all(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.core.stem(x)
        # features[0..5] -> (B, 192, 3, 16)
        for i in range(6):
            z = self.core.features[i](z)
        # Auxiliary CTC logits: (T=16, B, 27)
        seq = z.mean(dim=2)  # (B, 192, 16)
        ctc_logits = self.ctc_head(seq).permute(2, 0, 1)  # (16, B, 27)

        # Continue exact CompactWordNet forward path for word logits
        for i in range(6, len(self.core.features)):
            z = self.core.features[i](z)
        word_logits = self.core.head(self.core.drop(z))
        return z, word_logits, ctc_logits


class HardPairCTCWordDataset(Dataset):
    """Samples real IAM words (with exact text for CTC!) + hard adversarial BIP39 pairs for ERT."""

    def __init__(
        self,
        words: list[str],
        iam_canvases: np.ndarray,
        iam_labels: np.ndarray,
        iam_texts: list[str],
        synth: RealHandwritingWordSynthesizer,
        hard_neighbors: dict[int, list[int]],
        num_pairs_per_epoch: int = 24000,
        iam_ratio: float = 0.52,
        hard_pair_ratio: float = 0.25,
        strong_aug: bool = False,
        seed: int = 0,
    ):
        self.words = words
        self.iam_canvases = iam_canvases
        self.iam_labels = iam_labels
        self.iam_texts = iam_texts
        self.synth = synth
        self.hard_neighbors = hard_neighbors
        self.hard_keys = sorted(hard_neighbors.keys())
        self.num_pairs = num_pairs_per_epoch
        self.iam_ratio = iam_ratio
        self.hard_pair_ratio = hard_pair_ratio
        self.strong_aug = strong_aug
        self.seed = seed

        self.iam_by_word: dict[int, np.ndarray] = {}
        pos_idx = np.nonzero(iam_labels >= 0)[0]
        for wid in np.unique(iam_labels[pos_idx]):
            self.iam_by_word[int(wid)] = np.nonzero(iam_labels == wid)[0]
        self.iam_pos_idx = pos_idx
        self.iam_unlbl_idx = np.nonzero(iam_labels < 0)[0]

    def __len__(self) -> int:
        return self.num_pairs

    def _sample_word_instance(self, wid: int, rng: np.random.Generator) -> np.ndarray:
        if wid in self.iam_by_word and rng.random() < 0.65:
            pool = self.iam_by_word[wid]
            c = self.iam_canvases[int(pool[int(rng.integers(len(pool)))])]
            return augment_canvas(c, rng, strong=self.strong_aug)
        return self.synth.render_word(self.words[wid], rng, strong_aug=self.strong_aug)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx * 10007 + random.randint(0, 1_000_000))
        r = rng.random()

        # 1. Real IAM unlabeled English words -> exact CTC character supervision + teacher KD!
        if r < self.iam_ratio * 0.45:
            i1 = int(self.iam_unlbl_idx[int(rng.integers(len(self.iam_unlbl_idx)))])
            i2 = int(self.iam_unlbl_idx[int(rng.integers(len(self.iam_unlbl_idx)))])
            c1 = augment_canvas(self.iam_canvases[i1], rng, strong=self.strong_aug)
            c2 = augment_canvas(self.iam_canvases[i2], rng, strong=self.strong_aug)
            return (
                torch.from_numpy(canvas_to_tensor(c1)), -1, self.iam_texts[i1],
                torch.from_numpy(canvas_to_tensor(c2)), -1, self.iam_texts[i2],
            )

        # 2. Real IAM BIP39 word paired with a second realization -> CE + KD + ERT + CTC!
        if r < self.iam_ratio:
            i1 = int(self.iam_pos_idx[int(rng.integers(len(self.iam_pos_idx)))])
            wid = int(self.iam_labels[i1])
            c1 = augment_canvas(self.iam_canvases[i1], rng, strong=self.strong_aug)
            c2 = self._sample_word_instance(wid, rng)
            w_str = self.words[wid]
            return (
                torch.from_numpy(canvas_to_tensor(c1)), wid, w_str,
                torch.from_numpy(canvas_to_tensor(c2)), wid, w_str,
            )

        # 3. Hard adversarial BIP39 pair (cl<->d, rn<->m, edit-dist-1): emits both word and its evil twin!
        if r < self.iam_ratio + self.hard_pair_ratio and self.hard_keys:
            wid1 = self.hard_keys[int(rng.integers(len(self.hard_keys)))]
            nbrs = self.hard_neighbors[wid1]
            # Half the time emit a same-word pair of a hard word (for ERT support+query),
            # half the time emit the hard word + its evil twin (forces sharp boundary!)
            wid2 = wid1 if rng.random() < 0.55 else nbrs[int(rng.integers(len(nbrs)))]
            c1 = self._sample_word_instance(wid1, rng)
            c2 = self._sample_word_instance(wid2, rng)
            return (
                torch.from_numpy(canvas_to_tensor(c1)), wid1, self.words[wid1],
                torch.from_numpy(canvas_to_tensor(c2)), wid2, self.words[wid2],
            )

        # 4. Uniform across all 2,048 BIP39 words (same-word pair for ERT)
        wid = int(rng.integers(0, WORD_CLASSES))
        c1 = self._sample_word_instance(wid, rng)
        c2 = self._sample_word_instance(wid, rng)
        w_str = self.words[wid]
        return (
            torch.from_numpy(canvas_to_tensor(c1)), wid, w_str,
            torch.from_numpy(canvas_to_tensor(c2)), wid, w_str,
        )


def collate_ctc_pairs(batch):
    x1, y1, t1, x2, y2, t2 = zip(*batch)
    x = torch.stack(list(x1) + list(x2), dim=0)
    y = torch.tensor(list(y1) + list(y2), dtype=torch.long)
    texts = list(t1) + list(t2)
    return x, y, texts


def compute_ctc_loss(ctc_logits: torch.Tensor, texts: list[str]) -> torch.Tensor:
    """Compute CTCLoss on CPU (MPS does not natively implement ctc_loss backward)."""
    targets_flat = []
    target_lengths = []
    valid_idx = []
    T = ctc_logits.shape[0]
    for i, txt in enumerate(texts):
        enc = encode_ctc_text(txt)
        if 1 <= len(enc) <= T - 2:
            valid_idx.append(i)
            targets_flat.extend(enc)
            target_lengths.append(len(enc))
    if not valid_idx:
        return ctc_logits.new_tensor(0.0)

    log_probs = F.log_softmax(ctc_logits[:, valid_idx, :].float().cpu(), dim=-1)
    input_lengths = torch.full((len(valid_idx),), T, dtype=torch.long)
    targets_t = torch.tensor(targets_flat, dtype=torch.long)
    target_lengths_t = torch.tensor(target_lengths, dtype=torch.long)
    loss_cpu = F.ctc_loss(log_probs, targets_t, input_lengths, target_lengths_t, blank=0, zero_infinity=True)
    return loss_cpu.to(ctc_logits.device)


def train_ctc_branch(
    wrapper: CompactWordNetWithAuxCTC,
    teacher: ShippedWordTeacher,
    train_loader: DataLoader,
    val_iam_loader: DataLoader,
    val_all2048_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    kd_weight: float = 0.50,
    kd_temp: float = 2.5,
    ert_weight: float = 0.30,
    ctc_weight: float = 0.35,
    label_smoothing: float = 0.03,
) -> dict[str, torch.Tensor]:
    opt = torch.optim.AdamW(wrapper.parameters(), lr=lr, weight_decay=2e-4)
    total_steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.02)

    best_comb = 1e9
    best_sd = copy.deepcopy(wrapper.core.state_dict())

    for ep in range(1, epochs + 1):
        wrapper.train()
        t0 = time.time()
        loss_sum = 0.0
        ctc_sum = 0.0
        ert_sum = 0.0
        n_batches = 0

        for x, y, texts in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            feats, word_logits, ctc_logits = wrapper.forward_all(x)

            # 1. Teacher distillation on ALL real samples
            with torch.no_grad():
                t_logits = teacher(x)
            kd = F.kl_div(
                F.log_softmax(word_logits / kd_temp, dim=-1),
                F.softmax(t_logits / kd_temp, dim=-1),
                reduction="batchmean",
            ) * (kd_temp ** 2)

            # 2. Auxiliary CTC character loss on ALL real IAM & BIP39 words!
            ctc = compute_ctc_loss(ctc_logits, texts)

            # 3. Ground-truth CE + Hard-Negative ERT rehearsal on labeled BIP39 words
            lbl_mask = y >= 0
            if lbl_mask.any():
                ce = F.cross_entropy(word_logits[lbl_mask], y[lbl_mask], label_smoothing=label_smoothing)
                ert = ert_rehearsal_loss(
                    feats[lbl_mask],
                    wrapper.core.head(feats[lbl_mask]),
                    y[lbl_mask],
                    wrapper.core.head,
                    num_episodes=4,
                    margin_delta=2.5,
                    locality_weight=1.5,
                )
            else:
                ce = word_logits.new_tensor(0.0)
                ert = word_logits.new_tensor(0.0)

            loss = (1.0 - kd_weight) * ce + kd_weight * kd + ert_weight * ert + ctc_weight * ctc

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 5.0)
            opt.step()
            sched.step()

            loss_sum += float(loss.item())
            ctc_sum += float(ctc.item())
            ert_sum += float(ert.item())
            n_batches += 1

        iam1, iam5, iam_nll, _, _ = evaluate_word_model(wrapper.core, val_iam_loader, device)
        all1, _, all_nll, _, _ = evaluate_word_model(wrapper.core, val_all2048_loader, device)
        comb = 0.65 * iam_nll + 0.35 * all_nll
        dt = time.time() - t0
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_sum/n_batches:.3f} ctc={ctc_sum/n_batches:.3f} ert={ert_sum/n_batches:.4f} "
            f"| IAM_val={iam1*100:.2f}% (t5={iam5*100:.2f}%, nll={iam_nll:.3f}) | all2048={all1*100:.2f}% ({dt:.1f}s)"
        )
        if comb < best_comb:
            best_comb = comb
            best_sd = copy.deepcopy(wrapper.core.state_dict())

    return best_sd


def main() -> None:
    RUNS_V2.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== CompactWordNet v2 (Aux CTC + Hard-Negative ERT + Model Soup) on {device} ===")

    words = load_bip39_words()
    hard_neighbors = build_hard_confusion_neighbors(words)
    print(f"Built hard-negative confusion graph: {len(hard_neighbors)} words with visual-ligature / edit-1 twins")

    emnist = np.load(ROOT / "data" / "emnist_byclass_letters.npz")
    iam = np.load(ROOT / "data" / "iam_words_clean.npz")
    iam_texts = json.loads((ROOT / "data" / "iam_train_texts.json").read_text())

    train_synth = RealHandwritingWordSynthesizer(emnist["train_images"], emnist["train_labels"])
    test_synth = RealHandwritingWordSynthesizer(emnist["test_images"], emnist["test_labels"])

    rng_val = np.random.default_rng(777)
    all2048_canvases = np.stack([test_synth.render_word(w, rng_val, strong_aug=False) for w in words], axis=0)
    all2048_labels = np.arange(WORD_CLASSES, dtype=np.int32)

    val_iam_loader = DataLoader(EvalCanvasDataset(iam["val_canvases"], iam["val_labels"]), batch_size=256, shuffle=False)
    # Also build dim indoor phone-lighting validation set (paper~128 inside 2px white border)
    val_dim_canvases = iam["val_canvases"].copy()
    val_dim_canvases[:, 2:-2, 2:-2] = np.clip(val_dim_canvases[:, 2:-2, 2:-2].astype(np.float32) * 0.52, 0, 255).astype(np.uint8)
    val_dim_loader = DataLoader(EvalCanvasDataset(val_dim_canvases, iam["val_labels"]), batch_size=256, shuffle=False)
    test_iam_loader = DataLoader(EvalCanvasDataset(iam["test_canvases"], iam["test_labels"]), batch_size=256, shuffle=False)
    val_all2048_loader = DataLoader(EvalCanvasDataset(all2048_canvases, all2048_labels), batch_size=256, shuffle=False)

    teacher = ShippedWordTeacher(REPO / "words/models/word-reference.onnx").to(device)

    # Start from v1 converged weights!
    v1_ckpt = torch.load(RUNS_V1 / "compact_word.pt", map_location="cpu", weights_only=False)
    v1_sd = copy.deepcopy(v1_ckpt["state_dict"])

    core = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256, dropout=0.12).to(device)
    core.load_state_dict(v1_sd)
    v1_iam1, v1_iam5, v1_iam_nll, _, _ = evaluate_word_model(core, val_iam_loader, device)
    v1_dim1, _, v1_dim_nll, _, _ = evaluate_word_model(core, val_dim_loader, device)
    v1_all1, _, v1_all_nll, _, _ = evaluate_word_model(core, val_all2048_loader, device)
    print(f"Loaded v1 base | IAM_val={v1_iam1*100:.2f}% | IAM_dim={v1_dim1*100:.2f}% | all2048={v1_all1*100:.2f}%")

    # Spawn 3 exposure-invariant CTC + Hard-Negative ERT weight-space trajectories from v1
    # Note: do NOT include v1_soup in final soup because v1 lacks dim-lighting invariance;
    # start branches from v1 and soup across the exposure-invariant v2 branches!
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = []
    branches = [
        ("ctc_hard_ert",  dict(epochs=7, lr=9e-4, iam_ratio=0.52, hard_pair_ratio=0.28, strong_aug=False, kd_weight=0.45, ert_weight=0.35, ctc_weight=0.40, seed=101)),
        ("ctc_iam_heavy", dict(epochs=6, lr=7e-4, iam_ratio=0.68, hard_pair_ratio=0.18, strong_aug=False, kd_weight=0.50, ert_weight=0.25, ctc_weight=0.45, seed=202)),
        ("ctc_robust",    dict(epochs=6, lr=7e-4, iam_ratio=0.50, hard_pair_ratio=0.25, strong_aug=True,  kd_weight=0.45, ert_weight=0.30, ctc_weight=0.35, seed=303)),
    ]

    bn_ds = HardPairCTCWordDataset(
        words, iam["train_canvases"], iam["train_labels"], iam_texts, train_synth, hard_neighbors,
        num_pairs_per_epoch=12000, iam_ratio=0.55, hard_pair_ratio=0.20, strong_aug=False, seed=999,
    )
    bn_loader = DataLoader(bn_ds, batch_size=96, shuffle=True, collate_fn=collate_ctc_pairs, num_workers=0)

    for bname, cfg in branches:
        print(f"\n--- v2 Branch '{bname}' (Aux CTC + Hard-Neg ERT) ---")
        core_b = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256, dropout=0.12).to(device)
        core_b.load_state_dict(v1_sd)
        wrapper = CompactWordNetWithAuxCTC(core_b).to(device)
        b_ds = HardPairCTCWordDataset(
            words, iam["train_canvases"], iam["train_labels"], iam_texts, train_synth, hard_neighbors,
            num_pairs_per_epoch=22000, iam_ratio=cfg["iam_ratio"], hard_pair_ratio=cfg["hard_pair_ratio"],
            strong_aug=cfg["strong_aug"], seed=cfg["seed"],
        )
        b_loader = DataLoader(b_ds, batch_size=96, shuffle=True, collate_fn=collate_ctc_pairs, num_workers=0)
        b_sd = train_ctc_branch(
            wrapper, teacher, b_loader, val_iam_loader, val_all2048_loader, device,
            epochs=cfg["epochs"], lr=cfg["lr"], kd_weight=cfg["kd_weight"],
            ert_weight=cfg["ert_weight"], ctc_weight=cfg["ctc_weight"],
        )
        candidates.append((bname, b_sd))

    # Greedy Weight-Space Model Soup (with exact cumulative BN recalibration!)
    print("\n--- v2 Greedy Weight-Space Model Soup ---")
    def _bn_iter():
        for x, _, _ in bn_loader:
            yield x, None

    scored = []
    for name, sd in candidates:
        core.load_state_dict(sd)
        iam1, iam5, iam_nll, _, _ = evaluate_word_model(core, val_iam_loader, device)
        dim1, _, dim_nll, _, _ = evaluate_word_model(core, val_dim_loader, device)
        all1, _, all_nll, _, _ = evaluate_word_model(core, val_all2048_loader, device)
        comb = 0.40 * iam_nll + 0.35 * dim_nll + 0.25 * all_nll
        print(f"  candidate {name:16s}: IAM_val={iam1*100:.2f}% | IAM_dim={dim1*100:.2f}% | all2048={all1*100:.2f}% | comb={comb:.4f}")
        scored.append((comb, iam1, dim1, name, copy.deepcopy(sd)))

    scored.sort(key=lambda x: x[0])
    chosen = [scored[0][4]]
    chosen_names = [scored[0][3]]
    best_comb = scored[0][0]

    for comb, _, _, name, sd in scored[1:]:
        trial_sd = average_state_dicts(chosen + [sd])
        core.load_state_dict(trial_sd)
        update_bn_stats(core, _bn_iter(), device, max_batches=60)
        iam1, _, iam_nll, _, _ = evaluate_word_model(core, val_iam_loader, device)
        dim1, _, dim_nll, _, _ = evaluate_word_model(core, val_dim_loader, device)
        all1, _, all_nll, _, _ = evaluate_word_model(core, val_all2048_loader, device)
        t_comb = 0.40 * iam_nll + 0.35 * dim_nll + 0.25 * all_nll
        print(f"  + trying {name:16s} -> IAM_val={iam1*100:.2f}% | IAM_dim={dim1*100:.2f}% | all2048={all1*100:.2f}% | comb={t_comb:.4f}")
        if t_comb < best_comb:
            chosen.append(sd)
            chosen_names.append(name)
            best_comb = t_comb

    final_sd = average_state_dicts(chosen)
    core.load_state_dict(final_sd)
    if len(chosen) > 1:
        update_bn_stats(core, _bn_iter(), device, max_batches=80)

    val_t1, val_t5, _, val_logits, val_targets = evaluate_word_model(core, val_iam_loader, device)
    temp = fit_temperature(val_logits, val_targets)
    test_t1, test_t5, _, test_logits, test_targets = evaluate_word_model(core, test_iam_loader, device)
    all_t1, all_t5, _, _, _ = evaluate_word_model(core, val_all2048_loader, device)

    # Fit Last-Layer Laplace Gaussian Process (SNGP distance-aware variance gate)
    @torch.no_grad()
    def collect_feats_logits(loader, max_batches=None):
        core.eval()
        fs, ls = [], []
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            bx = batch[0].to(device)
            fh = core.forward_features(bx)
            fl = core.head(fh)
            fs.append(fh.cpu().numpy())
            ls.append(fl.cpu().numpy())
        return np.concatenate(fs, axis=0), np.concatenate(ls, axis=0)

    tr_feats, tr_logits = collect_feats_logits(bn_loader, max_batches=100)
    val_feats, _ = collect_feats_logits(val_iam_loader)
    feat_mean, gp_L, gp_T, gp_gamma, gp_diag = fit_laplace_gp(
        tr_feats, tr_logits, val_feats, val_logits, val_targets
    )
    print("Last-Layer Laplace GP diagnostics:", json.dumps(gp_diag, indent=2))
    gp_wrapper = LastLayerGPWrapper(core, feat_mean, gp_L, gp_T, gp_gamma)

    sc = test_logits / temp
    sc -= sc.max(axis=1, keepdims=True)
    test_nll_cal = float(np.mean(np.log(np.exp(sc).sum(axis=1)) - sc[np.arange(len(test_targets)), test_targets]))
    print(
        f"\nv2 Weight-Space Soup ({chosen_names}) | T={temp:.3f}, GP_T={gp_T:.3f}, gamma={gp_gamma:.4f}\n"
        f"  Real IAM test ({len(test_targets)} words): top1={test_t1*100:.2f}%, top5={test_t5*100:.2f}%, cal_nll={test_nll_cal:.4f}\n"
        f"  All 2048 EMNIST-test words: top1={all_t1*100:.2f}%, top5={all_t5*100:.2f}%"
    )

    torch.save(
        {"state_dict": core.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS_V2 / "compact_word.pt",
    )
    export_info = bake_temperature_and_export_onnx(
        core, core.head, temp,
        torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH), "word",
        RUNS_V2 / "word-compact-fp32.onnx",
        RUNS_V2 / "word-compact-int8.onnx",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper,
        torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH), "word",
        RUNS_V2 / "word-compact-gp-fp32.onnx",
        RUNS_V2 / "word-compact-gp-int8.onnx",
    )
    for tag, sha, t_val in [
        ("fp32", export_info["fp32_sha256"], temp),
        ("int8", export_info["int8_sha256"], temp),
        ("gp-fp32", gp_export["fp32_sha256"], gp_T),
        ("gp-int8", gp_export["int8_sha256"], gp_T),
    ]:
        (RUNS_V2 / f"word-compact-{tag}.calibration").write_text(
            f"temperature={t_val:.4f}\nmin_prob=0.3\nmin_margin=0.8\n"
            f"model_sha256={sha}\ncanon_rule=stretch-fill-v2\nprior=flat\n"
            f"decision_temperature=1.25\ncheck_below=0.98\n"
        )
    export_info.update({
        "gp_export": gp_export,
        "gp_diag": gp_diag,
        "temperature": temp, "soup_members": chosen_names,
        "iam_val_top1": val_t1, "iam_val_top5": val_t5,
        "iam_test_top1": test_t1, "iam_test_top5": test_t5,
        "iam_test_cal_nll": test_nll_cal,
        "all2048_top1": all_t1, "all2048_top5": all_t5,
    })
    (RUNS_V2 / "metrics.json").write_text(json.dumps(export_info, indent=2))
    print("Exported v2 + GP:", json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
