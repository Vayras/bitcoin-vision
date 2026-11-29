"""Train ultra-compact CompactCellNetV3 (~118 KB INT8 WITH GP, ~0.58 ms/cell on CPU)
for Penlock GF(29) share strips using real EMNIST handwriting + ensemble teacher distillation
(original 1.50 MB shipped teacher + CompactCellNet v2) + ERT + Greedy Model Soup + Laplace GP."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from common import (
    CELL_CLASSES,
    CELL_SIZE,
    LastLayerGPWrapper,
    ModelEMA,
    average_state_dicts,
    bake_temperature_and_export_onnx,
    ert_rehearsal_loss,
    export_gp_model_onnx,
    fit_laplace_gp,
    fit_temperature,
)
from models import CompactCellNet, CompactCellNetV3
from teacher import ShippedCellTeacher
from train_cell import (
    RealPenlockCellDataset,
    discover_fonts,
    evaluate_model,
    update_bn_stats,
)

RUNS = ROOT / "runs" / "cell_v3"


class EnsembleCellTeacher(nn.Module):
    """Combines original 1.50 MB shipped cell teacher + our CompactCellNet v2 teacher."""

    def __init__(self, shipped_onnx: Path, v2_pt: Path):
        super().__init__()
        self.t_ship = ShippedCellTeacher(shipped_onnx)
        self.t_v2 = CompactCellNet(num_classes=CELL_CLASSES, dropout=0.0)
        ck = torch.load(v2_pt, map_location="cpu", weights_only=False)
        self.t_v2.load_state_dict(ck["state_dict"])
        self.t_v2_temp = float(ck.get("temperature", 1.0))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.45 * self.t_ship(x) + 0.55 * (self.t_v2(x) / self.t_v2_temp)


def train_phase(
    model: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    kd_weight: float = 0.45,
    ert_weight: float = 0.25,
    label_smoothing: float = 0.03,
    use_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader), eta_min=lr * 0.03)
    ema = ModelEMA(model, decay=0.996) if use_ema else None
    best_nll = float("inf")
    best_sd = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        ert_sum = 0.0
        n_batches = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x)

            h = model.forward_features(x)
            logits = model.head(model.drop(h))
            ce = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
            T = 2.0
            kd = F.kl_div(
                F.log_softmax(logits / T, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            ert = ert_rehearsal_loss(h, model.head(h), y, model.head, num_episodes=3, margin_delta=2.0, locality_weight=1.5)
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
        print(
            f"  ep {ep:02d}/{epochs} | loss={loss_sum/n_batches:.4f} ert={ert_sum/n_batches:.4f} "
            f"| val_acc={val_acc*100:.2f}% val_nll={val_nll:.4f} ({time.time()-t0:.1f}s)"
        )
        if val_nll < best_nll:
            best_nll = val_nll
            best_sd = copy.deepcopy(model.state_dict())

    ema_sd = copy.deepcopy(ema.ema.state_dict()) if ema is not None else best_sd
    return best_sd, ema_sd


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training CompactCellNetV3 (~118 KB w/ GP) on {device} ===")

    d = np.load(ROOT / "data" / "emnist_byclass_letters.npz")
    tr_imgs, tr_lbls = d["train_images"], d["train_labels"]
    te_imgs, te_lbls = d["test_images"], d["test_labels"]
    fonts = discover_fonts()

    val_mask = np.arange(len(te_lbls)) % 2 == 0
    cal_mask = ~val_mask
    val_ds = RealPenlockCellDataset(te_imgs[val_mask], te_lbls[val_mask], fonts, samples_per_epoch=29 * 250, eval_mode=True, seed=101)
    cal_ds = RealPenlockCellDataset(te_imgs[cal_mask], te_lbls[cal_mask], fonts, samples_per_epoch=29 * 250, eval_mode=True, seed=202)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    cal_loader = DataLoader(cal_ds, batch_size=256, shuffle=False, num_workers=0)

    teacher = EnsembleCellTeacher(
        ROOT / "data" / "shipped-cell-reference.onnx",
        ROOT / "runs" / "cell" / "compact_cell.pt",
    ).to(device)
    t_acc, t_nll, _, _ = evaluate_model(teacher, val_loader, device)
    print(f"Ensemble cell teacher on val: acc={t_acc*100:.2f}%, nll={t_nll:.4f}")

    base_train_ds = RealPenlockCellDataset(tr_imgs, tr_lbls, fonts, samples_per_epoch=48000, strong_aug=False, seed=1)
    base_loader = DataLoader(base_train_ds, batch_size=192, shuffle=True, num_workers=0)

    model = CompactCellNetV3(num_classes=CELL_CLASSES, dropout=0.10).to(device)
    print(f"CompactCellNetV3 params: {sum(p.numel() for p in model.parameters()):,}")

    print("\n--- Phase 1: Base ERT + Ensemble Distillation ---")
    base_sd, ema_sd = train_phase(
        model, teacher, base_loader, val_loader, device,
        epochs=16, lr=3.0e-3, kd_weight=0.50, ert_weight=0.25, label_smoothing=0.02,
    )

    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("base", base_sd), ("ema", ema_sd)]
    branch_configs = [
        ("soup_strong_aug", dict(strong_aug=True, epochs=4, lr=6e-4, kd_weight=0.45, ert_weight=0.30, label_smoothing=0.02, seed=11)),
        ("soup_high_ert",   dict(strong_aug=False, epochs=4, lr=5e-4, kd_weight=0.40, ert_weight=0.50, label_smoothing=0.02, seed=22)),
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

    model.load_state_dict(average_state_dicts(chosen))
    update_bn_stats(model, base_loader, device, max_batches=80)
    print(f"Selected Cell v3 Soup ({chosen_names}): val_acc={best_soup_acc*100:.2f}%, val_nll={best_soup_nll:.4f}")

    cal_acc, cal_nll_raw, cal_logits, cal_targets = evaluate_model(model, cal_loader, device)
    temp = fit_temperature(cal_logits, cal_targets)
    sc = cal_logits / temp
    sc -= sc.max(axis=1, keepdims=True)
    cal_nll_post = float(np.mean(np.log(np.exp(sc).sum(axis=1)) - sc[np.arange(len(cal_targets)), cal_targets]))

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
    print("Cell v3 Laplace GP:", json.dumps(gp_diag, indent=2))
    gp_wrapper = LastLayerGPWrapper(model, feat_mean, gp_L, gp_T, gp_gamma)

    torch.save(
        {"state_dict": model.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS / "compact_cell_v3.pt",
    )
    export_info = bake_temperature_and_export_onnx(
        model, model.head, temp, torch.zeros(1, 1, CELL_SIZE, CELL_SIZE), "cell",
        RUNS / "cell-compact-fp32.onnx", RUNS / "cell-compact-int8.onnx",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper, torch.zeros(1, 1, CELL_SIZE, CELL_SIZE), "cell",
        RUNS / "cell-compact-gp-fp32.onnx", RUNS / "cell-compact-gp-int8.onnx",
    )
    export_info.update({
        "gp_export": gp_export, "gp_diag": gp_diag,
        "temperature": temp, "soup_members": chosen_names,
        "val_acc": best_soup_acc, "val_nll": best_soup_nll,
        "cal_acc": cal_acc, "cal_nll": cal_nll_post,
        "teacher_val_acc": t_acc, "teacher_val_nll": t_nll,
    })
    (RUNS / "metrics.json").write_text(json.dumps(export_info, indent=2))
    print("Exported Cell v3:", json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
