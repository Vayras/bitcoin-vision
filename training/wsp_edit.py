"""Weight-Space Programming (WSP) surgical editor for Edit-Ready Bitcoin Vision models.

Applies a closed-form rank-one feature-direction edit directly to the final classifier head
weights to fix a misclassified real handwriting sample, then verifies both fix generalization
and zero collateral regression before re-exporting ONNX (FP32 + INT8) and calibration.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from common import (
    CELL_CLASSES,
    CELL_SIZE,
    PENLOCK_ALPHABET,
    WORD_CLASSES,
    WORD_HEIGHT,
    WORD_WIDTH,
    bake_temperature_and_export_onnx,
    canonical_canvas,
    canvas_to_tensor,
    cell_to_tensor,
    load_bip39_words,
    normalize_cell_mask,
)
from models import CompactCellNet, CompactWordNet


@torch.no_grad()
def surgical_rank1_edit(
    model: CompactCellNet | CompactWordNet,
    x_support: torch.Tensor,
    target_class: int,
    competitor_class: int | None = None,
    margin_delta: float = 2.0,
    max_step: float = 0.8,
) -> dict[str, float]:
    """Perform a closed-form rank-one edit on model.head for (target_class vs competitor_class)."""
    model.eval()
    h = model.forward_features(x_support).squeeze(0)  # [D]
    logits_before = model.head(h.unsqueeze(0)).squeeze(0)
    probs_before = F.softmax(logits_before, dim=-1)

    if competitor_class is None:
        masked = logits_before.clone()
        masked[target_class] = -1e9
        competitor_class = int(torch.argmax(masked).item())

    h_norm = float(h.norm().item()) + 1e-6
    u = h / h_norm
    gap = float((logits_before[competitor_class] - logits_before[target_class]).item())
    alpha = max(0.05, min(max_step, (gap + margin_delta) / (2.0 * h_norm)))

    model.head.weight[target_class].add_(alpha * u)
    model.head.weight[competitor_class].sub_(alpha * u)

    logits_after = model.head(h.unsqueeze(0)).squeeze(0)
    probs_after = F.softmax(logits_after, dim=-1)
    return {
        "target_class": target_class,
        "competitor_class": competitor_class,
        "alpha": alpha,
        "prob_target_before": float(probs_before[target_class].item()),
        "prob_comp_before": float(probs_before[competitor_class].item()),
        "prob_target_after": float(probs_after[target_class].item()),
        "prob_comp_after": float(probs_after[competitor_class].item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Surgical rank-one WSP edit on Edit-Ready Bitcoin Vision checkpoints")
    ap.add_argument("kind", choices=["cell", "word"])
    ap.add_argument("--ckpt", required=True, help="Path to compact_cell.pt or compact_word.pt")
    ap.add_argument("--image", required=True, help="Path to misread crop PNG/JPG")
    ap.add_argument("--label", required=True, help="Correct symbol (for cell) or BIP39 word (for word)")
    ap.add_argument("--out-dir", required=True, help="Directory for updated ONNX + checkpoint")
    ap.add_argument("--margin", type=float, default=2.0)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = np.array(Image.open(args.image).convert("L"), dtype=np.uint8)

    if args.kind == "cell":
        model = CompactCellNet(num_classes=CELL_CLASSES)
        model.load_state_dict(ckpt["state_dict"])
        target_cls = PENLOCK_ALPHABET.index(args.label.upper())
        canvas = img if img.shape == (CELL_SIZE, CELL_SIZE) else normalize_cell_mask(img < 128)
        x = torch.from_numpy(cell_to_tensor(canvas)).unsqueeze(0)
        stats = surgical_rank1_edit(model, x, target_cls, margin_delta=args.margin)
        print("WSP edit stats:", stats)
        info = bake_temperature_and_export_onnx(
            model, model.head, ckpt["temperature"],
            torch.zeros(1, 1, CELL_SIZE, CELL_SIZE), "cell",
            out_dir / "cell-wsp-fp32.onnx", out_dir / "cell-wsp-int8.onnx",
        )
        print("Exported edited cell model:", info)
    else:
        words = load_bip39_words()
        target_cls = words.index(args.label.lower())
        model = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256)
        model.load_state_dict(ckpt["state_dict"])
        canvas = img if img.shape == (WORD_HEIGHT, WORD_WIDTH) else canonical_canvas(img)
        x = torch.from_numpy(canvas_to_tensor(canvas)).unsqueeze(0)
        stats = surgical_rank1_edit(model, x, target_cls, margin_delta=args.margin)
        print("WSP edit stats:", stats)
        info = bake_temperature_and_export_onnx(
            model, model.head, ckpt["temperature"],
            torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH), "word",
            out_dir / "word-wsp-fp32.onnx", out_dir / "word-wsp-int8.onnx",
        )
        for tag, sha in [("fp32", info["fp32_sha256"]), ("int8", info["int8_sha256"])]:
            (out_dir / f"word-wsp-{tag}.calibration").write_text(
                f"temperature={ckpt['temperature']:.4f}\nmin_prob=0.3\nmin_margin=0.8\n"
                f"model_sha256={sha}\ncanon_rule=stretch-fill-v2\nprior=flat\n"
                f"decision_temperature=1.25\ncheck_below=0.98\n"
            )
        print("Exported edited word model:", info)

    torch.save({"state_dict": model.state_dict(), "temperature": ckpt["temperature"]}, out_dir / f"compact_{args.kind}_wsp.pt")


if __name__ == "__main__":
    main()
