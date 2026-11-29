"""Verify Edit-Ready Training (ERT) via surgical Weight-Space Programming (WSP) edits.

Picks real misclassified IAM test words (that also have other held-out instances of the same
BIP39 word in IAM test), applies a closed-form rank-one edit via wsp_edit.surgical_rank1_edit,
and measures:
  1. Target fix: misclassified word flips to correct with high probability
  2. Edit generalization: accuracy on OTHER unseen real IAM test instances of the same word
  3. Collateral damage: accuracy delta & mean KL drift across ALL ~4,320 unrelated IAM test words!
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import WORD_CLASSES, canvas_to_tensor, load_bip39_words
from models import CompactWordNet
from wsp_edit import surgical_rank1_edit

ROOT = Path(__file__).parent


@torch.no_grad()
def run_all(model: CompactWordNet, x_all: torch.Tensor) -> torch.Tensor:
    outs = []
    for i in range(0, len(x_all), 256):
        outs.append(model(x_all[i : i + 256]))
    return torch.cat(outs, dim=0)


def main() -> None:
    ckpt_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "word_v2" / "compact_word.pt"
    words = load_bip39_words()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    iam = np.load(ROOT / "data" / "iam_words_clean.npz")
    te_c, te_y = iam["test_canvases"], iam["test_labels"]
    x_all = torch.from_numpy(np.stack([canvas_to_tensor(c) for c in te_c], axis=0))
    y_all = torch.from_numpy(te_y.astype(np.int64))

    logits_before = run_all(model, x_all)
    preds_before = logits_before.argmax(dim=1)
    probs_before = F.softmax(logits_before, dim=-1)
    base_acc = float((preds_before == y_all).float().mean().item())
    print(f"Checkpoint: {ckpt_path}")
    print(f"Baseline IAM test ({len(y_all)} real words): top1={base_acc*100:.2f}%\n")

    # Find 5 diverse misclassified real IAM test words that also have >=3 other instances in IAM test
    wrong_idx = torch.nonzero(preds_before != y_all, as_tuple=False).squeeze(-1).tolist()
    chosen_cases = []
    seen_classes = set()
    for idx in wrong_idx:
        c = int(y_all[idx].item())
        if c in seen_classes:
            continue
        same_c = torch.nonzero(y_all == c, as_tuple=False).squeeze(-1)
        if len(same_c) >= 4:
            chosen_cases.append((idx, c, int(preds_before[idx].item()), same_c))
            seen_classes.add(c)
        if len(chosen_cases) >= 5:
            break

    print("=== SURGICAL RANK-1 WSP EDIT BENCHMARK (5 real misclassified IAM words) ===")
    for idx, c_true, c_wrong, same_c in chosen_cases:
        m_edit = copy.deepcopy(model)
        t0 = time.perf_counter()
        stats = surgical_rank1_edit(m_edit, x_all[idx : idx + 1], target_class=c_true, competitor_class=c_wrong, margin_delta=2.0)
        edit_ms = (time.perf_counter() - t0) * 1000.0

        logits_after = run_all(m_edit, x_all)
        preds_after = logits_after.argmax(dim=1)
        probs_after = F.softmax(logits_after, dim=-1)

        # Unrelated words (everything except c_true and c_wrong)
        unrel = (y_all != c_true) & (y_all != c_wrong)
        acc_unrel_before = float((preds_before[unrel] == y_all[unrel]).float().mean().item())
        acc_unrel_after = float((preds_after[unrel] == y_all[unrel]).float().mean().item())
        flips_unrel = int((preds_before[unrel] != preds_after[unrel]).sum().item())
        kl_unrel = float(
            F.kl_div(
                F.log_softmax(logits_after[unrel], dim=-1),
                probs_before[unrel],
                reduction="batchmean",
            ).item()
        )

        # Other unseen instances of the edited target word
        other_same = same_c[same_c != idx]
        same_before = float((preds_before[other_same] == c_true).float().mean().item())
        same_after = float((preds_after[other_same] == c_true).float().mean().item())

        print(
            f"  '{words[c_true]}' (was '{words[c_wrong]}') | edit={edit_ms:.1f}ms, alpha={stats['alpha']:.3f} | "
            f"target p: {stats['prob_target_before']:.3f}->{stats['prob_target_after']:.3f} | "
            f"same-word gen ({len(other_same)}): {same_before*100:.1f}%->{same_after*100:.1f}% | "
            f"unrelated ({int(unrel.sum())}): {(acc_unrel_after - acc_unrel_before)*100:+.3f}% ({flips_unrel} flips, KL={kl_unrel:.6f})"
        )


if __name__ == "__main__":
    main()
