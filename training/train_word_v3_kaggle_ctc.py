"""v3 Upgrade: Fine-tune CompactWordNet from v2 checkpoint adding Haller-1's CC0 real-handwriting
Kaggle corpus (45,000 real human block-print/uppercase + mixed handwritten words) for Auxiliary CTC
character supervision + Teacher Distillation + Hard-Negative ERT + Exposure Invariance +
Greedy Weight-Space Model Soup (anchored with v2) + Last-Layer Laplace GP (<= 0.98 MB INT8)."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import (
    WORD_CLASSES,
    WORD_HEIGHT,
    WORD_WIDTH,
    LastLayerGPWrapper,
    average_state_dicts,
    bake_temperature_and_export_onnx,
    canvas_to_tensor,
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
from train_word_v2_ctc import (
    CompactWordNetWithAuxCTC,
    build_hard_confusion_neighbors,
    collate_ctc_pairs,
    train_ctc_branch,
)

ROOT = Path(__file__).parent
REPO = ROOT.parent
RUNS_V2 = ROOT / "runs" / "word_v2"
RUNS_V3 = ROOT / "runs" / "word_v3"


class MultiCorpusRealCTCWordDataset(Dataset):
    """Combines ALL THREE real human handwriting corpora in paired ERT+CTC batches:
      1. Real IAM words (57,416 lowercase/cursive real words, exact CTC labels + BIP39 labels)
      2. Real Kaggle CC0 handwriting (45,000 block-print/uppercase real words, exact CTC labels + teacher KD)
      3. Real EMNIST-byclass letter-stitched BIP39 words (100% coverage of all 2,048 BIP39 words + hard pairs)
    """

    def __init__(
        self,
        words: list[str],
        iam_canvases: np.ndarray,
        iam_labels: np.ndarray,
        iam_texts: list[str],
        kag_canvases: np.ndarray,
        kag_labels: np.ndarray,
        kag_texts: list[str],
        synth: RealHandwritingWordSynthesizer,
        hard_neighbors: dict[int, list[int]],
        num_pairs_per_epoch: int = 24000,
        kaggle_ratio: float = 0.25,
        iam_ratio: float = 0.42,
        hard_pair_ratio: float = 0.20,
        strong_aug: bool = False,
        seed: int = 0,
    ):
        self.words = words
        self.iam_canvases = iam_canvases
        self.iam_labels = iam_labels
        self.iam_texts = iam_texts
        self.kag_canvases = kag_canvases
        self.kag_labels = kag_labels
        self.kag_texts = kag_texts
        self.synth = synth
        self.hard_neighbors = hard_neighbors
        self.hard_keys = sorted(hard_neighbors.keys())
        self.num_pairs = num_pairs_per_epoch
        self.kaggle_ratio = kaggle_ratio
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

        # 1. Real Kaggle CC0 block-print/uppercase handwriting -> exact CTC + teacher KD!
        if r < self.kaggle_ratio:
            i1 = int(rng.integers(len(self.kag_labels)))
            i2 = int(rng.integers(len(self.kag_labels)))
            c1 = augment_canvas(self.kag_canvases[i1], rng, strong=self.strong_aug)
            c2 = augment_canvas(self.kag_canvases[i2], rng, strong=self.strong_aug)
            return (
                torch.from_numpy(canvas_to_tensor(c1)), int(self.kag_labels[i1]), self.kag_texts[i1],
                torch.from_numpy(canvas_to_tensor(c2)), int(self.kag_labels[i2]), self.kag_texts[i2],
            )

        r -= self.kaggle_ratio
        # 2. Real IAM unlabeled English words -> exact CTC + teacher KD
        if r < self.iam_ratio * 0.40:
            i1 = int(self.iam_unlbl_idx[int(rng.integers(len(self.iam_unlbl_idx)))])
            i2 = int(self.iam_unlbl_idx[int(rng.integers(len(self.iam_unlbl_idx)))])
            c1 = augment_canvas(self.iam_canvases[i1], rng, strong=self.strong_aug)
            c2 = augment_canvas(self.iam_canvases[i2], rng, strong=self.strong_aug)
            return (
                torch.from_numpy(canvas_to_tensor(c1)), -1, self.iam_texts[i1],
                torch.from_numpy(canvas_to_tensor(c2)), -1, self.iam_texts[i2],
            )

        # 3. Real IAM BIP39 word paired with a second realization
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

        r -= self.iam_ratio
        # 4. Hard adversarial BIP39 pair (cl<->d, rn<->m, edit-dist-1)
        if r < self.hard_pair_ratio and self.hard_keys:
            wid1 = self.hard_keys[int(rng.integers(len(self.hard_keys)))]
            nbrs = self.hard_neighbors[wid1]
            wid2 = wid1 if rng.random() < 0.55 else nbrs[int(rng.integers(len(nbrs)))]
            c1 = self._sample_word_instance(wid1, rng)
            c2 = self._sample_word_instance(wid2, rng)
            return (
                torch.from_numpy(canvas_to_tensor(c1)), wid1, self.words[wid1],
                torch.from_numpy(canvas_to_tensor(c2)), wid2, self.words[wid2],
            )

        # 5. Uniform across all 2,048 BIP39 words
        wid = int(rng.integers(0, WORD_CLASSES))
        c1 = self._sample_word_instance(wid, rng)
        c2 = self._sample_word_instance(wid, rng)
        w_str = self.words[wid]
        return (
            torch.from_numpy(canvas_to_tensor(c1)), wid, w_str,
            torch.from_numpy(canvas_to_tensor(c2)), wid, w_str,
        )


def main() -> None:
    RUNS_V3.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== CompactWordNet v3 (Kaggle CC0 + IAM + EMNIST Aux-CTC + ERT + Soup + GP) on {device} ===")

    words = load_bip39_words()
    hard_neighbors = build_hard_confusion_neighbors(words)
    emnist = np.load(ROOT / "data" / "emnist_byclass_letters.npz")
    iam = np.load(ROOT / "data" / "iam_words_clean.npz")
    iam_texts = json.loads((ROOT / "data" / "iam_train_texts.json").read_text())
    kag = np.load(ROOT / "data" / "kaggle_handwriting_clean.npz")
    kag_texts = json.loads((ROOT / "data" / "kaggle_handwriting_texts.json").read_text())
    arc = np.load(ROOT / "data" / "archival_handwriting_clean.npz")
    arc_texts = json.loads((ROOT / "data" / "archival_handwriting_texts.json").read_text())
    # Combine Kaggle CC0 block-print + Bentham/Medical archival old-paper real handwriting
    extra_canvases = np.concatenate([kag["canvases"], arc["canvases"]], axis=0)
    extra_labels = np.concatenate([kag["labels"], arc["labels"]], axis=0)
    extra_texts = kag_texts + arc_texts
    print(f"Loaded extra real handwriting: Kaggle={len(kag_texts)} + Bentham/Med={len(arc_texts)} (total BIP39 hits: {(extra_labels>=0).sum()})")

    train_synth = RealHandwritingWordSynthesizer(emnist["train_images"], emnist["train_labels"])
    test_synth = RealHandwritingWordSynthesizer(emnist["test_images"], emnist["test_labels"])

    rng_val = np.random.default_rng(777)
    all2048_canvases = np.stack([test_synth.render_word(w, rng_val, strong_aug=False) for w in words], axis=0)
    all2048_labels = np.arange(WORD_CLASSES, dtype=np.int32)

    val_iam_loader = DataLoader(EvalCanvasDataset(iam["val_canvases"], iam["val_labels"]), batch_size=256, shuffle=False)
    val_dim_canvases = iam["val_canvases"].copy()
    val_dim_canvases[:, 2:-2, 2:-2] = np.clip(val_dim_canvases[:, 2:-2, 2:-2].astype(np.float32) * 0.52, 0, 255).astype(np.uint8)
    val_dim_loader = DataLoader(EvalCanvasDataset(val_dim_canvases, iam["val_labels"]), batch_size=256, shuffle=False)
    test_iam_loader = DataLoader(EvalCanvasDataset(iam["test_canvases"], iam["test_labels"]), batch_size=256, shuffle=False)
    val_all2048_loader = DataLoader(EvalCanvasDataset(all2048_canvases, all2048_labels), batch_size=256, shuffle=False)

    teacher = ShippedWordTeacher(ROOT / "data/shipped-word-reference.onnx").to(device)

    v2_ckpt = torch.load(RUNS_V2 / "compact_word.pt", map_location="cpu", weights_only=False)
    v2_sd = copy.deepcopy(v2_ckpt["state_dict"])

    core = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256, dropout=0.12).to(device)
    core.load_state_dict(v2_sd)
    v2_iam1, _, v2_iam_nll, _, _ = evaluate_word_model(core, val_iam_loader, device)
    v2_dim1, _, v2_dim_nll, _, _ = evaluate_word_model(core, val_dim_loader, device)
    v2_all1, _, v2_all_nll, _, _ = evaluate_word_model(core, val_all2048_loader, device)
    print(f"Loaded v2 anchor | IAM_val={v2_iam1*100:.2f}% | IAM_dim={v2_dim1*100:.2f}% | all2048={v2_all1*100:.2f}%")

    # Anchor Greedy Model Soup with v2 so v3 is strictly >= v2!
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [("v2_anchor", v2_sd)]
    branches = [
        ("v3_kag_arc_ctc",  dict(epochs=5, lr=5e-4, kaggle_ratio=0.25, iam_ratio=0.42, hard_pair_ratio=0.20, strong_aug=False, kd_weight=0.45, ert_weight=0.30, ctc_weight=0.45, seed=401)),
        ("v3_kag_arc_ert",  dict(epochs=5, lr=4e-4, kaggle_ratio=0.20, iam_ratio=0.45, hard_pair_ratio=0.25, strong_aug=True,  kd_weight=0.45, ert_weight=0.40, ctc_weight=0.35, seed=502)),
    ]

    bn_ds = MultiCorpusRealCTCWordDataset(
        words, iam["train_canvases"], iam["train_labels"], iam_texts,
        extra_canvases, extra_labels, extra_texts,
        train_synth, hard_neighbors, num_pairs_per_epoch=12000,
        kaggle_ratio=0.20, iam_ratio=0.48, hard_pair_ratio=0.18, strong_aug=False, seed=888,
    )
    bn_loader = DataLoader(bn_ds, batch_size=96, shuffle=True, collate_fn=collate_ctc_pairs, num_workers=0)

    for bname, cfg in branches:
        print(f"\n--- v3 Branch '{bname}' (Kaggle CC0 + Bentham/Med + IAM + EMNIST Aux-CTC + ERT) ---")
        core_b = CompactWordNet(num_classes=WORD_CLASSES, emb_dim=256, dropout=0.12).to(device)
        core_b.load_state_dict(v2_sd)
        wrapper = CompactWordNetWithAuxCTC(core_b).to(device)
        b_ds = MultiCorpusRealCTCWordDataset(
            words, iam["train_canvases"], iam["train_labels"], iam_texts,
            extra_canvases, extra_labels, extra_texts,
            train_synth, hard_neighbors, num_pairs_per_epoch=24000,
            kaggle_ratio=cfg["kaggle_ratio"], iam_ratio=cfg["iam_ratio"],
            hard_pair_ratio=cfg["hard_pair_ratio"], strong_aug=cfg["strong_aug"], seed=cfg["seed"],
        )
        b_loader = DataLoader(b_ds, batch_size=96, shuffle=True, collate_fn=collate_ctc_pairs, num_workers=0)
        b_sd = train_ctc_branch(
            wrapper, teacher, b_loader, val_iam_loader, val_all2048_loader, device,
            epochs=cfg["epochs"], lr=cfg["lr"], kd_weight=cfg["kd_weight"],
            ert_weight=cfg["ert_weight"], ctc_weight=cfg["ctc_weight"],
        )
        b_sd_cpu = {k: v.detach().cpu() for k, v in b_sd.items()}
        torch.save(b_sd_cpu, RUNS_V3 / f"{bname}.pt")
        candidates.append((bname, b_sd_cpu))

    print("\n--- v3 Greedy Weight-Space Model Soup ---")
    def _bn_iter():
        for x, _, _ in bn_loader:
            yield x, None

    scored = []
    for name, sd in candidates:
        core.load_state_dict(sd)
        iam1, _, iam_nll, _, _ = evaluate_word_model(core, val_iam_loader, device)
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
        update_bn_stats(core, _bn_iter(), device, max_batches=70)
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
        update_bn_stats(core, _bn_iter(), device, max_batches=90)

    val_t1, val_t5, _, val_logits, val_targets = evaluate_word_model(core, val_iam_loader, device)
    temp = fit_temperature(val_logits, val_targets)
    test_t1, test_t5, _, test_logits, test_targets = evaluate_word_model(core, test_iam_loader, device)
    all_t1, all_t5, _, _, _ = evaluate_word_model(core, val_all2048_loader, device)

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
    print("v3 Last-Layer Laplace GP diagnostics:", json.dumps(gp_diag, indent=2))
    gp_wrapper = LastLayerGPWrapper(core, feat_mean, gp_L, gp_T, gp_gamma)

    sc = test_logits / temp
    sc -= sc.max(axis=1, keepdims=True)
    test_nll_cal = float(np.mean(np.log(np.exp(sc).sum(axis=1)) - sc[np.arange(len(test_targets)), test_targets]))
    print(
        f"\nv3 Weight-Space Soup ({chosen_names}) | T={temp:.3f}, GP_T={gp_T:.3f}, gamma={gp_gamma:.4f}\n"
        f"  Real IAM test ({len(test_targets)} words): top1={test_t1*100:.2f}%, top5={test_t5*100:.2f}%, cal_nll={test_nll_cal:.4f}\n"
        f"  All 2048 EMNIST-test words: top1={all_t1*100:.2f}%, top5={all_t5*100:.2f}%"
    )

    torch.save(
        {"state_dict": core.state_dict(), "temperature": temp, "soup": chosen_names,
         "gp_mean": feat_mean, "gp_L": gp_L, "gp_T": gp_T, "gp_gamma": gp_gamma},
        RUNS_V3 / "compact_word.pt",
    )
    export_info = bake_temperature_and_export_onnx(
        core, core.head, temp,
        torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH), "word",
        RUNS_V3 / "word-compact-fp32.onnx",
        RUNS_V3 / "word-compact-int8.onnx",
    )
    gp_export = export_gp_model_onnx(
        gp_wrapper,
        torch.zeros(1, 1, WORD_HEIGHT, WORD_WIDTH), "word",
        RUNS_V3 / "word-compact-gp-fp32.onnx",
        RUNS_V3 / "word-compact-gp-int8.onnx",
    )
    for tag, sha, t_val in [
        ("fp32", export_info["fp32_sha256"], temp),
        ("int8", export_info["int8_sha256"], temp),
        ("gp-fp32", gp_export["fp32_sha256"], gp_T),
        ("gp-int8", gp_export["int8_sha256"], gp_T),
    ]:
        (RUNS_V3 / f"word-compact-{tag}.calibration").write_text(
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
    (RUNS_V3 / "metrics.json").write_text(json.dumps(export_info, indent=2))
    print("Exported v3 + GP:", json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
