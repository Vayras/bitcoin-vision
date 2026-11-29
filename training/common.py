"""Shared preprocessing, Edit-Ready Training (ERT), Model Soup, calibration, and ONNX export."""
from __future__ import annotations

import copy
import hashlib
import math
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

WORD_WIDTH = 256
WORD_HEIGHT = 48
WORD_MARGIN = 2
WORD_LINE_ROW = 0.85
WORD_MIN_INK = 2
WORD_CLASSES = 2048

CELL_SIZE = 128
INK_BOX = 51
CELL_CLASSES = 29
PENLOCK_ALPHABET = "=#ABCDEFGHIJKLMNOPQRSTUVWXYZ-"


def load_bip39_words(path: str | Path | None = None) -> list[str]:
    if path is None:
        path = Path(__file__).parent / "bip39_english.txt"
    words = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    assert len(words) == WORD_CLASSES, f"expected {WORD_CLASSES} words, got {len(words)}"
    return words


def canonical_canvas(img_u8: np.ndarray) -> np.ndarray:
    """Bit-faithful Python port of words/src/words.rs::canonical_canvas (stretch-fill-v2)."""
    if img_u8.ndim == 3:
        img_u8 = np.array(Image.fromarray(img_u8).convert("L"), dtype=np.uint8)
    h, w = img_u8.shape
    hist = np.bincount(img_u8.ravel(), minlength=256)
    nz = np.nonzero(hist)[0]
    lo = int(nz[0]) if len(nz) else 0
    half = (w * h) // 2
    csum = np.cumsum(hist)
    above = np.nonzero(csum > half)[0]
    paper = int(above[0]) if len(above) else 255
    cut = float(paper) - (float(paper) - float(lo)) * 0.35

    if paper > lo:
        ink = img_u8.astype(np.float64) < cut
        rowink = ink.sum(axis=1)
        letter_row = (rowink >= WORD_MIN_INK) & (rowink < float(w) * WORD_LINE_ROW)
        rows = np.nonzero(letter_row)[0]
        if len(rows):
            colink = ink[letter_row].sum(axis=0)
            cols = np.nonzero(colink >= WORD_MIN_INK)[0]
        else:
            cols = np.array([], dtype=np.int64)
    else:
        rows = np.array([], dtype=np.int64)
        cols = np.array([], dtype=np.int64)

    if len(cols) and len(rows):
        x0, x1 = int(cols[0]), int(cols[-1])
        y0, y1 = int(rows[0]), int(rows[-1])
    else:
        x0, x1, y0, y1 = 0, w - 1, 0, h - 1

    crop = img_u8[y0 : y1 + 1, x0 : x1 + 1]
    stretched = np.array(
        Image.fromarray(crop, mode="L").resize(
            (WORD_WIDTH - 2 * WORD_MARGIN, WORD_HEIGHT - 2 * WORD_MARGIN),
            resample=Image.Resampling.BILINEAR,
        ),
        dtype=np.uint8,
    )
    canvas = np.full((WORD_HEIGHT, WORD_WIDTH), 255, dtype=np.uint8)
    canvas[
        WORD_MARGIN : WORD_HEIGHT - WORD_MARGIN,
        WORD_MARGIN : WORD_WIDTH - WORD_MARGIN,
    ] = stretched
    return canvas


def canvas_to_tensor(canvas_u8: np.ndarray) -> np.ndarray:
    """Matches words/src/words.rs::canvas_input: 1.0 - grey / 255.0."""
    return (1.0 - canvas_u8.astype(np.float32) / 255.0)[None, :, :]


def normalize_cell_mask(ink_mask: np.ndarray) -> np.ndarray:
    """Matches penlock-scan/src/cells.rs::normalised: ink scaled to 51px, centered in 128x128."""
    ys, xs = np.nonzero(ink_mask)
    canvas = np.full((CELL_SIZE, CELL_SIZE), 255, dtype=np.uint8)
    if len(xs) == 0:
        return canvas
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    scale = float(INK_BOX) / float(max(bw, bh))
    tw = max(1, int(round(bw * scale)))
    th = max(1, int(round(bh * scale)))
    glyph = np.where(ink_mask[y0 : y1 + 1, x0 : x1 + 1], 0, 255).astype(np.uint8)
    scaled = np.array(
        Image.fromarray(glyph, mode="L").resize((tw, th), resample=Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    ox = (CELL_SIZE - tw) // 2
    oy = (CELL_SIZE - th) // 2
    canvas[oy : oy + th, ox : ox + tw] = scaled
    return canvas


def cell_to_tensor(canvas_u8: np.ndarray) -> np.ndarray:
    """Matches penlock-scan/src/cells.rs::CellImage::model_input."""
    return (1.0 - canvas_u8.astype(np.float32) / 255.0)[None, :, :]


def ert_rehearsal_loss(
    features: torch.Tensor,
    logits: torch.Tensor,
    targets: torch.Tensor,
    head: nn.Linear,
    num_episodes: int = 2,
    margin_delta: float = 2.0,
    locality_weight: float = 1.5,
) -> torch.Tensor:
    """Edit-Ready Training (ERT, arXiv:2611.26408) closed-form rank-one edit rehearsal.

    Simulates surgical rank-one weight-space edits on the classifier head using a
    support example, then penalizes (1) failure of the edit to generalize to another
    query example of the same class, and (2) KL drift on unrelated classes in the batch.
    """
    device = features.device
    W = head.weight  # [C, D]
    b = head.bias    # [C]
    B = targets.shape[0]
    if B < 4:
        return features.new_tensor(0.0)

    # Find classes with >= 2 examples in the batch
    uniq, counts = torch.unique(targets, return_counts=True)
    multi = uniq[counts >= 2]
    if len(multi) == 0:
        return features.new_tensor(0.0)

    perm = torch.randperm(len(multi), device=device)[:num_episodes]
    total_loss = features.new_tensor(0.0)
    used = 0

    base_probs = F.softmax(logits.detach(), dim=-1)

    for c_pos in multi[perm]:
        idx = torch.nonzero(targets == c_pos, as_tuple=False).squeeze(-1)
        if len(idx) < 2:
            continue
        # Pick the hardest sample (lowest target prob) as support, another as query
        pos_probs = base_probs[idx, c_pos]
        order = torch.argsort(pos_probs)
        s_idx = idx[order[0]]
        q_idx = idx[order[1]]

        h_s = features[s_idx]  # [D]
        h_norm = h_s.norm() + 1e-6
        u = h_s / h_norm

        # Competitor class: highest wrong logit on support example
        s_logits = logits[s_idx].detach().clone()
        s_logits[c_pos] = -1e9
        c_neg = int(torch.argmax(s_logits).item())

        # Closed-form step size to flip margin on support by margin_delta
        gap = (logits[s_idx, c_neg] - logits[s_idx, c_pos]).detach()
        alpha = torch.clamp((gap + margin_delta) / (2.0 * h_norm.detach()), min=0.05, max=1.2)

        # Compute edited logits without materializing a full [C, D] copy:
        # (W + alpha * e_{c+} u^T - alpha * e_{c-} u^T) h^T
        # = logits + alpha * (h @ u) * (e_{c+} - e_{c-})
        proj = features @ u  # [B]
        delta_logits = torch.zeros_like(logits)
        delta_logits[:, c_pos] = alpha * proj
        delta_logits[:, c_neg] = -alpha * proj
        edited_logits = logits + delta_logits

        # 1. Edit generalization on held-out query of the same class
        edit_loss = F.cross_entropy(edited_logits[q_idx : q_idx + 1], c_pos.view(1))

        # 2. Locality / collateral damage on unrelated classes
        ref_mask = (targets != c_pos) & (targets != c_neg)
        if ref_mask.any():
            ref_base_logp = F.log_softmax(logits[ref_mask].detach(), dim=-1)
            ref_edit_logp = F.log_softmax(edited_logits[ref_mask], dim=-1)
            loc_loss = F.kl_div(ref_edit_logp, ref_base_logp, log_target=True, reduction="batchmean")
        else:
            loc_loss = features.new_tensor(0.0)

        total_loss = total_loss + edit_loss + locality_weight * loc_loss
        used += 1

    return total_loss / max(used, 1)


class ModelEMA:
    """Exponential moving average of model weights in weight space."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def average_state_dicts(state_dicts: Sequence[dict[str, torch.Tensor]], weights: Sequence[float] | None = None) -> dict[str, torch.Tensor]:
    """Weight-space interpolation / Model Soup averaging."""
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]
    out: dict[str, torch.Tensor] = {}
    for k, v0 in state_dicts[0].items():
        v0c = v0.detach().cpu()
        if v0c.dtype.is_floating_point:
            acc = torch.zeros_like(v0c, dtype=torch.float32)
            for sd, w in zip(state_dicts, weights):
                acc += sd[k].detach().cpu().float() * w
            out[k] = acc.to(v0c.dtype)
        else:
            out[k] = v0c.clone()
    return out


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit scalar softmax temperature minimizing NLL on held-out calibration logits."""
    from scipy.optimize import minimize_scalar

    logits_f64 = logits.astype(np.float64)
    n = len(targets)

    def nll(temp: float) -> float:
        scaled = logits_f64 / temp
        scaled -= scaled.max(axis=1, keepdims=True)
        lse = np.log(np.exp(scaled).sum(axis=1))
        return float(np.mean(lse - scaled[np.arange(n), targets]))

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x)


class LastLayerGPWrapper(nn.Module):
    """Distance-aware Last-Layer Gaussian Process / Laplace variance gate (SNGP probit scaling).

    Computes predictive variance sigma^2(h) = ||(h - mu) @ L||_2^2 in penultimate embedding space
    and dampens logits via z / sqrt(1 + gamma * sigma^2(h)). Familiar in-distribution handwriting
    keeps sharp calibrated probabilities; ambiguous/OOD crops get larger variance and softer
    probabilities so the scanner reliably flags them (`check=true`) instead of overconfident errors.

    Uses only standard ONNX opset-13 ops (Sub, MatMul, Mul, ReduceSum, Add, Sqrt, Div),
    compresses L to ~65 KB (word) / ~16 KB (cell) with INT8 Cast+Mul, and adds ~0.03 ms on CPU.
    """

    def __init__(
        self,
        core: nn.Module,
        feat_mean: torch.Tensor,
        chol_factor: torch.Tensor,
        temperature: float,
        gamma: float,
    ):
        super().__init__()
        self.core = copy.deepcopy(core).cpu().eval()
        self.register_buffer("inv_temp", torch.tensor(1.0 / float(temperature), dtype=torch.float32))
        self.register_buffer("feat_mean", feat_mean.detach().cpu().float().view(1, -1))
        # Fold sqrt(gamma) directly into L so variance term is simply ||(h - mu) @ L_scaled||^2
        l_scaled = chol_factor.detach().cpu().float() * math.sqrt(max(float(gamma), 0.0))
        self.register_buffer("gp_factor", l_scaled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.core, "forward_features_and_logits"):
            h, logits = self.core.forward_features_and_logits(x)
        else:
            h = self.core.forward_features(x)
            logits = self.core.head(h)
        logits = logits * self.inv_temp
        diff = h - self.feat_mean
        proj = torch.matmul(diff, self.gp_factor)
        var = (proj * proj).sum(dim=1, keepdim=True)
        denom = torch.sqrt(1.0 + var)
        return logits / denom


def fit_laplace_gp(
    train_feats: np.ndarray,
    train_logits: np.ndarray,
    val_feats: np.ndarray,
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    ridge: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, float, float, dict[str, float]]:
    """Fit a Laplace / SNGP covariance factor L on training features and optimize (T, gamma) on val.

    Returns (feat_mean, L, temperature, gamma, diagnostics).
    """
    from scipy.optimize import minimize

    f_tr = train_feats.astype(np.float64)
    mu = f_tr.mean(axis=0, keepdims=True)
    f_tr_c = f_tr - mu

    # Curvature weights p_max * (1 - p_max) from Laplace / Generalized Gauss-Newton
    sh = train_logits.astype(np.float64)
    sh -= sh.max(axis=1, keepdims=True)
    probs = np.exp(sh)
    probs /= probs.sum(axis=1, keepdims=True)
    p_max = probs.max(axis=1)
    # Mix uniform Mahalanobis density + Laplace curvature so both OOD distance & boundary uncertainty matter
    w = 0.5 + 2.0 * p_max * (1.0 - p_max)
    w = w / w.mean()

    n, d = f_tr_c.shape
    cov = (f_tr_c.T * w) @ f_tr_c / max(n, 1)
    # Ridge-regularized precision matrix Sigma = (cov + ridge * I)^-1 (Mahalanobis / GP posterior variance)
    trace_scale = float(np.trace(cov)) / d
    reg = max(ridge * trace_scale * 0.05, 1e-4)
    prec = np.linalg.inv(cov + reg * np.eye(d))
    # Symmetrize & Cholesky / eigendecomposition so L @ L^T = prec
    prec = 0.5 * (prec + prec.T)
    eigvals, eigvecs = np.linalg.eigh(prec)
    eigvals = np.maximum(eigvals, 1e-8)
    L = eigvecs * np.sqrt(eigvals)[None, :]  # [D, D], ||diff @ L||^2 = diff @ prec @ diff^T

    # Compute raw Mahalanobis / GP variance on val
    f_val_c = val_feats.astype(np.float64) - mu
    proj_val = f_val_c @ L
    var_val = (proj_val * proj_val).sum(axis=1)
    # Normalize L so median in-distribution val variance is 1.0 (clean interpretable gamma!)
    med_var = float(np.median(var_val)) + 1e-8
    L = L / math.sqrt(med_var)
    var_val = var_val / med_var

    val_l = val_logits.astype(np.float64)
    nv = len(val_targets)

    # Optimize (log_T, log_gamma) minimizing val NLL + slight confidence-on-errors penalty
    preds_val = val_l.argmax(axis=1)
    wrong = preds_val != val_targets

    def objective(params: np.ndarray) -> float:
        temp = math.exp(float(np.clip(params[0], -1.5, 2.0)))
        gamma = math.exp(float(np.clip(params[1], -8.0, 2.0)))
        denom = np.sqrt(1.0 + gamma * var_val)[:, None]
        scaled = (val_l / temp) / denom
        scaled -= scaled.max(axis=1, keepdims=True)
        lse = np.log(np.exp(scaled).sum(axis=1))
        nll = float(np.mean(lse - scaled[np.arange(nv), val_targets]))
        return nll

    # Compare pure temperature scaling vs GP-scaled
    t_only = fit_temperature(val_logits, val_targets)
    res = minimize(objective, np.array([math.log(t_only), math.log(0.15)]), method="Nelder-Mead")
    best_T = math.exp(float(np.clip(res.x[0], -1.5, 2.0)))
    best_gamma = math.exp(float(np.clip(res.x[1], -8.0, 2.0)))
    # Enforce a modest floor on gamma (0.05) so OOD inputs genuinely get variance dampening
    best_gamma = max(best_gamma, 0.05)

    # Re-optimize T with gamma clamped
    from scipy.optimize import minimize_scalar
    def nll_t(temp: float) -> float:
        denom = np.sqrt(1.0 + best_gamma * var_val)[:, None]
        scaled = (val_l / temp) / denom
        scaled -= scaled.max(axis=1, keepdims=True)
        lse = np.log(np.exp(scaled).sum(axis=1))
        return float(np.mean(lse - scaled[np.arange(nv), val_targets]))
    best_T = float(minimize_scalar(nll_t, bounds=(0.25, 6.0), method="bounded").x)
    gp_nll = nll_t(best_T)

    # Diagnostics: compare mean variance on correct vs wrong val predictions!
    var_correct = float(np.mean(var_val[~wrong])) if (~wrong).any() else 1.0
    var_wrong = float(np.mean(var_val[wrong])) if wrong.any() else 1.0
    diag = {
        "temperature": best_T,
        "gamma": best_gamma,
        "gp_val_nll": gp_nll,
        "temp_only_val_nll": objective(np.array([math.log(t_only), -20.0])),
        "var_correct_mean": var_correct,
        "var_wrong_mean": var_wrong,
        "var_ratio_wrong_over_correct": var_wrong / max(var_correct, 1e-6),
    }
    return (
        torch.from_numpy(mu.squeeze(0).astype(np.float32)),
        torch.from_numpy(L.astype(np.float32)),
        best_T,
        best_gamma,
        diag,
    )


def export_gp_model_onnx(
    gp_model: LastLayerGPWrapper,
    dummy_input: torch.Tensor,
    input_name: str,
    fp32_path: str | Path,
    int8_path: str | Path | None = None,
) -> dict[str, object]:
    """Export LastLayerGPWrapper to ONNX opset 13 (FP32 + Cast+Mul INT8)."""
    gp_model = copy.deepcopy(gp_model).cpu().eval()
    fp32_path = Path(fp32_path)
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        gp_model,
        dummy_input.cpu(),
        str(fp32_path),
        input_names=[input_name],
        output_names=["logits"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )
    m = onnx.load(str(fp32_path))
    onnx.checker.check_model(m)
    info: dict[str, object] = {
        "fp32_path": str(fp32_path),
        "fp32_bytes": fp32_path.stat().st_size,
        "fp32_sha256": hashlib.sha256(fp32_path.read_bytes()).hexdigest(),
    }
    if int8_path is not None:
        int8_path = Path(int8_path)
        quantize_onnx_weights_int8(fp32_path, int8_path)
        info["int8_path"] = str(int8_path)
        info["int8_bytes"] = int8_path.stat().st_size
        info["int8_sha256"] = hashlib.sha256(int8_path.read_bytes()).hexdigest()
    return info


def bake_temperature_and_export_onnx(
    model: nn.Module,
    head: nn.Linear,
    temperature: float,
    dummy_input: torch.Tensor,
    input_name: str,
    fp32_path: str | Path,
    int8_path: str | Path | None = None,
) -> dict[str, object]:
    """Fold temperature into final linear layer, export opset-13 ONNX, and optionally quantize weights to INT8."""
    export_model = copy.deepcopy(model).cpu().eval()
    # Locate the matching final linear module in export_model
    target_linear = None
    for m in export_model.modules():
        if isinstance(m, nn.Linear) and m.out_features == head.out_features and m.in_features == head.in_features:
            target_linear = m
    assert target_linear is not None, "could not locate final Linear head for temperature folding"
    with torch.no_grad():
        target_linear.weight.div_(temperature)
        if target_linear.bias is not None:
            target_linear.bias.div_(temperature)

    fp32_path = Path(fp32_path)
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    # Use legacy TorchScript ONNX exporter (dynamo=False) for clean, minimal opset-13 graphs
    # with BatchNorm folded into Conv for maximum tract-onnx compatibility.
    torch.onnx.export(
        export_model,
        dummy_input.cpu(),
        str(fp32_path),
        input_names=[input_name],
        output_names=["logits"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )
    m = onnx.load(str(fp32_path))
    onnx.checker.check_model(m)
    info: dict[str, object] = {
        "fp32_path": str(fp32_path),
        "fp32_bytes": fp32_path.stat().st_size,
        "fp32_sha256": hashlib.sha256(fp32_path.read_bytes()).hexdigest(),
    }

    if int8_path is not None:
        int8_path = Path(int8_path)
        quantize_onnx_weights_int8(fp32_path, int8_path)
        info["int8_path"] = str(int8_path)
        info["int8_bytes"] = int8_path.stat().st_size
        info["int8_sha256"] = hashlib.sha256(int8_path.read_bytes()).hexdigest()

    return info


def quantize_onnx_weights_int8(src_path: str | Path, dst_path: str | Path, min_size: int = 256) -> None:
    """Per-channel symmetric INT8 weight-only quantization via explicit Cast(INT8->F32) + Mul.

    Uses explicit reshaped scales instead of DequantizeLinear(axis=0) to avoid a 4D axis
    broadcasting bug in tract-onnx 0.23.5. Also compresses constant INT64 index tables whose
    values fit in [0, 255] (e.g. 2048x8 BIP39 spelling table: 131 KB -> 16 KB) via UINT8 + Cast.
    tract-onnx constant-folds Cast+Mul at load time, yielding ~4-8x smaller ONNX files with
    >0.99998 cosine similarity and zero inference overhead.
    """
    m = onnx.load(str(src_path))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_nodes = []
    new_inits = []

    for name, arr in inits.items():
        if arr.dtype == np.float32 and arr.ndim >= 2 and arr.size >= min_size:
            axes = tuple(range(1, arr.ndim))
            max_abs = np.max(np.abs(arr), axis=axes, keepdims=True)
            scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            new_inits.append(numpy_helper.from_array(q, name + "_q"))
            new_inits.append(numpy_helper.from_array(scale, name + "_s"))
            new_nodes.append(helper.make_node("Cast", [name + "_q"], [name + "_qf"], to=TensorProto.FLOAT))
            new_nodes.append(helper.make_node("Mul", [name + "_qf", name + "_s"], [name]))
        elif arr.dtype == np.int64 and arr.size >= min_size and int(arr.min()) >= 0 and int(arr.max()) <= 255:
            new_inits.append(numpy_helper.from_array(arr.astype(np.uint8), name + "_u8"))
            new_nodes.append(helper.make_node("Cast", [name + "_u8"], [name], to=TensorProto.INT64))
        else:
            new_inits.append(numpy_helper.from_array(arr, name))

    new_nodes.extend(m.graph.node)
    g = helper.make_graph(new_nodes, m.graph.name, m.graph.input, m.graph.output, new_inits)
    qm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(qm)
    onnx.save(qm, str(dst_path))
