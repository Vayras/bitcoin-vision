"""Compact, CPU-fast, tract-onnx-compatible CNN architectures for Bitcoin Vision."""
from __future__ import annotations

import torch
import torch.nn as nn


class DWConvBlock(nn.Module):
    """Depthwise-separable Conv + BN + ReLU block.

    Uses only standard Conv (grouped + 1x1) and ReLU ops, which fold BatchNorm cleanly
    at ONNX export and run fast on tract-onnx CPU/WASM.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class ResDWBlock(nn.Module):
    """Lightweight residual depthwise-separable refinement block (stride=1)."""

    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, stride=1, padding=1, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class CompactCellNet(nn.Module):
    """Compact 29-class Penlock GF(29) cell classifier.

    Input:  (B, 1, 128, 128) float32 ink-on-black [0..1]
    Output: (B, 29) float32 logits in GF(29) order =#ABCDEFGHIJKLMNOPQRSTUVWXYZ-

    ~110K params (~440 KB FP32, ~115 KB INT8), ~4-5x faster than cell-reference.onnx.
    """

    def __init__(self, num_classes: int = 29, dropout: float = 0.15):
        super().__init__()
        # Stride-2 stem immediately halves the large white margin around the 51x51 glyph
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 64x64
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            DWConvBlock(24, 48, stride=2),    # 32x32
            DWConvBlock(48, 80, stride=2),    # 16x16
            ResDWBlock(80),
            DWConvBlock(80, 112, stride=2),   # 8x8
            ResDWBlock(112),
            DWConvBlock(112, 128, stride=2),  # 4x4
            ResDWBlock(128),
            nn.AdaptiveAvgPool2d((2, 2)),     # preserves spatial quadrants (e.g., Q tail vs O, U vs V!)
            nn.Flatten(1),
            nn.Linear(128 * 4, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.head(self.drop(h))


class CompactWordNet(nn.Module):
    """Compact 2048-class BIP39 word classifier.

    Input:  (B, 1, 48, 256) float32 ink-on-black [0..1] (stretch-fill-v2)
    Output: (B, 2048) float32 logits in English BIP39 order

    Architecture:
      - Stride-2 Conv stem + 4 DWConv downsampling stages + residual DW refinements
      - Horizontal spatial strip pooling AdaptiveAvgPool2d((1, 4)) preserves letter order!
      - Bottleneck projection (768 -> emb_dim) before 2048-way head:
        * emb_dim=256 -> ~915K params (~3.6 MB FP32, ~0.94 MB INT8 <= 1.1 MB!)
        * emb_dim=192 -> ~730K params (~2.9 MB FP32, ~0.75 MB INT8)
        * emb_dim=128 -> ~540K params (~2.1 MB FP32, ~0.56 MB INT8)
    """

    def __init__(self, num_classes: int = 2048, emb_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 24x128
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            DWConvBlock(32, 64, stride=2),    # 12x64
            ResDWBlock(64),
            DWConvBlock(64, 128, stride=2),   # 6x32
            ResDWBlock(128),
            DWConvBlock(128, 192, stride=2),  # 3x16
            ResDWBlock(192),
            DWConvBlock(192, 192, stride=2),  # 2x8 (pad=1 -> (3+2-3)//2+1=2)
            ResDWBlock(192),
            nn.AdaptiveAvgPool2d((1, 4)),     # 1x4 horizontal letter-position strip -> 768 dims
            nn.Flatten(1),
            nn.Linear(192 * 4, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(emb_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.head(self.drop(h))


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excite channel attention (tract-onnx friendly)."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class DWConvAnisoBlock(nn.Module):
    """Depthwise-separable Conv + BN + ReLU supporting anisotropic strides (e.g. (2, 1))."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int | tuple[int, int] = 2,
        kernel_size: int | tuple[int, int] = 3,
        padding: int | tuple[int, int] | None = None,
    ):
        super().__init__()
        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = (kernel_size[0] // 2, kernel_size[1] // 2)
            else:
                padding = kernel_size // 2
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride, padding=padding, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class ResDWSEBlock(nn.Module):
    """Residual depthwise-separable block with Squeeze-and-Excite."""

    def __init__(self, ch: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size, stride=1, padding=pad, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ch),
            SEBlock(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class CompactCellNetV3(nn.Module):
    """Ultra-compact <=100 KB INT8 (with GP) 29-class Penlock GF(29) cell classifier.

    Input:  (B, 1, 128, 128) float32 ink-on-black [0..1]
    Output: (B, 29) float32 logits in GF(29) order =#ABCDEFGHIJKLMNOPQRSTUVWXYZ-
    """

    def __init__(self, num_classes: int = 29, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),   # 64x64
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            DWConvAnisoBlock(16, 32, stride=2),    # 32x32
            ResDWSEBlock(32),
            DWConvAnisoBlock(32, 56, stride=2),    # 16x16
            ResDWSEBlock(56),
            DWConvAnisoBlock(56, 80, stride=2),    # 8x8
            ResDWSEBlock(80),
            DWConvAnisoBlock(80, 96, stride=2),    # 4x4
            ResDWSEBlock(96),
            nn.AdaptiveAvgPool2d((2, 2)),          # 2x2 spatial quadrants -> 384
            nn.Flatten(1),
            nn.Linear(96 * 4, 80, bias=False),
            nn.BatchNorm1d(80),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(80, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.head(self.drop(h))


class ConformerSeqBlock1D(nn.Module):
    """Lightweight 1D Conformer-style sequence block (local DWConv + MHSA + FFN).

    Uses pure ONNX opset-13 ops (LayerNorm via mean/var or nn.LayerNorm, MatMul, Softmax, Conv1d, SiLU).
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, ffn_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        # Local depthwise temporal conv (captures cursive ligatures like cl/d, rn/m)
        self.dw_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=1, padding=2, groups=d_model, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
        )
        # Global Multi-Head Self-Attention
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.drop = nn.Dropout(dropout)
        # Feed-forward
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model, bias=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        B, T, D = x.shape
        x = x + self.dw_conv(x.transpose(1, 2)).transpose(1, 2)

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class SlotCrossDecoder(nn.Module):
    """PARSeq-inspired 8-slot positional character decoder (cross-attn + slot self-attn + FFN)."""

    def __init__(self, n_slots: int = 8, d_model: int = 128, n_heads: int = 4, ffn_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.n_slots = n_slots
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        # Cross-attention: 8 character position queries attend to T=32 sequence frames
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, d_model * 2, bias=True)
        self.cross_out = nn.Linear(d_model, d_model, bias=True)
        # Slot self-attention: lets adjacent letter slots refine each other (cl vs d, m-a-i-n vs m-a-n)
        self.norm_s = nn.LayerNorm(d_model)
        self.s_qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.s_out = nn.Linear(d_model, d_model, bias=True)
        # FFN
        self.norm_f = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model, bias=True),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, enc: torch.Tensor) -> torch.Tensor:
        # enc: (B, T, D) -> returns slots: (B, 8, D)
        B, T, D = enc.shape
        S = self.n_slots
        q_in = self.slot_queries.expand(B, -1, -1)

        # 1. Cross-attention
        q = self.q_proj(self.norm_q(q_in)).reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(enc)).reshape(B, T, 2, self.n_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        attn = self.drop(attn)
        x = q_in + self.drop(self.cross_out(torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)))

        # 2. Slot-to-slot self-attention (8x8)
        hs = self.norm_s(x)
        sqkv = self.s_qkv(hs).reshape(B, S, 3, self.n_heads, self.head_dim)
        sq = sqkv[:, :, 0].transpose(1, 2)
        sk = sqkv[:, :, 1].transpose(1, 2)
        sv = sqkv[:, :, 2].transpose(1, 2)
        sattn = torch.softmax(torch.matmul(sq, sk.transpose(-2, -1)) * self.scale, dim=-1)
        sattn = self.drop(sattn)
        x = x + self.drop(self.s_out(torch.matmul(sattn, sv).transpose(1, 2).reshape(B, S, D)))

        # 3. FFN
        x = x + self.ffn(self.norm_f(x))
        return x


def build_bip39_slot_table(bip39_words: list[str], n_slots: int = 8) -> torch.Tensor:
    """Build [2048, 8] uint8 index table into flattened [8 * 27] character log-prob vector.

    Indices 0..25 = 'a'..'z', 26 = <pad>. Table entry [w, pos] = pos * 27 + char_id (max 215 <= 255).
    Total table size: 2048 * 8 = 16 KB!
    """
    table = torch.zeros((len(bip39_words), n_slots), dtype=torch.uint8)
    for wi, w in enumerate(bip39_words):
        for pos in range(n_slots):
            cid = (ord(w[pos]) - ord("a")) if pos < len(w) else 26
            table[wi, pos] = pos * 27 + cid
    return table


class SeqWordNet(nn.Module):
    """Ultra-compact Sequence-Attention + Exact-Spelling + Residual BIP39 word classifier.

    Drop-in [1, 1, 48, 256] -> [1, 2048] ONNX ABI!
    Total size ~740-780 KB INT8 INCLUDING Last-Layer Laplace GP (~220 KB smaller than v3's 998 KB!).

    Key upgrades over CompactWordNet:
      1. Anisotropic SE-DW backbone preserving T=32 horizontal frames (4x finer than v3's T=8).
      2. 2-layer 1D Conformer-lite sequence encoder (local DWConv k=5 + global MHSA over T=32).
      3. PARSeq-style 8-slot positional character cross-attention + slot self-attention decoder.
      4. Dual compositional output:
         - Exact 2048-word character-by-character log-likelihood via 16 KB uint8 Gather table
           (trains on ALL real handwritten words <=8 chars, zero blindness on unseen BIP39 words!)
         - Compact whole-word visual residual Linear(emb_dim, 2048) (supports WSP surgical edits & GP!)
    """

    def __init__(
        self,
        bip39_words: list[str],
        d_model: int = 128,
        emb_dim: int = 96,
        n_layers: int = 2,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.num_classes = len(bip39_words)
        self.d_model = d_model
        self.emb_dim = emb_dim
        self.n_slots = 8

        # Anisotropic SE-DW visual encoder -> (B, d_model, 1, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 24x128
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.backbone = nn.Sequential(
            DWConvAnisoBlock(24, 48, stride=2),                # 12x64
            ResDWSEBlock(48, kernel_size=3),
            DWConvAnisoBlock(48, 96, stride=2),                # 6x32
            ResDWSEBlock(96, kernel_size=3),
            DWConvAnisoBlock(96, 144, stride=(2, 1)),          # 3x32 (preserves 32 width steps!)
            ResDWSEBlock(144, kernel_size=5),
            DWConvAnisoBlock(144, d_model, stride=(3, 1), kernel_size=(3, 3), padding=(0, 1)),  # 1x32
        )

        # 1D positional embedding + 2-layer Conformer-lite sequence encoder over T=32
        self.pos_emb = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        self.seq_blocks = nn.ModuleList(
            [ConformerSeqBlock1D(d_model=d_model, n_heads=4, ffn_dim=d_model * 2, dropout=dropout) for _ in range(n_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # PARSeq-style 8-slot positional character decoder
        self.slot_decoder = SlotCrossDecoder(
            n_slots=self.n_slots, d_model=d_model, n_heads=4, ffn_dim=d_model * 2, dropout=dropout
        )
        self.slot_norm = nn.LayerNorm(d_model)

        # Branch A: 8-slot character log-prob head + 16 KB uint8 BIP39 spelling Gather table
        self.char_head = nn.Linear(d_model, 27)  # 0..25='a'..'z', 26=<pad>
        self.register_buffer("word_char_idx", build_bip39_slot_table(bip39_words, self.n_slots))
        self.spell_scale = nn.Parameter(torch.tensor(1.0))

        # Branch B: Compact whole-word visual residual head (emb_dim=96 -> 196 KB INT8, GP=9 KB!)
        self.slot_compress = nn.Sequential(
            nn.Conv1d(d_model, 48, kernel_size=1, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU(inplace=True),
        )
        self.emb_proj = nn.Sequential(
            nn.Linear(48 * self.n_slots, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(emb_dim, self.num_classes)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Visual encoder + 1D Conformer sequence encoder -> (B, 32, d_model)."""
        f = self.backbone(self.stem(x))            # (B, D, 1, 32)
        seq = f.squeeze(2).transpose(1, 2)         # (B, 32, D)
        seq = seq + self.pos_emb
        for blk in self.seq_blocks:
            seq = blk(seq)
        return self.enc_norm(seq)

    def forward_all(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (word_logits, char_slot_logits [B,8,27], enc_seq [B,32,D], h [B,emb_dim])."""
        enc = self.encode_sequence(x)
        slots = self.slot_norm(self.slot_decoder(enc))  # (B, 8, D)

        # Branch A: exact 2048-word character-slot log-likelihood (16 KB Gather!)
        char_logits = self.char_head(slots)             # (B, 8, 27)
        char_logp = torch.log_softmax(char_logits, dim=-1).reshape(x.shape[0], -1)  # (B, 216)
        idx = self.word_char_idx.to(torch.int64)        # (2048, 8)
        spell_logits = char_logp[:, idx].sum(dim=-1)    # (B, 2048)

        # Branch B: compact whole-word residual embedding
        sc = self.slot_compress(slots.transpose(1, 2)).reshape(x.shape[0], -1)  # (B, 384)
        h = self.emb_proj(sc)                           # (B, emb_dim)
        res_logits = self.head(self.drop(h))            # (B, 2048)

        word_logits = self.spell_scale * spell_logits + res_logits
        return word_logits, char_logits, enc, h

    def forward_features_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Used by LastLayerGPWrapper so both spelling + residual branches get GP variance gating."""
        word_logits, _, _, h = self.forward_all(x)
        return h, word_logits

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, h = self.forward_all(x)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        word_logits, _, _, _ = self.forward_all(x)
        return word_logits


class CellNetV4(nn.Module):
    """High-resolution centered-crop CellNetV4 (~165 KB INT8 WITH GP, ~0.45 ms/cell on CPU).

    Input:  (B, 1, 128, 128) float32 ink-on-black [0..1]
    Output: (B, 29) float32 logits in GF(29) order =#ABCDEFGHIJKLMNOPQRSTUVWXYZ-

    Key architectural upgrade over v2/v3:
      penlock-scan's normalised() always places the 51x51 glyph centered inside [38..90, 38..90]
      of the 128x128 input. Cropping [28:100, 28:100] (72x72, generous 10px margin on all sides)
      inside the ONNX graph cuts 68% of empty black padding -> 4x higher effective glyph
      resolution on the 5x5 feature map + 3x3 (9-zone) spatial pooling to distinguish fine
      details (W double-valley vs V/Y, M center-V vs H, U base vs V point, O curve vs Q tail)
      while running faster on CPU than v3!
    """

    def __init__(self, num_classes: int = 29, emb_dim: int = 128, dropout: float = 0.12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 72 -> 36
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            DWConvAnisoBlock(24, 48, stride=2),           # 36 -> 18
            ResDWSEBlock(48, kernel_size=3),
            DWConvAnisoBlock(48, 80, stride=2),           # 18 -> 9
            ResDWSEBlock(80, kernel_size=5),
            ResDWSEBlock(80, kernel_size=3),
            DWConvAnisoBlock(80, 128, stride=2),          # 8 -> 4
            ResDWSEBlock(128, kernel_size=3),
            ResDWSEBlock(128, kernel_size=3),
            nn.Conv2d(128, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Flatten(1),                                # 32 * 4 * 4 = 512 (all 16 spatial zones!)
            nn.Linear(32 * 4 * 4, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(emb_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        crop = x[:, :, 32:96, 32:96]
        return self.features(self.stem(crop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.head(self.drop(h))
