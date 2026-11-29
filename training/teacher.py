"""Load the shipped ONNX models directly into PyTorch nn.Modules for fast MPS teacher distillation."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn


class ShippedWordTeacher(nn.Module):
    """Exact PyTorch replica of words/models/word-reference.onnx (weights loaded directly)."""

    def __init__(self, onnx_path: str | Path):
        super().__init__()
        m = onnx.load(str(onnx_path))
        inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Flatten(1),
            nn.Linear(1024, 2048),
        )
        conv_layers = [m for m in self.net if isinstance(m, nn.Conv2d)]
        conv_names = [
            ("onnx::Conv_57", "onnx::Conv_58"),
            ("onnx::Conv_60", "onnx::Conv_61"),
            ("onnx::Conv_63", "onnx::Conv_64"),
            ("onnx::Conv_66", "onnx::Conv_67"),
            ("onnx::Conv_69", "onnx::Conv_70"),
        ]
        with torch.no_grad():
            for layer, (wn, bn) in zip(conv_layers, conv_names):
                layer.weight.copy_(torch.from_numpy(inits[wn].copy()))
                layer.bias.copy_(torch.from_numpy(inits[bn].copy()))
            linear = self.net[-1]
            linear.weight.copy_(torch.from_numpy(inits["7.weight"].copy()))
            linear.bias.copy_(torch.from_numpy(inits["7.bias"].copy()))

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ShippedCellTeacher(nn.Module):
    """Exact PyTorch replica of penlock-scan/models/cell-reference.onnx (weights loaded directly)."""

    def __init__(self, onnx_path: str | Path):
        super().__init__()
        m = onnx.load(str(onnx_path))
        inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
            nn.Linear(128, 29),
        )
        conv_layers = [m for m in self.net if isinstance(m, nn.Conv2d)]
        conv_names = [
            ("onnx::Conv_57", "onnx::Conv_58"),
            ("onnx::Conv_60", "onnx::Conv_61"),
            ("onnx::Conv_63", "onnx::Conv_64"),
            ("onnx::Conv_66", "onnx::Conv_67"),
            ("onnx::Conv_69", "onnx::Conv_70"),
        ]
        with torch.no_grad():
            for layer, (wn, bn) in zip(conv_layers, conv_names):
                layer.weight.copy_(torch.from_numpy(inits[wn].copy()))
                layer.bias.copy_(torch.from_numpy(inits[bn].copy()))
            linear = self.net[-1]
            linear.weight.copy_(torch.from_numpy(inits["7.weight"].copy()))
            linear.bias.copy_(torch.from_numpy(inits["7.bias"].copy()))

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
