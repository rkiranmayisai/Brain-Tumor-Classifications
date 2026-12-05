"""PyTorch Convolutional Neural Network architecture and checkpoint utilities
for 4-class Brain Tumor MRI classification (Glioma, Meningioma, No Tumor, Pituitary).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from dataset import CLASS_NAMES, IMAGE_SIZE


class BrainTumorCNN(nn.Module):
    """Compact 4-block CNN yielding a 16x16 spatial feature map at `conv4`
    for high-resolution Grad-CAM activation mapping, followed by 3x3 spatial
    adaptive pooling so anatomical localization (e.g., sellar vs. peripheral)
    is preserved for the classifier head.
    """

    def __init__(self, num_classes: int = len(CLASS_NAMES), dropout: float = 0.3) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128 -> 64
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64 -> 32
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32 -> 16
        )
        # Target layer for Grad-CAM (16x16 spatial resolution)
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(96 * 9, 64),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes),
        )

    @property
    def target_gradcam_layer(self) -> nn.Module:
        """Return the final convolutional layer hooked for Grad-CAM explanations."""
        return self.conv4[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool(x)
        return self.classifier(x)


def save_checkpoint(
    model: BrainTumorCNN,
    checkpoint_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist trained model weights and inference configuration to disk."""
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "class_names": list(CLASS_NAMES),
        "img_size": IMAGE_SIZE,
        "architecture": "BrainTumorCNN",
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[BrainTumorCNN, dict[str, Any]]:
    """Load saved PyTorch weights into an eval-mode BrainTumorCNN."""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
    class_names = ckpt.get("class_names", list(CLASS_NAMES))
    model = BrainTumorCNN(num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode BatchNorm2d parameters into Conv2d weights and bias."""
    w = conv.weight.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    gamma = bn.weight.detach().cpu().float()
    beta = bn.bias.detach().cpu().float()
    scale = gamma / torch.sqrt(var + bn.eps)
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_raw = conv.bias.detach().cpu().float() if conv.bias is not None else torch.zeros_like(mean)
    b_fused = beta + (b_raw - mean) * scale
    return w_fused.numpy().astype(np.float32), b_fused.numpy().astype(np.float32)


def _encode_f32_b64(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr, dtype="<f4")
    return base64.b64encode(contiguous.tobytes()).decode("ascii")


def export_browser_weights_js(
    model: BrainTumorCNN,
    output_path: str | Path,
) -> Path:
    """Export BatchNorm-fused CNN & classifier weights as `model_weights.js`
    so static GitHub Pages / file:// deployments can run real BrainTumorCNN
    inference and Grad-CAM directly in-browser when Flask is offline.
    """
    model.eval()
    conv_layers = []
    for name, block in (("conv1", model.conv1), ("conv2", model.conv2), ("conv3", model.conv3), ("conv4", model.conv4)):
        conv_mod = block[0]
        bn_mod = block[1]
        w_f, b_f = _fuse_conv_bn(conv_mod, bn_mod)
        conv_layers.append(
            {
                "name": name,
                "out_channels": int(w_f.shape[0]),
                "in_channels": int(w_f.shape[1]),
                "k": int(w_f.shape[2]),
                "w_b64": _encode_f32_b64(w_f),
                "b_b64": _encode_f32_b64(b_f),
            }
        )

    fc1 = model.classifier[2]
    fc2 = model.classifier[5]
    payload = {
        "architecture": "BrainTumorCNN",
        "img_size": IMAGE_SIZE,
        "class_names": list(CLASS_NAMES),
        "convs": conv_layers,
        "fc1": {
            "in_features": int(fc1.in_features),
            "out_features": int(fc1.out_features),
            "w_b64": _encode_f32_b64(fc1.weight.detach().cpu().numpy()),
            "b_b64": _encode_f32_b64(fc1.bias.detach().cpu().numpy()),
        },
        "fc2": {
            "in_features": int(fc2.in_features),
            "out_features": int(fc2.out_features),
            "w_b64": _encode_f32_b64(fc2.weight.detach().cpu().numpy()),
            "b_b64": _encode_f32_b64(fc2.bias.detach().cpu().numpy()),
        },
    }
    out = Path(output_path)
    out.write_text(
        "// Auto-generated fused BrainTumorCNN weights for static GitHub Pages inference\n"
        f"window.NEUROSCAN_WEIGHTS = {json.dumps(payload)};\n",
        encoding="utf-8",
    )
    return out
