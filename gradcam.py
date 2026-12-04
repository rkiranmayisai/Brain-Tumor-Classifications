"""Real PyTorch hook-based Grad-CAM explainability and saliency localization."""

from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from dataset import CLASS_NAMES, DISPLAY_LABELS, IMAGE_SIZE, build_transforms
from model import BrainTumorCNN


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Selvaraju et al.) using
    PyTorch forward and backward hooks on a target convolutional layer.
    """

    def __init__(self, model: BrainTumorCNN, target_layer: torch.nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or model.target_gradcam_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: torch.nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module: torch.nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
        output_size: tuple[int, int] = (256, 256),
    ) -> dict[str, Any]:
        """Run forward + backward pass for `input_tensor` (1, 3, H, W) and compute
        class probabilities plus normalized Grad-CAM heatmap at `output_size` (W, H).
        """
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(f"Expected input_tensor shape (1, 3, H, W), got {tuple(input_tensor.shape)}.")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

        pred_idx = int(np.argmax(probs)) if target_class is None else int(target_class)
        score = logits[:, pred_idx].sum()
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Element-wise gradient * activation weighting (spatial Grad-CAM / HiResCAM)
        # preserves exact spatial localization across the 3x3 adaptive pool head.
        cam = (self._gradients * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_up = F.interpolate(
            cam,
            size=(output_size[1], output_size[0]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam_up.squeeze().cpu().numpy().astype(np.float32)
        cam_max = float(cam_np.max())
        cam_min = float(cam_np.min())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return {
            "pred_idx": int(np.argmax(probs)),
            "explained_idx": pred_idx,
            "probabilities": {CLASS_NAMES[i]: round(float(probs[i]), 6) for i in range(len(CLASS_NAMES))},
            "heatmap": cam_np,
        }


def _rgba_array_to_base64_png(rgba: np.ndarray) -> str:
    img = Image.fromarray(rgba)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_gradcam_overlays(heatmap: np.ndarray, threshold: float = 0.52) -> dict[str, Any]:
    """Convert a [0, 1] Grad-CAM heatmap into transparent RGBA overlays,
    bounding box, and normalized centroid coordinates in 256x256 viewer space.
    """
    h, w = heatmap.shape

    # Jet colormap with alpha scaled by activation intensity so background stays transparent
    jet = matplotlib.colormaps["jet"](np.clip(heatmap, 0.0, 1.0))
    rgba_heat = np.zeros((h, w, 4), dtype=np.uint8)
    rgba_heat[..., :3] = (jet[..., :3] * 255.0).astype(np.uint8)
    alpha = np.where(heatmap < 0.18, 0.0, np.clip((heatmap - 0.15) / 0.85, 0.0, 1.0) * 205.0)
    rgba_heat[..., 3] = alpha.astype(np.uint8)

    # High-activation saliency region mask derived directly from Grad-CAM
    mask = heatmap >= threshold
    rgba_mask = np.zeros((h, w, 4), dtype=np.uint8)
    rgba_mask[mask] = [0, 242, 254, 115]

    # Add bright cyan border around the saliency mask
    if np.any(mask):
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        eroded = (
            padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        border = mask & ~eroded
        rgba_mask[border] = [0, 242, 254, 240]

        ys, xs = np.where(mask)
        weights = heatmap[ys, xs]
        cx = float(np.sum(xs * weights) / np.sum(weights))
        cy = float(np.sum(ys * weights) / np.sum(weights))
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
        bbox = {
            "x": round(min_x * (256.0 / w), 1),
            "y": round(min_y * (256.0 / h), 1),
            "w": round(max(8.0, (max_x - min_x + 1) * (256.0 / w)), 1),
            "h": round(max(8.0, (max_y - min_y + 1) * (256.0 / h)), 1),
        }
        coord_x = round((cx / w - 0.5) * 2.0, 2)
        coord_y = round((0.5 - cy / h) * 2.0, 2)
        active_area_pct = round(float(mask.mean()) * 100.0, 2)
    else:
        bbox = None
        coord_x = 0.0
        coord_y = 0.0
        active_area_pct = 0.0

    return {
        "gradcam_overlay_png": _rgba_array_to_base64_png(rgba_heat),
        "saliency_mask_png": _rgba_array_to_base64_png(rgba_mask),
        "bbox": bbox,
        "centroid_norm": {"x": coord_x, "y": coord_y, "z": 0.0},
        "active_area_pct": active_area_pct,
    }


def analyze_pil_image(
    model: BrainTumorCNN,
    gradcam: GradCAM,
    pil_image: Image.Image,
    filename: str = "uploaded_mri.png",
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run real CNN classification and Grad-CAM localization on a PIL MRI image."""
    _, eval_tf = build_transforms(IMAGE_SIZE)
    rgb = pil_image.convert("RGB")
    tensor = eval_tf(rgb).unsqueeze(0).to(device)

    cam_out = gradcam.generate(tensor, output_size=(256, 256))
    pred_idx = cam_out["pred_idx"]
    class_key = CLASS_NAMES[pred_idx]
    display_type = DISPLAY_LABELS[class_key]
    probs = cam_out["probabilities"]
    confidence_pct = round(probs[class_key] * 100.0, 2)

    overlays = build_gradcam_overlays(cam_out["heatmap"], threshold=0.52)
    is_healthy = class_key == "notumor"

    if is_healthy:
        width_str = "0.0 cm"
        height_str = "0.0 cm"
        area_str = "0.00 cm²"
        volume_str = "0.0 cm³"
        location = "N/A (No focal mass activation)"
        bbox = None
        coords = {"x": 0.0, "y": 0.0, "z": 0.0}
    else:
        bbox = overlays["bbox"]
        # Approximate 240mm field-of-view scale over 256px reference frame (research estimate only)
        mm_per_px = 240.0 / 256.0
        w_cm = round((bbox["w"] * mm_per_px) / 10.0, 2) if bbox else 0.0
        h_cm = round((bbox["h"] * mm_per_px) / 10.0, 2) if bbox else 0.0
        area_cm2 = round(w_cm * h_cm * np.pi / 4.0, 2)
        vol_cm3 = round(area_cm2 * min(w_cm, h_cm) * 0.523, 2)
        width_str = f"{w_cm:.1f} cm"
        height_str = f"{h_cm:.1f} cm"
        area_str = f"{area_cm2:.2f} cm²"
        volume_str = f"{vol_cm3:.1f} cm³"
        coords = overlays["centroid_norm"]
        location_hints = {
            "glioma": "Intraparenchymal Region (Grad-CAM focal activation)",
            "meningioma": "Extra-Axial / Dural Periphery (Grad-CAM focal activation)",
            "pituitary": "Sellar / Inferior Midline (Grad-CAM focal activation)",
        }
        location = location_hints[class_key]

    prob_lines = ", ".join(f"{DISPLAY_LABELS[k]}: {v * 100:.1f}%" for k, v in probs.items())
    report = (
        f"Predicted Class: {display_type} ({confidence_pct:.1f}% softmax score)\n"
        f"Class Probabilities: {prob_lines}\n"
        f"Grad-CAM Saliency Extent (240mm FOV approx): {width_str} x {height_str} "
        f"(Area: {area_str}, Est. Ellipsoid Vol: {volume_str})\n"
        f"Localized Activation Region: {location}\n\n"
        "RESEARCH PROTOTYPE DISCLAIMER: Output is produced by an experimental PyTorch CNN "
        "(BrainTumorCNN) with Grad-CAM attribution. It is NOT clinically validated and must "
        "NOT be used for medical diagnosis or treatment decisions."
    )

    return {
        "filename": filename,
        "class_key": class_key,
        "type": display_type,
        "confidence": confidence_pct,
        "probabilities": {DISPLAY_LABELS[k]: round(v * 100.0, 2) for k, v in probs.items()},
        "width": width_str,
        "height": height_str,
        "area": area_str,
        "volume": volume_str,
        "location": location,
        "coordinates": coords,
        "bbox": bbox,
        "gradcam_overlay_png": overlays["gradcam_overlay_png"] if not is_healthy else None,
        "saliency_mask_png": overlays["saliency_mask_png"] if not is_healthy else None,
        "active_area_pct": overlays["active_area_pct"],
        "inference_mode": "pytorch_backend",
        "report": report,
    }
