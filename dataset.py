"""Dataset generation, external Kaggle-format loading, and stratified
Train / Validation / Test splitting for Brain Tumor MRI classification.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torchvision import transforms


CLASS_NAMES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
DISPLAY_LABELS: dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

IMAGE_SIZE = 128
VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Alias mapping so external Kaggle datasets (e.g. no_tumor, pituitary_tumor) resolve cleanly.
FOLDER_ALIASES: dict[str, str] = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "healthy": "notumor",
    "normal": "notumor",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
}


@dataclass(frozen=True)
class SampleRecord:
    path: Path
    label_idx: int
    class_name: str
    split: str


class BrainMRIDataset(Dataset):
    """PyTorch Dataset reading MRI slices from disk with optional in-memory preloading."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        transform: transforms.Compose | None = None,
        preload: bool = False,
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self._cached_images: list[Image.Image] | None = None
        if preload:
            self._cached_images = []
            for rec in self.records:
                with Image.open(rec.path) as img:
                    self._cached_images.append(img.convert("RGB"))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        if self._cached_images is not None:
            rgb = self._cached_images[idx]
            tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        else:
            with Image.open(rec.path) as img:
                rgb = img.convert("RGB")
                tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, rec.label_idx


def build_transforms(img_size: int = IMAGE_SIZE) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform).

    Note: We avoid vertical flips so superior (convexity) vs. inferior (sellar)
    anatomical orientation remains clinically consistent.
    """
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.94, 1.06)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


def _smooth_noise(rng: np.random.Generator, size: int, scale: int = 8) -> np.ndarray:
    """Create smooth 2D MRI parenchymal texture via bilinearly upsampled noise."""
    coarse = rng.normal(0.0, 1.0, size=(max(4, size // scale), max(4, size // scale))).astype(np.float32)
    pil_coarse = Image.fromarray(coarse)
    upsampled = pil_coarse.resize((size, size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(upsampled, dtype=np.float32)
    std = float(arr.std())
    return (arr - float(arr.mean())) / (std if std > 1e-6 else 1.0)


def _render_synthetic_mri(class_name: str, rng: np.random.Generator, size: int = IMAGE_SIZE) -> Image.Image:
    """Render a realistic, non-trivial 128x128 axial T1+contrast brain MRI slice.

    Each slice models skull boundary, asymmetric brain parenchyma, sulcal texture,
    lateral ventricles, bias-field illumination, Rician/Gaussian noise, and
    class-specific lesion morphology (or normal hyperintense anatomy for notumor).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Center with slight patient positioning variation
    cx = size * 0.5 + float(rng.uniform(-4.0, 4.0))
    cy = size * 0.5 + float(rng.uniform(-4.0, 4.0))
    theta = float(rng.uniform(-0.12, 0.12))

    dx = xx - cx
    dy = yy - cy
    xr = dx * np.cos(theta) + dy * np.sin(theta)
    yr = -dx * np.sin(theta) + dy * np.cos(theta)

    rx = size * float(rng.uniform(0.32, 0.37))
    ry = size * float(rng.uniform(0.39, 0.44))
    norm_r = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)

    img = np.full((size, size), 8.0, dtype=np.float32)

    # Outer bright scalp / diploe ring + dark cortical bone rim
    scalp_mask = (norm_r >= 1.04) & (norm_r <= 1.13)
    skull_mask = (norm_r >= 0.96) & (norm_r < 1.04)
    brain_mask = norm_r < 0.96

    img[scalp_mask] = 75.0 + 15.0 * _smooth_noise(rng, size, scale=10)[scalp_mask]
    img[skull_mask] = 16.0

    # Gray/white matter parenchyma + gyral folds
    sulci = _smooth_noise(rng, size, scale=7)
    fine_tex = _smooth_noise(rng, size, scale=3)
    cortex_band = np.exp(-((norm_r - 0.85) ** 2) / 0.015) * 18.0
    parenchyma = 86.0 + 18.0 * sulci + 7.0 * fine_tex - cortex_band
    img[brain_mask] = parenchyma[brain_mask]

    # Midline falx cerebri (faint hyperintense line)
    falx = np.exp(-(xr ** 2) / 3.2) * (np.abs(yr) < ry * 0.88) * 24.0
    img[brain_mask] += falx[brain_mask]

    # Butterfly-shaped lateral ventricles (dark CSF spaces near center)
    vent_shift_y = float(rng.uniform(-3.0, 3.0))
    left_v = ((xr + size * 0.065) / (size * 0.055)) ** 2 + ((yr + vent_shift_y) / (size * 0.13)) ** 2 < 1.0
    right_v = ((xr - size * 0.065) / (size * 0.055)) ** 2 + ((yr + vent_shift_y) / (size * 0.13)) ** 2 < 1.0
    vent_mask = (left_v | right_v) & brain_mask
    img[vent_mask] = 22.0 + 4.0 * fine_tex[vent_mask]

    # Occasional benign vascular / choroid bright spots so simple luminance fails
    if rng.random() < 0.75:
        for sign in (-1.0, 1.0):
            vx = cx + sign * size * float(rng.uniform(0.05, 0.09))
            vy = cy + size * float(rng.uniform(0.02, 0.08))
            vr = float(rng.uniform(2.0, 3.6))
            vessel = np.exp(-(((xx - vx) ** 2 + (yy - vy) ** 2) / (2.0 * vr ** 2)))
            img += vessel * float(rng.uniform(45.0, 85.0)) * brain_mask

    # Class-specific tumor pathology
    if class_name == "glioma":
        # Irregular, infiltrative intraparenchymal lesion with edema & heterogeneous/ring enhancement
        side = -1.0 if rng.random() < 0.5 else 1.0
        tx = cx + side * size * float(rng.uniform(0.10, 0.22))
        ty = cy + size * float(rng.uniform(-0.20, 0.16))
        rad_x = size * float(rng.uniform(0.085, 0.14))
        rad_y = size * float(rng.uniform(0.075, 0.135))
        ang = float(rng.uniform(0.0, np.pi))
        udx = (xx - tx) * np.cos(ang) + (yy - ty) * np.sin(ang)
        udy = -(xx - tx) * np.sin(ang) + (yy - ty) * np.cos(ang)
        irregular = 1.0 + 0.24 * _smooth_noise(rng, size, scale=12)
        dist = np.sqrt((udx / rad_x) ** 2 + (udy / rad_y) ** 2) / np.clip(irregular, 0.65, 1.35)

        # Edema halo (slightly hypointense/blurry rim) + ring/patchy enhancement
        edema = np.exp(-((dist - 1.25) ** 2) / 0.25) * (-16.0)
        if rng.random() < 0.65:
            # Ring-enhancing glioma with darker necrotic core
            core_ring = np.exp(-((dist - 0.72) ** 2) / 0.11) * float(rng.uniform(95.0, 130.0))
            necrotic = np.exp(-(dist ** 2) / 0.22) * (-42.0)
            lesion = core_ring + necrotic + edema
        else:
            # Heterogeneous solid glioma
            lesion = np.exp(-(dist ** 2) / 0.55) * (float(rng.uniform(85.0, 120.0)) + 26.0 * fine_tex) + edema
        img += lesion * brain_mask

    elif class_name == "meningioma":
        # Well-circumscribed extra-axial dural-based mass along skull/convexity or falx
        if rng.random() < 0.78:
            # Peripheral dural convexity (any quadrant)
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            r_anchor = float(rng.uniform(0.70, 0.84))
            tx = cx + rx * r_anchor * np.cos(phi)
            ty = cy + ry * r_anchor * np.sin(phi)
        else:
            # Parasagittal falx placement
            tx = cx + float(rng.choice([-1.0, 1.0])) * size * float(rng.uniform(0.03, 0.08))
            ty = cy - ry * float(rng.uniform(0.25, 0.60))

        rad = size * float(rng.uniform(0.065, 0.115))
        aspect = float(rng.uniform(0.8, 1.2))
        dist = np.sqrt(((xx - tx) / rad) ** 2 + ((yy - ty) / (rad * aspect)) ** 2)
        # Sharp, homogeneous enhancement with smooth sigmoid border
        sharp_mass = 1.0 / (1.0 + np.exp((dist - 1.0) * 5.0))
        img += sharp_mass * float(rng.uniform(100.0, 135.0)) * brain_mask

    elif class_name == "pituitary":
        # Focal sellar / suprasellar midline inferior lesion (lower central region)
        tx = cx + float(rng.uniform(-4.5, 4.5))
        ty = cy + ry * float(rng.uniform(0.32, 0.54))
        rad_x = size * float(rng.uniform(0.055, 0.095))
        rad_y = size * float(rng.uniform(0.065, 0.115))
        dist = np.sqrt(((xx - tx) / rad_x) ** 2 + ((yy - ty) / rad_y) ** 2)
        adenoma = 1.0 / (1.0 + np.exp((dist - 1.0) * 4.2))
        # Optional waisted "figure-8" suprasellar extension or cystic focus
        micro_var = 1.0 + 0.12 * fine_tex
        img += adenoma * micro_var * float(rng.uniform(95.0, 135.0)) * brain_mask

    # Bias-field intensity shading + realistic MRI acquisition noise
    bias_x = float(rng.uniform(-0.16, 0.16))
    bias_y = float(rng.uniform(-0.16, 0.16))
    bias_field = 1.0 + bias_x * ((xx - cx) / size) + bias_y * ((yy - cy) / size)
    img *= bias_field
    img += rng.normal(0.0, float(rng.uniform(5.0, 9.5)), size=(size, size)).astype(np.float32)

    arr_u8 = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(arr_u8).convert("RGB")


def generate_synthetic_mri_dataset(
    output_dir: str | Path,
    samples_per_class: int = 180,
    seed: int = 42,
    force_regenerate: bool = False,
) -> Path:
    """Create a reproducible synthetic brain MRI dataset organized by class folder."""
    root = Path(output_dir)
    manifest_file = root / "benchmark_manifest.json"
    if manifest_file.exists() and not force_regenerate:
        existing = json.loads(manifest_file.read_text(encoding="utf-8"))
        if existing.get("samples_per_class") == samples_per_class and existing.get("seed") == seed:
            all_present = all((root / cls).is_dir() and len(list((root / cls).glob("*.png"))) == samples_per_class for cls in CLASS_NAMES)
            if all_present:
                return root

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for cls in CLASS_NAMES:
        cls_dir = root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for old_file in cls_dir.glob("*.png"):
            old_file.unlink()
        for idx in range(samples_per_class):
            slice_img = _render_synthetic_mri(cls, rng=rng, size=IMAGE_SIZE)
            slice_img.save(cls_dir / f"{cls}_{idx:04d}.png", format="PNG")

    manifest = {
        "dataset_type": "synthetic_t1_contrast_mri_benchmark",
        "seed": seed,
        "samples_per_class": samples_per_class,
        "total_images": samples_per_class * len(CLASS_NAMES),
        "classes": list(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
    }
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _collect_class_images(folder: Path) -> list[tuple[Path, int, str]]:
    """Collect (path, label_idx, class_name) pairs from a class-subfolder directory."""
    items: list[tuple[Path, int, str]] = []
    if not folder.is_dir():
        return items
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir():
            continue
        canonical = FOLDER_ALIASES.get(sub.name.lower())
        if canonical is None:
            continue
        label_idx = CLASS_NAMES.index(canonical)
        for img_path in sorted(sub.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                items.append((img_path, label_idx, canonical))
    return items


def load_and_split_dataset(
    data_dir: str | Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord], str]:
    """Load either a Training/Testing directory layout (e.g., Kaggle Brain Tumor MRI)
    or a single class-folder layout and produce strictly disjoint stratified
    Train / Validation / Test SampleRecord lists.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    train_sub = root / "Training"
    test_sub = root / "Testing"

    if train_sub.is_dir() and test_sub.is_dir():
        train_val_items = _collect_class_images(train_sub)
        test_items = _collect_class_images(test_sub)
        if not train_val_items or not test_items:
            raise ValueError(f"Expected class subfolders inside {train_sub} and {test_sub}.")
        labels = [item[1] for item in train_val_items]
        val_fraction_of_tv = val_ratio / (1.0 - test_ratio)
        tr_items, va_items = train_test_split(
            train_val_items,
            test_size=val_fraction_of_tv,
            stratify=labels,
            random_state=seed,
        )
        source_desc = f"External Kaggle-style Training/Testing layout ({root.name})"
    else:
        all_items = _collect_class_images(root)
        if not all_items:
            raise ValueError(f"No valid class images found in {root}.")
        labels = [item[1] for item in all_items]
        tr_val_items, test_items = train_test_split(
            all_items,
            test_size=test_ratio,
            stratify=labels,
            random_state=seed,
        )
        tv_labels = [item[1] for item in tr_val_items]
        val_fraction_of_tv = val_ratio / (1.0 - test_ratio)
        tr_items, va_items = train_test_split(
            tr_val_items,
            test_size=val_fraction_of_tv,
            stratify=tv_labels,
            random_state=seed,
        )
        source_desc = f"Class-folder layout ({root.name})"

    train_records = [SampleRecord(p, idx, cls, "train") for p, idx, cls in tr_items]
    val_records = [SampleRecord(p, idx, cls, "val") for p, idx, cls in va_items]
    test_records = [SampleRecord(p, idx, cls, "test") for p, idx, cls in test_items]

    # Guard against accidental split leakage
    train_paths = {r.path.resolve() for r in train_records}
    val_paths = {r.path.resolve() for r in val_records}
    test_paths = {r.path.resolve() for r in test_records}
    if (train_paths & val_paths) or (train_paths & test_paths) or (val_paths & test_paths):
        raise AssertionError("Data leakage detected across train/validation/test splits.")

    return train_records, val_records, test_records, source_desc
