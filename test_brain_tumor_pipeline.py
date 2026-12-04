"""Automated unittest suite for dataset splitting (no data leakage),
BrainTumorCNN model & checkpointing, real PyTorch Grad-CAM hooks,
evaluation metrics integrity, and Flask inference API endpoints.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from app import create_app
from dataset import (
    CLASS_NAMES,
    IMAGE_SIZE,
    generate_synthetic_mri_dataset,
    load_and_split_dataset,
)
from gradcam import GradCAM, analyze_pil_image
from model import BrainTumorCNN, load_checkpoint, save_checkpoint
from train import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, MEDICAL_DISCLAIMER


PROJECT_ROOT = Path(__file__).resolve().parent


class BrainTumorPipelineTests(unittest.TestCase):
    def test_stratified_split_has_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = generate_synthetic_mri_dataset(
                Path(tmpdir) / "bench",
                samples_per_class=20,
                seed=123,
            )
            train_recs, val_recs, test_recs, _ = load_and_split_dataset(
                data_dir,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=123,
            )
            self.assertEqual(len(train_recs) + len(val_recs) + len(test_recs), 80)
            self.assertEqual(len(test_recs), 12)
            self.assertEqual(len(val_recs), 12)

            train_paths = {r.path.resolve() for r in train_recs}
            val_paths = {r.path.resolve() for r in val_recs}
            test_paths = {r.path.resolve() for r in test_recs}
            self.assertFalse(train_paths & val_paths)
            self.assertFalse(train_paths & test_paths)
            self.assertFalse(val_paths & test_paths)

            # Verify every class is represented in each split
            for split_recs in (train_recs, val_recs, test_recs):
                present = {r.class_name for r in split_recs}
                self.assertEqual(present, set(CLASS_NAMES))

    def test_model_checkpoint_roundtrip_and_gradcam_hooks(self) -> None:
        model = BrainTumorCNN(num_classes=len(CLASS_NAMES))
        x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, len(CLASS_NAMES)))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_cnn.pth"
            save_checkpoint(model, ckpt_path, metadata={"epoch": 1})
            reloaded, ckpt = load_checkpoint(ckpt_path)
            self.assertEqual(ckpt["class_names"], list(CLASS_NAMES))

            gradcam = GradCAM(reloaded)
            try:
                single = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
                cam_out = gradcam.generate(single, output_size=(256, 256))
                heatmap = cam_out["heatmap"]
                self.assertEqual(heatmap.shape, (256, 256))
                self.assertGreaterEqual(float(heatmap.min()), 0.0)
                self.assertLessEqual(float(heatmap.max()), 1.0)
                self.assertAlmostEqual(sum(cam_out["probabilities"].values()), 1.0, places=4)

                dummy_img = Image.fromarray(np.full((128, 128, 3), 90, dtype=np.uint8))
                analysis = analyze_pil_image(reloaded, gradcam, dummy_img, filename="dummy.png")
                self.assertIn(analysis["class_key"], CLASS_NAMES)
                self.assertIn("RESEARCH PROTOTYPE DISCLAIMER", analysis["report"])
            finally:
                gradcam.remove_hooks()

    def test_trained_artifacts_and_flask_endpoints(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Expected trained weights models/brain_tumor_cnn.pth")
        self.assertTrue(DEFAULT_METRICS_PATH.exists(), "Expected evaluation_metrics.json")

        metrics = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
        test_eval = metrics["test_evaluation"]
        self.assertGreaterEqual(test_eval["test_accuracy"], 0.70)
        self.assertIn("confusion_matrix", test_eval)
        cm = test_eval["confusion_matrix"]["matrix"]
        self.assertEqual(len(cm), 4)
        self.assertEqual(sum(sum(row) for row in cm), metrics["dataset"]["splits"]["test"]["total"])
        for cls in CLASS_NAMES:
            cls_stats = test_eval["per_class"][cls]
            for metric_key in ("precision", "recall", "f1_score", "support"):
                self.assertIn(metric_key, cls_stats)
        self.assertEqual(metrics["medical_disclaimer"], MEDICAL_DISCLAIMER)

        client = create_app(
            checkpoint_path=DEFAULT_MODEL_PATH,
            metrics_path=DEFAULT_METRICS_PATH,
        ).test_client()

        with client.get("/") as home_resp:
            self.assertEqual(home_resp.status_code, 200)

        health_resp = client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertTrue(health_resp.get_json()["model_loaded"])

        metrics_resp = client.get("/api/metrics")
        self.assertEqual(metrics_resp.status_code, 200)
        self.assertIn("test_evaluation", metrics_resp.get_json())

        # Valid image upload inference + Grad-CAM
        sample_img = PROJECT_ROOT / "samples" / "pituitary.png"
        self.assertTrue(sample_img.exists(), "Expected exported test sample samples/pituitary.png")
        img_bytes = sample_img.read_bytes()
        analyze_resp = client.post(
            "/api/analyze",
            data={"file": (io.BytesIO(img_bytes), "pituitary.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(analyze_resp.status_code, 200)
        payload = analyze_resp.get_json()
        self.assertEqual(payload["inference_mode"], "pytorch_backend")
        self.assertIn("probabilities", payload)
        self.assertAlmostEqual(sum(payload["probabilities"].values()), 100.0, delta=0.5)
        self.assertEqual(payload["disclaimer"], MEDICAL_DISCLAIMER)
        if payload["class_key"] != "notumor":
            self.assertTrue(payload["gradcam_overlay_png"].startswith("data:image/png;base64,"))

        # Reject invalid / corrupted upload cleanly
        bad_resp = client.post(
            "/api/analyze",
            data={"file": (io.BytesIO(b"not-an-image"), "bad.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
