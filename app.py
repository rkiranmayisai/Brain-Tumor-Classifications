"""Flask REST API and static frontend server for NeuroScan AI.

Loads the trained PyTorch BrainTumorCNN checkpoint (`models/brain_tumor_cnn.pth`),
runs real inference and PyTorch hook-based Grad-CAM on uploaded MRI images, and
exposes evaluated test metrics (`evaluation_metrics.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
import torch

from gradcam import GradCAM, analyze_pil_image
from model import load_checkpoint
from train import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, MEDICAL_DISCLAIMER


BASE_DIR = Path(__file__).resolve().parent


def create_app(
    checkpoint_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> Flask:
    flask_app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")
    CORS(flask_app)

    ckpt_file = Path(checkpoint_path)
    metrics_file = Path(metrics_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not ckpt_file.exists():
        raise FileNotFoundError(
            f"Trained model weights not found at {ckpt_file}. Run `python train.py` first."
        )

    model, ckpt_meta = load_checkpoint(ckpt_file, device=device)
    infer_lock = threading.Lock()
    gradcam = GradCAM(model)

    @flask_app.route("/")
    def index():
        return send_from_directory(str(BASE_DIR), "index.html")

    @flask_app.route("/api/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "architecture": ckpt_meta.get("architecture", "BrainTumorCNN"),
                "device": str(device),
                "classes": ckpt_meta.get("class_names", []),
                "disclaimer": MEDICAL_DISCLAIMER,
            }
        )

    @flask_app.route("/api/metrics", methods=["GET"])
    def metrics():
        if not metrics_file.exists():
            return jsonify({"error": "evaluation_metrics.json not found; run python train.py"}), 404
        payload: dict[str, Any] = json.loads(metrics_file.read_text(encoding="utf-8"))
        return jsonify(payload)

    @flask_app.route("/api/analyze", methods=["POST"])
    def analyze():
        if "file" not in request.files:
            return jsonify({"error": "Missing uploaded file under form field 'file'."}), 400
        upload = request.files["file"]
        if not upload.filename:
            return jsonify({"error": "Uploaded file has an empty filename."}), 400

        try:
            with Image.open(upload.stream) as pil_img:
                rgb_img = pil_img.convert("RGB")
        except (UnidentifiedImageError, OSError):
            return jsonify(
                {"error": "Unsupported or corrupted image file. Upload PNG, JPG, JPEG, BMP, or WEBP."}
            ), 400

        with infer_lock:
            result = analyze_pil_image(
                model,
                gradcam,
                rgb_img,
                filename=upload.filename,
                device=device,
            )

        result["disclaimer"] = MEDICAL_DISCLAIMER
        return jsonify(result)

    return flask_app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=False)
