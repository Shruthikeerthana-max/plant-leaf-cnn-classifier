from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "leaflens_cnn.keras"
LABELS_PATH = ROOT / "artifacts" / "labels.json"
IMAGE_SIZE = (160, 160)
MAX_BYTES = 10 * 1024 * 1024
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
model = None
labels = None
if MODEL_PATH.exists() and LABELS_PATH.exists():
    model = tf.keras.models.load_model(MODEL_PATH)
    import json
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/<path:name>")
def static_file(name):
    return send_from_directory(ROOT, name)


@app.get("/api/status")
def status():
    return jsonify({"model_ready": model is not None, "classes": len(labels) if labels else 0})


@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify({"error": "CNN model not trained yet. Follow README instructions to prepare data and train."}), 503
    if "image" not in request.files:
        return jsonify({"error": "Choose a leaf image first."}), 400
    try:
        image = Image.open(request.files["image"].stream).convert("RGB").resize(IMAGE_SIZE)
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "That file could not be read as an image."}), 400
    values = np.asarray(image, dtype=np.float32)[None, ...]
    scores = model.predict(values, verbose=0)[0]
    top = int(np.argmax(scores))
    confidence = float(scores[top])
    if confidence < 0.55:
        return jsonify({"recognized": False, "confidence": confidence,
                        "message": "The model is uncertain. Try a clear photo of a leaf from a supported plant."})
    order = np.argsort(scores)[::-1][:3]
    return jsonify({"recognized": True, "label": labels[top], "confidence": confidence,
                    "top_predictions": [{"label": labels[int(i)], "confidence": float(scores[i])} for i in order],
                    "message": "Screening result only. This model was trained on PlantVillage images and may not generalize to field photos."})


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Image must be 10 MB or smaller."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
