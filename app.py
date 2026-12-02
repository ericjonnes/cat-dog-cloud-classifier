"""Flask API and static web client for the trained cat/dog CNN."""

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from inference import InvalidImage, prepare_image

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/cat_dog.keras"))
MAX_UPLOAD_BYTES = 3 * 1024 * 1024


def create_app(model=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    def get_model():
        nonlocal model
        if model is None:
            from tensorflow.keras.models import load_model
            model = load_model(MODEL_PATH, compile=False)
        return model

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        if not MODEL_PATH.is_file() and model is None:
            return jsonify(error="Model file is missing."), 503
        return jsonify(status="ok")

    @app.post("/api/predict")
    def predict():
        uploaded = request.files.get("image")
        if uploaded is None:
            return jsonify(error="Send an image in the 'image' form field."), 400
        if uploaded.mimetype not in ("image/jpeg", "image/png", "image/webp"):
            return jsonify(error="Upload a JPEG, PNG, or WebP image."), 400
        try:
            batch = prepare_image(uploaded.read(MAX_UPLOAD_BYTES + 1))
        except InvalidImage as exc:
            return jsonify(error=str(exc)), 400
        if uploaded.stream.read(1):
            return jsonify(error="Image is too large (3 MB maximum)."), 413
        try:
            probability_dog = float(get_model().predict(batch, verbose=0)[0][0])
        except (FileNotFoundError, OSError):
            app.logger.exception("Could not load model")
            return jsonify(error="The classifier is currently unavailable."), 503
        label = "dog" if probability_dog >= 0.5 else "cat"
        return jsonify(label=label, confidence=round(
            probability_dog if label == "dog" else 1 - probability_dog, 4
        ))

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="Image is too large (3 MB maximum)."), 413

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
