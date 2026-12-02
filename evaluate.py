"""Evaluate a saved checkpoint, then remove optimizer state for deployment."""

import json
import os
from pathlib import Path

import tensorflow as tf

from train import dataset

MODEL = Path("models/cat_dog.keras")
TEST = Path("data/catsvsdogs/test")


def main():
    if not MODEL.is_file():
        raise SystemExit(f"Missing checkpoint: {MODEL}")
    test = dataset(TEST, shuffle=False).prefetch(tf.data.AUTOTUNE)
    model = tf.keras.models.load_model(MODEL, compile=False)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    loss, accuracy = model.evaluate(test, verbose=2)
    metrics_path = MODEL.with_suffix(".json")
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics.update(test_loss=float(loss), test_accuracy=float(accuracy),
                   class_mapping={"cat": 0, "dog": 1})
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    inference_model = tf.keras.models.load_model(MODEL, compile=False)
    temporary = MODEL.with_name("cat_dog_compact.keras")
    inference_model.save(temporary)
    os.replace(temporary, MODEL)
    print(json.dumps(metrics, indent=2))
    print(f"Saved inference model: {MODEL} ({MODEL.stat().st_size / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    main()
