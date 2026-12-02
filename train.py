"""Train, evaluate, and save a CNN using salader/dogsvscats on Kaggle."""

import argparse
import json
from pathlib import Path

import tensorflow as tf

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42


def dataset(directory: Path, *, split=None, subset=None, shuffle=True):
    options = dict(
        labels="inferred", label_mode="binary", class_names=["cats", "dogs"],
        image_size=IMAGE_SIZE, crop_to_aspect_ratio=True,
        batch_size=BATCH_SIZE, shuffle=shuffle, seed=SEED,
    )
    if split is not None:
        options.update(validation_split=split, subset=subset)
    return tf.keras.utils.image_dataset_from_directory(directory, **options)


def build_model():
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1.0 / 255.0),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dropout(0.4), layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"), help="Extracted Kaggle dataset root")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("models/cat_dog.keras"))
    args = parser.parse_args()
    train_dir, test_dir = args.data / "train", args.data / "test"
    for directory in (train_dir, test_dir):
        if not (directory / "cats").is_dir() or not (directory / "dogs").is_dir():
            parser.error(f"Expected {directory}/cats and {directory}/dogs")
    training = dataset(train_dir, split=0.2, subset="training")
    validation = dataset(train_dir, split=0.2, subset="validation")
    test = dataset(test_dir, shuffle=False)
    # The network contains Rescaling; the service passes raw RGB values too.
    training = training.prefetch(tf.data.AUTOTUNE)
    validation = validation.prefetch(tf.data.AUTOTUNE)
    test = test.prefetch(tf.data.AUTOTUNE)
    model = build_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(args.output, monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(training, validation_data=validation, epochs=args.epochs,
                        callbacks=callbacks, verbose=2)
    # Persist the best validation weights that the checkpoint saved.
    model = tf.keras.models.load_model(args.output)
    loss, accuracy = model.evaluate(test, verbose=0)
    # Keep the submitted/deployed model small: inference needs weights, not optimizer state.
    tf.keras.models.load_model(args.output, compile=False).save(args.output)
    metrics = {"test_loss": float(loss), "test_accuracy": float(accuracy),
               "epochs_run": len(history.history["loss"]),
               "class_mapping": {"cat": 0, "dog": 1}}
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
