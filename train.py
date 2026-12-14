"""Train a small CNN on PlantVillage's folder-per-class color images.

Expected dataset path: data/PlantVillage-Dataset/raw/color/<class_name>/*
Exact duplicate files are grouped together before stratified splitting so
identical images cannot land in both train and evaluation partitions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

IMAGE_SIZE = (160, 160)
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def discover_images(root: Path):
    samples = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                samples.append((path, class_dir.name))
    if not samples:
        raise SystemExit(f"No images found under {root}. Check the dataset path.")
    return samples


def split_by_class_and_hash(samples):
    """70/15/15 split, retaining exact duplicate files in one partition."""
    grouped = defaultdict(lambda: defaultdict(list))
    for path, label in tqdm(samples, desc="Hashing images"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        grouped[label][digest].append(str(path.resolve()))
    rng = random.Random(SEED)
    splits = {"train": [], "validation": [], "test": []}
    for label, groups in sorted(grouped.items()):
        hashes = list(groups)
        rng.shuffle(hashes)
        n = len(hashes)
        n_train = max(1, int(n * .70))
        n_val = max(1, int(n * .15))
        if n_train + n_val >= n:
            n_train, n_val = max(1, n - 2), 1
        if n < 3:
            raise SystemExit(f"Class {label!r} has fewer than 3 unique images.")
        buckets = {"train": hashes[:n_train], "validation": hashes[n_train:n_train+n_val], "test": hashes[n_train+n_val:]}
        for split, hash_list in buckets.items():
            for digest in hash_list:
                splits[split].extend((p, label, digest) for p in groups[digest])
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def select_balanced_subset(splits, max_per_class):
    """Select a quick, balanced subset while keeping each hash in its split."""
    if max_per_class <= 0:
        return splits
    by_class = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for split, rows in splits.items():
        for path, label, digest in rows:
            by_class[label][split][digest].append((path, label, digest))
    selected = {"train": [], "validation": [], "test": []}
    quotas = {"train": int(max_per_class * .70),
              "validation": int(max_per_class * .15)}
    quotas["test"] = max_per_class - quotas["train"] - quotas["validation"]
    rng = random.Random(SEED)
    for label, partitions in sorted(by_class.items()):
        for split in selected:
            hashes = list(partitions[split])
            rng.shuffle(hashes)
            for digest in hashes[:quotas[split]]:
                selected[split].extend(partitions[split][digest])
    # A small number of images in PlantVillage are truncated/corrupt JPEGs.
    # Validate the selected files up front so TensorFlow won't abort mid-epoch.
    clean = {split: [] for split in selected}
    checked = {}
    skipped = set()
    for split, rows in selected.items():
        for row in rows:
            path, _, digest = row
            if digest not in checked:
                try:
                    with Image.open(path) as image:
                        image.load()
                    checked[digest] = True
                except Exception:
                    checked[digest] = False
                    skipped.add(digest)
            if checked[digest]:
                clean[split].append(row)
    if skipped:
        print(f"Skipped {len(skipped)} damaged image group(s).")
    return clean


def make_dataset(rows, class_to_id, training=False, batch_size=32):
    paths = [r[0] for r in rows]
    labels = [class_to_id[r[1]] for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(rows), 12000), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return tf.cast(image, tf.float32), label

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(.08),
            tf.keras.layers.RandomZoom(.12),
        ], name="augmentation")
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(class_count):
    inputs = tf.keras.Input((*IMAGE_SIZE, 3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(.15)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(192, activation="relu")(x)
    x = tf.keras.layers.Dropout(.35)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="leaflens_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/PlantVillage-Dataset/raw/color"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-images-per-class", type=int, default=150,
                        help="Unique-image cap per class for faster CPU training; use 0 for all images.")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)
    manifest_path = artifacts / "split_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits = {split: [(row["path"], row["label"], row["sha256"]) for row in manifest[split]]
                  for split in ("train", "validation", "test")}
        if any(not Path(path).is_file() for rows in splits.values() for path, _, _ in rows):
            raise SystemExit("Saved split manifest points to missing images. Remove artifacts/split_manifest.json and retry.")
        print(f"Reusing saved split manifest: {manifest_path}")
    else:
        samples = discover_images(args.data)
        splits = split_by_class_and_hash(samples)
        manifest = {split: [{"path": p, "label": label, "sha256": digest} for p, label, digest in rows]
                    for split, rows in splits.items()}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    classes = sorted({label for rows in splits.values() for _, label, _ in rows})
    class_to_id = {name: i for i, name in enumerate(classes)}
    splits = select_balanced_subset(splits, args.max_images_per_class)
    training_manifest = {split: [{"path": p, "label": label, "sha256": digest}
                                for p, label, digest in rows]
                        for split, rows in splits.items()}
    (artifacts / "training_manifest.json").write_text(json.dumps(training_manifest, indent=2), encoding="utf-8")
    print("Split sizes:", {key: len(value) for key, value in splits.items()})
    print("Classes:", len(classes))
    train_ds = make_dataset(splits["train"], class_to_id, training=True, batch_size=args.batch_size)
    val_ds = make_dataset(splits["validation"], class_to_id, batch_size=args.batch_size)
    test_ds = make_dataset(splits["test"], class_to_id, batch_size=args.batch_size)
    model = build_model(len(classes))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(artifacts / "leaflens_cnn.keras"), monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=.4, min_lr=1e-6),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    best = tf.keras.models.load_model(artifacts / "leaflens_cnn.keras")
    loss, accuracy = best.evaluate(test_ds, verbose=0)
    probabilities = best.predict(test_ds, verbose=0)
    truth = np.concatenate([labels.numpy() for _, labels in test_ds])
    predictions = probabilities.argmax(axis=1)
    report = classification_report(truth, predictions, labels=list(range(len(classes))),
                                   target_names=classes, output_dict=True, zero_division=0)
    summary = {"test_loss": float(loss), "test_accuracy": float(accuracy),
               "classification_report": report,
               "confusion_matrix": confusion_matrix(truth, predictions).tolist(),
               "split_counts": {key: len(value) for key, value in splits.items()},
               "unique_hashes_per_split": {key: len({r[2] for r in value}) for key, value in splits.items()},
               "classes": classes}
    (artifacts / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (artifacts / "labels.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    print(f"Held-out test accuracy: {accuracy:.3%}. Metrics saved to {artifacts / 'metrics.json'}")


if __name__ == "__main__":
    main()
