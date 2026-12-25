"""Transfer-learning training pipeline (MobileNetV2 / EfficientNetB0) with clean splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plant_classifier.calibration import CalibrationProfile, fit_temperature, save_calibration


@dataclass(slots=True)
class TrainConfig:
    data_dir: Path
    output_dir: Path = Path("model")
    assets_dir: Path = Path("assets")
    backbone: str = "mobilenet_v2"
    img_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    warmup_epochs: int = 8
    finetune_epochs: int = 12
    learning_rate: float = 1e-3
    finetune_lr: float = 1e-4
    label_smoothing: float = 0.05
    validation_split: float = 0.2
    seed: int = 42


def train_transfer_model(cfg: TrainConfig) -> dict[str, object]:
    """Train a two-stage transfer-learning classifier with unaugmented validation."""
    import tensorflow as tf

    train_root = cfg.data_dir / "train" if (cfg.data_dir / "train").exists() else cfg.data_dir
    if not train_root.exists():
        raise FileNotFoundError(f"Training directory not found: {train_root}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_root,
        validation_split=cfg.validation_split,
        subset="training",
        seed=cfg.seed,
        image_size=cfg.img_size,
        batch_size=cfg.batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_root,
        validation_split=cfg.validation_split,
        subset="validation",
        seed=cfg.seed,
        image_size=cfg.img_size,
        batch_size=cfg.batch_size,
        label_mode="categorical",
    )

    class_names: list[str] = list(train_ds.class_names)
    num_classes = len(class_names)
    autotune = tf.data.AUTOTUNE

    # Apply augmentation strictly on the training stream, keeping validation clean
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="train_augmentation",
    )
    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)

    train_ds = train_ds.map(
        lambda x, y: (rescale(augmentation(x, training=True)), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    val_ds = val_ds.map(
        lambda x, y: (rescale(x), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)

    inputs = tf.keras.Input(shape=(*cfg.img_size, 3))
    # Map [0, 1] inputs to [-1, 1] expected by MobileNetV2 / EfficientNet
    scaled = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)

    if cfg.backbone == "efficientnet_b0":
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_tensor=scaled
        )
    else:
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_tensor=scaled
        )
    base.trainable = False

    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.assets_dir.mkdir(parents=True, exist_ok=True)
    best_keras = cfg.output_dir / "Plant_Disease_Detection.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_keras), monitor="val_accuracy", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.25, patience=2, min_lr=1e-6
        ),
    ]

    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=cfg.label_smoothing
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=cfg.warmup_epochs, callbacks=callbacks)

    # Stage 2: unfreeze upper backbone layers for domain fine-tuning
    base.trainable = True
    freeze_until = int(len(base.layers) * 0.7)
    for layer in base.layers[:freeze_until]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.finetune_lr),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.finetune_epochs,
        callbacks=callbacks,
    )

    h5_path = cfg.output_dir / "Plant_Disease_Detection.h5"
    model.save(h5_path)

    # Fit post-hoc temperature scaling on unaugmented validation split
    val_probs = []
    val_labels = []
    for batch_x, batch_y in val_ds:
        val_probs.append(model.predict(batch_x, verbose=0))
        val_labels.append(batch_y.numpy())
    probs_arr = np.concatenate(val_probs, axis=0)
    labels_arr = np.concatenate(val_labels, axis=0)
    log_probs = np.log(np.clip(probs_arr, 1e-12, 1.0))
    temp, nll_before, nll_after = fit_temperature(log_probs, labels_arr)
    cal_path = save_calibration(
        CalibrationProfile(
            calibrated=True,
            temperature=temp,
            nll_before=nll_before,
            nll_after=nll_after,
            source="validation_split",
        ),
        cfg.output_dir / "calibration.json",
    )

    # Write idx -> class_name mapping matching PlantDiseasePredictor expectations
    idx_map = {str(idx): name for idx, name in enumerate(class_names)}
    indices_path = cfg.assets_dir / "class_indices.json"
    indices_path.write_text(json.dumps(idx_map, indent=2), encoding="utf-8")

    best_val_acc = max(history.history.get("val_accuracy", [0.0]))
    return {
        "keras_model": str(best_keras),
        "h5_model": str(h5_path),
        "calibration": str(cal_path),
        "temperature": round(temp, 4),
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "class_indices": str(indices_path),
        "num_classes": num_classes,
        "best_val_accuracy": round(float(best_val_acc), 4),
    }
