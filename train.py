import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras import mixed_precision
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from hybrid_preprocess import fft_branch_from_rgb, forensic_cues_from_rgb

IMG_SIZE = 224
BATCH_SIZE = 24
EPOCHS_HEAD = 10
EPOCHS_FINE_TUNE = 15
TRAIN_DIR = "Dataset"  # IMPORTANT: parent folder (with FAKE / REAL)
MODEL_PATH = "deepfake_model.keras"


class HybridGenerator(tf.keras.utils.Sequence):
    def __init__(self, base_iterator):
        self.base_iterator = base_iterator

    def __len__(self):
        return len(self.base_iterator)

    def on_epoch_end(self):
        self.base_iterator.on_epoch_end()

    def __getitem__(self, idx):
        rgb_batch, y = self.base_iterator[idx]
        rgb_batch = rgb_batch.astype(np.float32)

        fft = fft_branch_from_rgb(rgb_batch)
        cues = forensic_cues_from_rgb(rgb_batch)

        return {"rgb_input": rgb_batch, "fft_input": fft, "cue_input": cues}, y


class CappedSequence(tf.keras.utils.Sequence):
    """Use only the first N batches per epoch (faster demo / smoke test)."""

    def __init__(self, inner: HybridGenerator, max_batches: int):
        self.inner = inner
        self.max_batches = max_batches

    def __len__(self):
        return min(len(self.inner), self.max_batches)

    def __getitem__(self, idx):
        return self.inner[idx]

    def on_epoch_end(self):
        self.inner.on_epoch_end()


def parse_args():
    p = argparse.ArgumentParser(
        description="Train hybrid Real/Fake model. Use --demo for a fast run before presenting."
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Fast defaults: 2 head epochs, no fine-tune, cap train/val batches, larger batch, "
        "mixed precision if a GPU is visible, BinaryCrossentropy for stable loss.",
    )
    p.add_argument("--train-dir", default=TRAIN_DIR, help="Dataset root with class subfolders")
    p.add_argument("--model-path", default=MODEL_PATH, help="Where to save best Keras model")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    p.add_argument("--epochs-head", type=int, default=None, help="Stage 1 epochs")
    p.add_argument("--epochs-fine", type=int, default=None, help="Stage 2 extra epochs (0 = skip)")
    p.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Cap training steps per epoch (each epoch sees only this many batches)",
    )
    p.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Cap validation steps per epoch (faster val during training)",
    )
    p.add_argument(
        "--no-mixed-precision",
        action="store_true",
        help="Disable mixed_float16 even in --demo",
    )
    p.add_argument(
        "--validation-split",
        type=float,
        default=None,
        help="Fraction held out for validation (default 0.2; demo uses 0.15 for slightly more train/batch)",
    )
    args = p.parse_args()

    if args.demo:
        if args.batch_size is None:
            args.batch_size = 48
        if args.epochs_head is None:
            args.epochs_head = 2
        if args.epochs_fine is None:
            args.epochs_fine = 0
        if args.max_train_batches is None:
            args.max_train_batches = 200
        if args.max_val_batches is None:
            args.max_val_batches = 80
        if args.validation_split is None:
            args.validation_split = 0.15
    else:
        if args.batch_size is None:
            args.batch_size = BATCH_SIZE
        if args.epochs_head is None:
            args.epochs_head = EPOCHS_HEAD
        if args.epochs_fine is None:
            args.epochs_fine = EPOCHS_FINE_TUNE
        if args.validation_split is None:
            args.validation_split = 0.2

    return args


def main():
    args = parse_args()
    batch_size = args.batch_size
    val_split = args.validation_split

    use_mp = (
        args.demo
        and not args.no_mixed_precision
        and bool(tf.config.list_physical_devices("GPU"))
    )
    if use_mp:
        mixed_precision.set_global_policy("mixed_float16")

    if args.demo:
        print(
            "\n=== DEMO MODE: shorter schedule, batch caps, "
            + ("mixed_float16 on GPU" if use_mp else "no GPU — mixed precision off")
            + " ===\n"
        )

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=val_split,
        rotation_range=25,
        zoom_range=0.25,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=val_split)

    train_base = train_datagen.flow_from_directory(
        args.train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="binary",
        subset="training",
    )
    val_base = val_datagen.flow_from_directory(
        args.train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="binary",
        subset="validation",
        shuffle=False,
    )

    train = HybridGenerator(train_base)
    val = HybridGenerator(val_base)
    if args.max_train_batches is not None:
        train = CappedSequence(train, args.max_train_batches)
    if args.max_val_batches is not None:
        val = CappedSequence(val, args.max_val_batches)

    print("Class mapping:", train_base.class_indices)
    print(
        f"Steps per epoch: train={len(train)} (cap={args.max_train_batches}), "
        f"val={len(val)} (cap={args.max_val_batches}), batch_size={batch_size}"
    )

    # =========================
    # MODEL
    # =========================
    rgb_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="rgb_input")
    rgb_backbone = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_tensor=rgb_input,
    )
    rgb_backbone.trainable = False

    rgb_feat = tf.keras.layers.GlobalAveragePooling2D()(rgb_backbone.output)
    rgb_feat = tf.keras.layers.Dense(256, activation="relu")(rgb_feat)
    rgb_feat = tf.keras.layers.Dropout(0.4)(rgb_feat)

    fft_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="fft_input")
    f = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(fft_input)
    f = tf.keras.layers.MaxPool2D()(f)
    f = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(f)
    f = tf.keras.layers.MaxPool2D()(f)
    f = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(f)
    f = tf.keras.layers.GlobalAveragePooling2D()(f)
    f = tf.keras.layers.Dense(128, activation="relu")(f)
    f = tf.keras.layers.Dropout(0.4)(f)

    cue_input = tf.keras.Input(shape=(5,), name="cue_input")
    c = tf.keras.layers.Dense(64, activation="relu")(cue_input)
    c = tf.keras.layers.Dense(64, activation="relu")(c)
    c = tf.keras.layers.Dropout(0.3)(c)

    fusion = tf.keras.layers.Concatenate()([rgb_feat * 0.5, f * 1.0, c * 1.5])
    fusion = tf.keras.layers.Dense(128, activation="relu")(fusion)
    fusion = tf.keras.layers.Dropout(0.4)(fusion)
    # float32 head avoids numeric issues with mixed precision + sigmoid
    output = tf.keras.layers.Dense(1, activation="sigmoid", dtype="float32")(fusion)

    model = tf.keras.Model(inputs=[rgb_input, fft_input, cue_input], outputs=output)

    es_patience = 2 if args.demo else 5
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=es_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            args.model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1 if args.demo else 2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    class_weight = {0: 1.0, 1: 2.0}
    loss = (
        tf.keras.losses.BinaryCrossentropy()
        if args.demo
        else tf.keras.losses.BinaryFocalCrossentropy()
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=2e-4)
    if use_mp:
        optimizer = mixed_precision.LossScaleOptimizer(optimizer)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    print("\nStage 1/2: training hybrid head...")
    history_1 = model.fit(
        train,
        validation_data=val,
        epochs=args.epochs_head,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    if args.epochs_fine > 0:
        rgb_backbone.trainable = True
        for layer in rgb_backbone.layers[:-50]:
            layer.trainable = False

        optimizer2 = tf.keras.optimizers.Adam(learning_rate=3e-5)
        if use_mp:
            optimizer2 = mixed_precision.LossScaleOptimizer(optimizer2)

        model.compile(
            optimizer=optimizer2,
            loss=loss,
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )

        print("\nStage 2/2: fine-tuning hybrid model...")
        initial_epoch = len(history_1.history["loss"])
        model.fit(
            train,
            validation_data=val,
            epochs=initial_epoch + args.epochs_fine,
            initial_epoch=initial_epoch,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        print("\nStage 2/2: skipped (--epochs-fine 0 or demo default).")

    model = tf.keras.models.load_model(args.model_path)
    metrics = model.evaluate(val, verbose=0)

    print("\n✅ Hybrid model trained successfully!")
    for name, value in zip(model.metrics_names, metrics):
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
