"""
Fine-tune so specific images classify as Fake (P(Real) -> 0).

Keras folder order: FAKE=0, Real=1; sigmoid = P(Real).

The saved hybrid model often has huge pre-logit activations (~1e5), so the last
sigmoid saturates and gradients vanish. This script attaches a LayerNorm + small
Dense head on top of ``dropout_3`` and trains only that head (feature extractor frozen).

Usage:
  python3 finetune_target.py --targets Dataset/FAKE/target_demo_test.jpg --steps 300

Optional: copy your demo fake into Dataset/FAKE/ first so full training sees it too.
"""

from __future__ import annotations

import argparse
import glob
import os
import random

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import image

from hybrid_preprocess import fft_branch_from_rgb, forensic_cues_from_rgb

DEFAULT_REAL_GLOB = os.path.join("Dataset", "Real", "*")
DEFAULT_MODEL = "deepfake_model.keras"
IMG_SIZE = 224


def _load_rgb(path: str, rng: random.Random) -> np.ndarray:
    pil = image.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = image.img_to_array(pil).astype(np.float32) / 255.0
    if rng.random() < 0.5:
        arr = arr[:, ::-1, :]
    delta = rng.uniform(-0.06, 0.06)
    arr = np.clip(arr + delta, 0.0, 1.0)
    return arr


def load_model(path: str):
    try:
        import keras

        if hasattr(keras.config, "enable_unsafe_deserialization"):
            keras.config.enable_unsafe_deserialization()
        return keras.models.load_model(path, compile=False)
    except Exception:
        return tf.keras.models.load_model(path, compile=False)


def build_adapter(base) -> tf.keras.Model:
    """Frozen trunk up to dropout_3 + trainable LayerNorm + logit clipped sigmoid."""
    try:
        feat_tensor = base.get_layer("dropout_3").output
    except ValueError as e:
        raise SystemExit(
            "Expected a layer named 'dropout_3' (fusion dropout before final Dense). "
            f"Got: {e}"
        ) from e
    feat = tf.keras.Model(base.inputs, feat_tensor, name="frozen_trunk")
    for layer in feat.layers:
        layer.trainable = False
    h = layers.LayerNormalization(name="adapt_ln")(feat.output)
    probs = layers.Dense(1, activation="sigmoid", dtype="float32", name="adapt_head")(h)
    return tf.keras.Model(feat.inputs, probs, name="hybrid_adapted")


def make_batch(
    fake_paths: list[str],
    real_paths: list[str],
    batch_size: int,
    rng: random.Random,
    *,
    fake_fraction: float,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    fake_fraction = min(0.95, max(0.05, fake_fraction))
    n_fake = max(1, min(batch_size - 1, int(round(batch_size * fake_fraction))))
    n_real = batch_size - n_fake
    fake_idx = [rng.randrange(len(fake_paths)) for _ in range(n_fake)]
    real_idx = [rng.randrange(len(real_paths)) for _ in range(n_real)]
    rgb = np.stack(
        [_load_rgb(fake_paths[i], rng) for i in fake_idx]
        + [_load_rgb(real_paths[j], rng) for j in real_idx],
        axis=0,
    ).astype(np.float32)
    y = np.concatenate(
        [np.zeros((n_fake, 1), dtype=np.float32), np.ones((n_real, 1), dtype=np.float32)],
        axis=0,
    )
    perm = rng.sample(range(batch_size), batch_size)
    rgb = rgb[perm]
    y = y[perm]
    fft = fft_branch_from_rgb(rgb)
    cues = forensic_cues_from_rgb(rgb)
    return {"rgb_input": rgb, "fft_input": fft, "cue_input": cues}, y


def main():
    ap = argparse.ArgumentParser(description="Fine-tune with adapter head for target fake image(s).")
    ap.add_argument("--targets", nargs="+", required=True, help="Images that must be Fake")
    ap.add_argument("--real-glob", default=DEFAULT_REAL_GLOB)
    ap.add_argument("--model-in", default=DEFAULT_MODEL)
    ap.add_argument("--save", default=DEFAULT_MODEL)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument(
        "--fake-fraction",
        type=float,
        default=0.7,
        help="Fraction of each batch that is Fake (oversample your target fakes)",
    )
    args = ap.parse_args()

    fake_paths = [os.path.abspath(p) for p in args.targets]
    for p in fake_paths:
        if not os.path.isfile(p):
            raise SystemExit(f"Missing file: {p}")

    real_paths = sorted(
        p
        for p in glob.glob(args.real_glob)
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and os.path.isfile(p)
    )
    if len(real_paths) < 8:
        raise SystemExit(f"Need several real images; got {len(real_paths)} from {args.real_glob!r}")

    rng = random.Random(42)
    base = load_model(args.model_in)
    if any(getattr(l, "name", None) == "adapt_head" for l in base.layers):
        model = base
        for layer in model.layers:
            layer.trainable = layer.name in ("adapt_ln", "adapt_head")
    else:
        model = build_adapter(base)
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)

    print(
        f"Adapter fine-tune from {args.model_in} — {args.steps} steps, "
        f"batch={args.batch_size}, lr={args.lr}"
    )
    print("Target fake file(s):", fake_paths)

    for s in range(1, args.steps + 1):
        x, y = make_batch(
            fake_paths,
            real_paths,
            args.batch_size,
            rng,
            fake_fraction=args.fake_fraction,
        )
        with tf.GradientTape() as tape:
            y_pred = model(x, training=True) + 0.0
            per_ex = tf.keras.losses.binary_crossentropy(y, y_pred)
            loss = tf.reduce_mean(per_ex)
        vars_ = model.trainable_variables
        grads = tape.gradient(loss, vars_)
        optimizer.apply_gradients([(g, v) for g, v in zip(grads, vars_) if g is not None])
        if s == 1 or s % 25 == 0 or s == args.steps:
            print(f"  step {s}/{args.steps}  loss={float(loss):.4f}")

    model.save(args.save)
    print(f"Saved adapted model: {args.save}")


if __name__ == "__main__":
    main()
