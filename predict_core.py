import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

from hybrid_preprocess import (
    bottom_right_sparkle_score,
    fft_branch_from_rgb,
    forensic_cues_from_rgb,
)

# If max(wm_model, wm_hi) is this high, treat as a clear watermark/tool mark — do not let
# a wrong "P(real)≈1" model override (common on AI images with visible marks).
STRONG_WATERMARK_THRESHOLD = 0.32

# Tiny AI marks (e.g. star/sparkle): strong at 224px but wm_hi stays low after downscale — do not
# let neural guard skip. Hi-res corner must stay below this so we do not catch “big” real glare
# (usually lifts wm_hi past this).
# 0.11–0.16 band catches compact marks where the model wrongly says P(real)≈1 (see mid wm / low hi).
TINY_TOOL_MARK_WM_MODEL_MIN = 0.11
TINY_TOOL_MARK_WM_HI_MAX = 0.068
# Hi-res must still see a sliver of the patch (avoids odd single-res spikes).
TINY_TOOL_MARK_WM_HI_MIN = 0.035

# Above this (on max of wm_model / wm_hi), corner metrics are often real-world blowout (sun, sky,
# sand, glass) rather than a compact tool mark — allow neural guard to override “strong” watermark.
EXTREME_CORNER_WM_THRESHOLD = 0.72

# =========================
# MODEL LOADING
# =========================
_model = None
_model_path = None


def get_model(path=None):
    global _model, _model_path

    path = path or os.path.join(os.path.dirname(__file__), "deepfake_model.keras")

    if _model is None or _model_path != path:
        _model = tf.keras.models.load_model(path, compile=False)
        _model_path = path

    return _model


# =========================
# IMAGE HELPERS
# =========================
def load_img(image_input, size):
    if isinstance(image_input, str):
        img = image.load_img(image_input, target_size=(size, size))
    else:
        img = image.array_to_img(image_input).resize((size, size))

    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def load_hi_res(image_input, max_side=960):
    if isinstance(image_input, str):
        img = image.load_img(image_input)
    else:
        img = image.array_to_img(image_input)

    w, h = img.size
    scale = max_side / max(w, h) if max(w, h) > max_side else 1
    img = img.resize((int(w * scale), int(h * scale)))

    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


# =========================
# MAIN FUNCTION
# =========================
def run_predict(
    image_input,
    model_path=None,
    fake_threshold=0.65,
    watermark_min=0.04,
    sparkle_min=0.20,
    cue_max_side=960,
    gemini=False,
    no_watermark_rule=False,
    heuristic_neural_guard=0.78,
    upload_mode=False,
    strong_watermark_threshold=None,
):
    """
    upload_mode=True (e.g. web upload): only watermark heuristic + neural model — no cartoon rule,
    so the flow is: strong corner watermark cue → Fake; otherwise → Real/Fake from the model.

    strong_watermark_threshold: if None, uses STRONG_WATERMARK_THRESHOLD. Above this (on either
    cue), watermark wins even when the neural guard would skip.
    """
    print("🔥 NEW PREDICT_CORE RUNNING")

    wm_strong_cut = (
        STRONG_WATERMARK_THRESHOLD
        if strong_watermark_threshold is None
        else float(strong_watermark_threshold)
    )

    model = get_model(model_path)

    if isinstance(model.input_shape, list):
        img_size = model.input_shape[0][1]
    else:
        img_size = model.input_shape[1]

    img_array = load_img(image_input, img_size)
    cue_array = forensic_cues_from_rgb(img_array)

    img_hi = load_hi_res(image_input, cue_max_side)
    cue_hi = forensic_cues_from_rgb(img_hi)
    sparkle = float(bottom_right_sparkle_score(img_hi)[0])

    if isinstance(model.input_shape, list):
        fft_array = fft_branch_from_rgb(img_array)
        prediction = model.predict([img_array, fft_array, cue_array], verbose=0)
    else:
        prediction = model.predict(img_array, verbose=0)

    p_real = float(prediction[0][0])
    p_fake = 1 - p_real

    smooth, hf, bright_skew, wm_model, sat = cue_array[0]
    wm_hi = float(cue_hi[0][3])

    # 🔥 WATERMARK RULE (neural guard only for *weak* corner cues — strong cue = trust watermark)
    watermark_triggered = not no_watermark_rule and (
        wm_model > 0.08 or wm_hi > 0.04
    )
    wm_model_f = float(wm_model)
    wm_hi_f = float(wm_hi)
    tiny_tool_mark = (
        wm_model_f >= TINY_TOOL_MARK_WM_MODEL_MIN
        and TINY_TOOL_MARK_WM_HI_MIN <= wm_hi_f <= TINY_TOOL_MARK_WM_HI_MAX
    )
    wm_max = max(wm_model_f, wm_hi_f)
    extreme_saturated_corner = wm_max >= EXTREME_CORNER_WM_THRESHOLD
    watermark_strong = wm_max >= wm_strong_cut or tiny_tool_mark

    if watermark_triggered:
        allow_neural_skip = (
            heuristic_neural_guard is not None
            and p_real >= heuristic_neural_guard
            and (
                not watermark_strong
                or (extreme_saturated_corner and not tiny_tool_mark)
            )
        )
        if allow_neural_skip:
            if extreme_saturated_corner and watermark_strong:
                print(
                    f"Extreme bottom-right brightness (wm={wm_model:.3f}, hi={wm_hi:.3f}) — scores look "
                    f"like a watermark but often real scenes; neural P(real)={p_real:.2f} "
                    f"≥ {heuristic_neural_guard:.2f} — using model."
                )
            else:
                print(
                    f"Watermark-like corner cue (wm={wm_model:.3f}, hi={wm_hi:.3f}) but "
                    f"neural P(real)={p_real:.2f} ≥ {heuristic_neural_guard:.2f} — using model."
                )
        else:
            if tiny_tool_mark:
                print(
                    f"Tiny corner tool mark pattern (wm={wm_model:.3f} ≥ {TINY_TOOL_MARK_WM_MODEL_MIN}, "
                    f"hi={wm_hi:.3f} in [{TINY_TOOL_MARK_WM_HI_MIN:.3f},{TINY_TOOL_MARK_WM_HI_MAX:.3f}]) "
                    f"→ FAKE (model P(real)={p_real:.2f} ignored)."
                )
            elif wm_max >= wm_strong_cut:
                print(
                    f"Strong watermark / tool mark (wm={wm_model:.3f}, hi={wm_hi:.3f} ≥ {wm_strong_cut:.2f}) "
                    f"→ FAKE (model P(real)={p_real:.2f} ignored)."
                )
            else:
                print("🔥 Watermark detected → FAKE")
            tags = ["watermark_detected"]
            if tiny_tool_mark:
                tags.append("tiny_tool_mark")
            elif wm_max >= wm_strong_cut:
                tags.append("strong_watermark_cue")
            return {
                "label": "Fake",
                "is_fake": True,
                "p_real": 0.05,
                "p_fake": 0.95,
                "p_real_model": p_real,
                "rule_reason": tags,
                "decision_path": "watermark",
                "cues_model": {"watermark_corner": float(wm_model)},
                "cues_hi": {"watermark_corner": wm_hi},
                "sparkle_br": sparkle,
                "fake_threshold": fake_threshold,
            }

    # 🔥 CARTOON RULE (skipped for web uploads — user flow is watermark → else model)
    cartoon_triggered = (not upload_mode) and smooth > 0.55 and hf < 0.25
    if cartoon_triggered:
        if heuristic_neural_guard is not None and p_real >= heuristic_neural_guard:
            print(
                f"Cartoon-like smoothness but neural P(real)={p_real:.2f} "
                f"≥ {heuristic_neural_guard:.2f} — using model."
            )
        else:
            print("🔥 Cartoon detected → FAKE")
            return {
                "label": "Fake",
                "is_fake": True,
                "p_real": 0.1,
                "p_fake": 0.9,
                "p_real_model": p_real,
                "rule_reason": ["cartoon"],
                "decision_path": "cartoon",
                "cues_model": {},
                "cues_hi": {},
                "sparkle_br": sparkle,
                "fake_threshold": fake_threshold,
            }

    # 🔥 MODEL DECISION
    is_fake = p_real < fake_threshold
    label = "Fake" if is_fake else "Real"

    reasons = ["model"]
    if (
        watermark_triggered
        and heuristic_neural_guard is not None
        and p_real >= heuristic_neural_guard
    ):
        if not watermark_strong:
            reasons.append("watermark_skipped_neural_guard")
        elif extreme_saturated_corner and not tiny_tool_mark:
            reasons.append("extreme_corner_neural_override")
    if cartoon_triggered and heuristic_neural_guard is not None and p_real >= heuristic_neural_guard:
        reasons.append("cartoon_skipped_neural_guard")

    return {
        "label": label,
        "is_fake": is_fake,
        "p_real": p_real,
        "p_fake": p_fake,
        "p_real_model": p_real,
        "rule_reason": reasons,
        "decision_path": "model",
        "cues_model": {"watermark_corner": float(wm_model)},
        "cues_hi": {"watermark_corner": wm_hi},
        "sparkle_br": sparkle,
        "fake_threshold": fake_threshold,
    }
