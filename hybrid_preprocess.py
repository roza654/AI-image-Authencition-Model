"""Shared RGB→FFT branch for hybrid model (must match train + predict)."""

import numpy as np


def fft_branch_from_rgb(rgb_batch):
    """
    rgb_batch: float32, shape (N, H, W, 3), values in [0, 1].
    Returns fft branch, shape (N, H, W, 1).
    """
    gray = np.mean(rgb_batch, axis=-1)
    fft = np.abs(np.fft.fft2(gray, axes=(1, 2)))
    fft = np.log1p(fft)
    fft = (fft - fft.min(axis=(1, 2), keepdims=True)) / (
        fft.max(axis=(1, 2), keepdims=True) - fft.min(axis=(1, 2), keepdims=True) + 1e-8
    )
    return fft[..., np.newaxis].astype(np.float32)


def forensic_cues_from_rgb(rgb_batch):
    """
    Handcrafted cues (N, 5), all in [0, 1] roughly:
    [0] smoothness cue
    [1] high-frequency cue (inverse smoothness)
    [2] brightness skew cue (highlight-heavy)
    [3] corner watermark-like cue (bottom-right bright compact pattern)
    [4] saturation cue
    """
    gray = np.mean(rgb_batch, axis=-1)

    gx = np.diff(gray, axis=2, append=gray[:, :, -1:])
    gy = np.diff(gray, axis=1, append=gray[:, -1:, :])
    grad_mag = np.sqrt(gx * gx + gy * gy)
    hf = np.mean(grad_mag, axis=(1, 2))
    smooth = 1.0 - np.clip(hf * 8.0, 0.0, 1.0)
    hf_norm = np.clip(hf * 8.0, 0.0, 1.0)

    bright = np.mean((gray > 0.85).astype(np.float32), axis=(1, 2))
    mid = np.mean(((gray > 0.35) & (gray < 0.75)).astype(np.float32), axis=(1, 2))
    bright_skew = np.clip(bright / (mid + 1e-6), 0.0, 1.0)

    h, w = gray.shape[1], gray.shape[2]
    # Small bottom-right patch (Gemini/ChatGPT-style marks are often tiny here).
    sh = max(8, h // 7)
    sw = max(8, w // 7)
    small_br = gray[:, h - sh :, w - sw :]
    bright_s = np.mean((small_br > 0.78).astype(np.float32), axis=(1, 2))
    gxs = np.diff(small_br, axis=2, append=small_br[:, :, -1:])
    gys = np.diff(small_br, axis=1, append=small_br[:, -1:, :])
    edge_s = np.mean(np.sqrt(gxs * gxs + gys * gys), axis=(1, 2))
    # Larger BR quadrant (older heuristic).
    y0, x0 = int(0.80 * h), int(0.80 * w)
    corner = gray[:, y0:, x0:]
    corner_bright = np.mean((corner > 0.90).astype(np.float32), axis=(1, 2))
    gxl = np.diff(corner, axis=2, append=corner[:, :, -1:])
    gyl = np.diff(corner, axis=1, append=corner[:, -1:, :])
    corner_edges = np.mean(np.sqrt(gxl * gxl + gyl * gyl), axis=(1, 2))
    watermark_cue = np.clip(
        0.45 * np.clip(bright_s * 5.0, 0.0, 1.0)
        + 0.30 * np.clip(edge_s * 12.0, 0.0, 1.0)
        + 0.15 * np.clip(corner_bright * 2.0, 0.0, 1.0)
        + 0.10 * np.clip(corner_edges * 2.0, 0.0, 1.0),
        0.0,
        1.0,
    )

    cmax = np.max(rgb_batch, axis=-1)
    cmin = np.min(rgb_batch, axis=-1)
    sat = (cmax - cmin) / (cmax + 1e-6)
    sat_mean = np.clip(np.mean(sat, axis=(1, 2)), 0.0, 1.0)

    cues = np.stack([smooth, hf_norm, bright_skew, watermark_cue, sat_mean], axis=1)
    return cues.astype(np.float32)


def bottom_right_sparkle_score(rgb_batch):
    """
    Tiny bright marks (e.g. Gemini sparkle) in bottom-right vs **center** luminance.

    Global median fails on beach/sky scenes (median ~ bright water/sky). Using the
    center crop as reference isolates "bright UI speck in corner" vs main content.
    """
    gray = np.mean(rgb_batch, axis=-1)
    h, w = gray.shape[1], gray.shape[2]
    ch, cw = max(16, h // 4), max(16, w // 4)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    center = gray[:, y0 : y0 + ch, x0 : x0 + cw]
    cref = np.mean(center, axis=(1, 2))
    # Tiny BR patch (AI watermarks are small); large patch + bright sand/sky → false 1.0s
    th = max(8, h // 28)
    tw = max(8, w // 28)
    patch = gray[:, h - th :, w - tw :]
    pmax = np.max(patch, axis=(1, 2))
    p_hi = np.percentile(patch, 99.5, axis=(1, 2))
    p90 = np.percentile(patch, 90.0, axis=(1, 2))
    lift = np.maximum(pmax - cref, p_hi - cref)
    cref_b = cref[:, np.newaxis, np.newaxis]
    hot_frac = np.mean((patch > cref_b + 0.08).astype(np.float32), axis=(1, 2))
    # Few-pixel sparkle: pmax well above patch bulk; uniform bright sand/sky: pmax ≈ p90
    speck = np.clip((pmax - p90) / 0.10, 0.0, 1.0)
    # Softer scaling so real beach/sunset corners rarely saturate to 1.0
    score = np.clip(lift / 0.28, 0.0, 1.0) * 0.62 + np.clip(hot_frac * 5.0, 0.0, 1.0) * 0.38
    score = np.clip(score, 0.0, 1.0) ** 0.88
    score = score * (0.22 + 0.78 * speck)
    return np.clip(score, 0.0, 1.0).astype(np.float32)
