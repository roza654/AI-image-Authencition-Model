#!/usr/bin/env python3
"""
Create folder layout for training data.

``train.py`` uses:
  Dataset/FAKE/   ← all fake images (flat only — Keras does not read nested subfolders as FAKE)
  Dataset/Real/   ← all real images

Do NOT put tool names as subfolders directly inside Dataset/FAKE/ — training would break.

Use staging folders to collect by tool, then run:
  python3 scripts/sync_staging_fakes_to_FAKE.py

You must add images yourself (your Midjourney / DALL·E / etc. exports).
"""

import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
TRAIN_FAKE = os.path.join(ROOT, "Dataset", "Train", "Fake")
TRAIN_REAL = os.path.join(ROOT, "Dataset", "Train", "Real")
FAKE = os.path.join(ROOT, "Dataset", "FAKE")
STAGING = os.path.join(ROOT, "Dataset", "_staging_fake_by_tool")
SOURCES = (
    "gemini",
    "chatgpt_dalle",
    "dalle",
    "midjourney",
    "nano_banana",
    "stable_diffusion",
    "other_generative",
)


def main():
    os.makedirs(TRAIN_FAKE, exist_ok=True)
    os.makedirs(TRAIN_REAL, exist_ok=True)
    os.makedirs(FAKE, exist_ok=True)
    os.makedirs(STAGING, exist_ok=True)
    for s in SOURCES:
        os.makedirs(os.path.join(STAGING, s), exist_ok=True)

    print("Created:")
    print(" ", FAKE, "  ← training fakes (flat); filled by sync script or manual copy")
    print(" ", STAGING, "  ← drop images here by tool, then:")
    print("      python3 scripts/sync_staging_fakes_to_FAKE.py")
    print(" ", TRAIN_FAKE, "  ← legacy Train/Fake (optional)")
    print(" ", TRAIN_REAL, "  ← legacy Train/Real (optional)")


if __name__ == "__main__":
    main()
