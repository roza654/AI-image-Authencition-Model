#!/usr/bin/env python3
"""
Copy (or symlink) staged tool-specific fakes into Dataset/FAKE/ with prefixes.

Keras ``flow_from_directory("Dataset")`` only uses two classes: FAKE/ and Real/.
Images must live **directly** in Dataset/FAKE/, not in nested tool folders.

Workflow:
  1. Drop your exports into:
       Dataset/_staging_fake_by_tool/midjourney/
       Dataset/_staging_fake_by_tool/dalle/
       Dataset/_staging_fake_by_tool/nano_banana/
     (and any other folder under _staging_fake_by_tool/)
  2. Run:
       python3 scripts/sync_staging_fakes_to_FAKE.py
     Optional: --symlink  to save disk space (default is copy).

You must supply the images yourself (your Midjourney/DALL·E/etc. downloads).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil

ROOT = os.path.join(os.path.dirname(__file__), "..")
STAGING = os.path.join(ROOT, "Dataset", "_staging_fake_by_tool")
DEST = os.path.join(ROOT, "Dataset", "FAKE")
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def main():
    ap = argparse.ArgumentParser(description="Flatten staged fakes into Dataset/FAKE/")
    ap.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink instead of copy (paths must stay valid)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions only",
    )
    args = ap.parse_args()

    if not os.path.isdir(STAGING):
        raise SystemExit(f"Missing staging root: {STAGING}\nRun: python3 scripts/setup_fake_dataset_folders.py")

    os.makedirs(DEST, exist_ok=True)
    n = 0
    for tool in sorted(os.listdir(STAGING)):
        src_dir = os.path.join(STAGING, tool)
        if not os.path.isdir(src_dir) or tool.startswith("."):
            continue
        prefix = tool.lower().replace(" ", "_") + "_"
        for name in sorted(os.listdir(src_dir)):
            low = name.lower()
            ext = os.path.splitext(low)[1]
            if ext not in EXT:
                continue
            src = os.path.join(src_dir, name)
            if not os.path.isfile(src):
                continue
            base = os.path.splitext(name)[0]
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)[:80]
            dest_name = f"{prefix}{safe}{ext}"
            dest = os.path.join(DEST, dest_name)
            if os.path.lexists(dest):
                h = hashlib.md5(os.path.abspath(src).encode()).hexdigest()[:8]
                dest = os.path.join(DEST, f"{prefix}{safe}_{h}{ext}")
            if args.dry_run:
                print(f"would {'link' if args.symlink else 'copy'}: {src} -> {dest}")
            elif args.symlink:
                os.symlink(os.path.abspath(src), dest)
            else:
                shutil.copy2(src, dest)
            n += 1
    print(f"Done. {'Would process' if args.dry_run else 'Processed'} {n} file(s) into {DEST}")


if __name__ == "__main__":
    main()
