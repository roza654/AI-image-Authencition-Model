"""
One-command usage:
  python3 predict.py
  python3 predict.py path/to/photo.jpg
  python3 predict.py photo.jpg -q
"""

import argparse
from predict_core import run_predict


def main():
    parser = argparse.ArgumentParser(
        description="Predict Real vs Fake from an image.",
        epilog="Example: python3 predict.py myphoto.jpg",
    )

    parser.add_argument(
        "image_arg",
        nargs="?",
        default=None,
        metavar="IMAGE",
        help="Image to classify (default: test.jpg if omitted)",
    )

    parser.add_argument(
        "--image",
        "-i",
        default=None,
        dest="image_opt",
        help="Same as passing IMAGE as the first argument",
    )

    parser.add_argument("--model", default=None)

    parser.add_argument("--fake-threshold", type=float, default=0.65)

    parser.add_argument("--print-cues", action="store_true")

    parser.add_argument("--watermark-min", type=float, default=0.04)

    parser.add_argument("--sparkle-min", type=float, default=0.20)

    parser.add_argument("--gemini", action="store_true")

    parser.add_argument("--cue-max-side", type=int, default=960)

    parser.add_argument("--no-watermark-rule", action="store_true")

    parser.add_argument("--always-br-heuristic", action="store_true")

    parser.add_argument("--br-neural-guard", type=float, default=None)

    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Print only REAL or FAKE"
    )

    args = parser.parse_args()

    image_path = args.image_arg or args.image_opt or "test.jpg"

    # (kept for compatibility, but not used now)
    if args.always_br_heuristic:
        br_guard = None
    elif args.br_neural_guard is not None:
        br_guard = args.br_neural_guard
    else:
        br_guard = 0.78

    # 🔥 CALL NEW CORE
    r = run_predict(
        image_path,
        model_path=args.model,
        fake_threshold=args.fake_threshold,
        watermark_min=args.watermark_min,
        sparkle_min=args.sparkle_min,
        cue_max_side=args.cue_max_side,
        gemini=args.gemini,
        no_watermark_rule=args.no_watermark_rule,
        heuristic_neural_guard=br_guard,
    )

    # =========================
    # OUTPUT
    # =========================
    if args.quiet:
        print(r["label"].upper())
        return

    print(f"Image: {image_path}")

    if args.print_cues:
        print("\nModel-resolution cues:")
        for k, v in r["cues_model"].items():
            print(f"  {k}: {v:.4f}")

        print("\nHi-res cues:")
        for k, v in r["cues_hi"].items():
            print(f"  {k}: {v:.4f}")

        print(f"  sparkle_br: {r['sparkle_br']:.4f}\n")

    print(f"Using fake threshold: {r['fake_threshold']:.2f}")
    print(f"Raw model P(real): {r['p_real_model']:.3f}")

    # 🔥 RULE INFO
    if "rule_reason" in r:
        print(f"Reason: {', '.join(r['rule_reason'])}")

    # FINAL RESULT
    if r["is_fake"]:
        print(
            f"\nFake Image ❌ (P(fake): {r['p_fake']:.2f}, P(real): {r['p_real']:.2f})"
        )
    else:
        print(
            f"\nReal Image ✅ (P(real): {r['p_real']:.2f}, P(fake): {r['p_fake']:.2f})"
        )

    print(f"\nVerdict: {r['label'].upper()}")


if __name__ == "__main__":
    main()
