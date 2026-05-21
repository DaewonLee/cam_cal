#!/usr/bin/env python3
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Denoise fisheye dot images and save pure black/white masks."
    )
    parser.add_argument(
        "--images",
        default="fisheye_img_right",
        help="Image directory or glob pattern. Default: fisheye_img_right",
    )
    parser.add_argument(
        "--output-dir",
        default="fisheye_img_right_bw",
        help="Directory for denoised black/white PNG images.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Fixed binary threshold. Default: use Otsu threshold per image.",
    )
    parser.add_argument(
        "--median-ksize",
        type=int,
        default=3,
        help="Median blur kernel size for speckle noise. Use 0 to disable.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=5,
        help="Remove white connected components smaller than this many pixels.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Use this if the dots are black and the background is white.",
    )
    return parser.parse_args()


def collect_images(images_arg):
    image_path = Path(images_arg)
    if image_path.is_dir():
        paths = []
        for pattern in IMAGE_EXTENSIONS:
            paths.extend(image_path.glob(pattern))
        return sorted(paths)
    return [Path(path) for path in sorted(glob.glob(images_arg))]


def validate_args(args):
    if args.median_ksize < 0:
        raise SystemExit("--median-ksize must be 0 or a positive odd integer")
    if args.median_ksize > 0 and args.median_ksize % 2 == 0:
        raise SystemExit("--median-ksize must be odd")
    if args.min_area < 0:
        raise SystemExit("--min-area must be zero or greater")


def threshold_image(gray, threshold, invert):
    threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if threshold is None:
        used_threshold, binary = cv2.threshold(
            gray,
            0,
            255,
            threshold_type | cv2.THRESH_OTSU,
        )
    else:
        used_threshold, binary = cv2.threshold(gray, threshold, 255, threshold_type)
    return used_threshold, binary


def remove_small_components(binary, min_area):
    if min_area <= 1:
        return binary, 0, 0

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    cleaned = np.zeros_like(binary)
    kept = 0
    removed = 0

    for label in range(1, component_count):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == label] = 255
            kept += 1
        else:
            removed += 1

    return cleaned, kept, removed


def preprocess_image(image_path, args):
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print(f"[skip] unreadable image: {image_path}")
        return None

    denoised = gray
    if args.median_ksize > 0:
        denoised = cv2.medianBlur(gray, args.median_ksize)

    used_threshold, binary = threshold_image(denoised, args.threshold, args.invert)
    binary, kept_components, removed_components = remove_small_components(
        binary,
        args.min_area,
    )

    return {
        "binary": binary,
        "threshold": used_threshold,
        "white_pixels": int(np.count_nonzero(binary)),
        "kept_components": kept_components,
        "removed_components": removed_components,
    }


def main():
    args = parse_args()
    validate_args(args)

    image_paths = collect_images(args.images)
    if not image_paths:
        raise SystemExit(f"No images found from '{args.images}'")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(image_paths)} image(s)")
    print(f"Saving pure black/white PNG images to: {output_dir.resolve()}")

    saved_count = 0
    for image_path in image_paths:
        result = preprocess_image(image_path, args)
        if result is None:
            continue

        output_path = output_dir / f"{image_path.stem}.png"
        if not cv2.imwrite(str(output_path), result["binary"]):
            print(f"[fail] could not save: {output_path}")
            continue

        saved_count += 1
        print(
            f"[ok] {image_path.name} -> {output_path.name} "
            f"threshold={result['threshold']:.1f} "
            f"white_px={result['white_pixels']} "
            f"kept={result['kept_components']} "
            f"removed={result['removed_components']}"
        )

    print(f"Saved {saved_count}/{len(image_paths)} image(s)")


if __name__ == "__main__":
    main()
