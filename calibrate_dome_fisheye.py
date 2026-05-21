#!/usr/bin/env python3
import argparse
import csv
import glob
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
RING_POINT_COUNTS = (6, 8, 10, 15, 18, 20, 25, 30)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Label dome fisheye dot images and export angular coordinates."
    )
    parser.add_argument(
        "--images",
        default="fisheye_img_right",
        help="Image directory or glob pattern. Default: fisheye_img_right",
    )
    parser.add_argument(
        "--output",
        default="fisheye_img_right_clicks.csv",
        help="CSV file where clicked coordinates are saved.",
    )
    parser.add_argument(
        "--max-display-width",
        type=int,
        default=1400,
        help="Maximum display width; coordinates are still saved in original image pixels.",
    )
    parser.add_argument(
        "--max-display-height",
        type=int,
        default=900,
        help="Maximum display height; coordinates are still saved in original image pixels.",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Display the original image instead of a denoised black/white image.",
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
    parser.add_argument(
        "--save-filtered-dir",
        default="fisheye_img_right_bw",
        help=(
            "Directory where s saves adjusted black/white PNG images. "
            "Default: fisheye_img_right_bw"
        ),
    )
    parser.add_argument(
        "--save-label-dir",
        default="fisheye_img_right_labels",
        help=(
            "Directory where the second p saves annotated PNG images and label CSV files. "
            "Default: fisheye_img_right_labels"
        ),
    )
    parser.add_argument(
        "--show-clicks",
        action="store_true",
        help="Draw clicked points in the display window. Saved images are never annotated.",
    )
    parser.add_argument(
        "--mask-dir",
        default="fisheye_img_right_masks",
        help="Directory where manual black masks are saved.",
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="Disable manual masking.",
    )
    parser.add_argument(
        "--mask-brush-radius",
        type=int,
        default=20,
        help="Brush radius in original image pixels for manual masking.",
    )
    parser.add_argument(
        "--start-mask-mode",
        action="store_true",
        help="Start with left-click/drag set to paint black masks instead of saving points.",
    )
    parser.add_argument(
        "--no-center-box",
        action="store_true",
        help="Do not draw boundary boxes around detected white blobs.",
    )
    parser.add_argument(
        "--center-blob-min-area",
        type=int,
        default=5,
        help="Ignore white blob candidates smaller than this many pixels.",
    )
    parser.add_argument(
        "--up-line-count",
        type=int,
        default=8,
        help="Number of upward center-line blobs to annotate.",
    )
    parser.add_argument(
        "--up-line-max-x-distance",
        type=float,
        default=40.0,
        help="Maximum centroid x-distance from the center blob for upward line labels.",
    )
    parser.add_argument(
        "--no-up-line-labels",
        action="store_true",
        help="Do not annotate upward center-line blobs.",
    )
    parser.add_argument(
        "--l1-ring-count",
        type=int,
        default=6,
        help="Number of blobs to annotate on the first ring around the center.",
    )
    parser.add_argument(
        "--l1-ring-radius-tolerance",
        type=float,
        default=15.0,
        help="Maximum radius difference from each upward Lk_1 anchor for ring labels.",
    )
    parser.add_argument(
        "--no-l1-ring-labels",
        action="store_true",
        help="Do not annotate radial ring labels such as L1_1 through L8_30.",
    )
    return parser.parse_args()


def validate_args(args):
    if args.median_ksize < 0:
        raise SystemExit("--median-ksize must be 0 or a positive odd integer")
    if args.median_ksize > 0 and args.median_ksize % 2 == 0:
        raise SystemExit("--median-ksize must be odd")
    if args.min_area < 0:
        raise SystemExit("--min-area must be zero or greater")
    if args.mask_brush_radius < 1:
        raise SystemExit("--mask-brush-radius must be at least 1")
    if args.center_blob_min_area < 1:
        raise SystemExit("--center-blob-min-area must be at least 1")
    if args.up_line_count < 1:
        raise SystemExit("--up-line-count must be at least 1")
    if args.up_line_max_x_distance < 0:
        raise SystemExit("--up-line-max-x-distance must be zero or greater")
    if args.l1_ring_count < 1:
        raise SystemExit("--l1-ring-count must be at least 1")
    if args.l1_ring_radius_tolerance < 0:
        raise SystemExit("--l1-ring-radius-tolerance must be zero or greater")


def collect_images(images_arg):
    image_path = Path(images_arg)
    if image_path.is_dir():
        paths = []
        for pattern in IMAGE_EXTENSIONS:
            paths.extend(
                path for path in image_path.glob(pattern) if not path.stem.endswith("_masked")
            )
        return sorted(paths)
    return [Path(path) for path in sorted(glob.glob(images_arg))]


def display_scale(image, max_width, max_height):
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    display_size = (int(width * scale), int(height * scale))
    return scale, display_size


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
        component_count, _, _, _ = cv2.connectedComponentsWithStats(binary, 8)
        return binary, component_count - 1, 0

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


def filter_image(gray, args, threshold=None, use_filter=True):
    denoised = gray
    if use_filter and args.median_ksize > 0:
        denoised = cv2.medianBlur(gray, args.median_ksize)

    used_threshold, binary = threshold_image(denoised, threshold, args.invert)
    binary, kept_components, removed_components = remove_small_components(
        binary,
        args.min_area if use_filter else 1,
    )

    return binary, {
        "threshold": used_threshold,
        "white_pixels": int(np.count_nonzero(binary)),
        "kept_components": kept_components,
        "removed_components": removed_components,
        "filter_enabled": use_filter,
    }


def load_display_image(image_path, args, threshold=None, use_filter=True):
    if args.no_filter:
        image = cv2.imread(str(image_path))
        return image, None, None

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None, None
    image, filter_stats = filter_image(gray, args, threshold, use_filter)
    return image, filter_stats, gray


def mask_path_for_image(mask_dir, image_path):
    return mask_dir / f"{image_path.stem}_mask.png"


def load_manual_mask(mask_dir, image_path, image_shape):
    height, width = image_shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    if mask_dir is None:
        return mask

    mask_path = mask_path_for_image(mask_dir, image_path)
    if not mask_path.exists():
        return mask

    loaded = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if loaded is None:
        print(f"[warn] could not read mask: {mask_path}")
        return mask
    if loaded.shape != mask.shape:
        print(f"[warn] mask size mismatch, ignoring: {mask_path}")
        return mask

    _, loaded = cv2.threshold(loaded, 127, 255, cv2.THRESH_BINARY)
    return loaded


def save_manual_mask(mask_dir, image_path, mask):
    if mask_dir is None:
        return
    mask_path = mask_path_for_image(mask_dir, image_path)
    if not cv2.imwrite(str(mask_path), mask):
        print(f"[warn] could not save mask: {mask_path}")


def save_adjusted_image(output_dir, image_path, image):
    output_path = output_dir / f"{image_path.stem}.png"
    if not cv2.imwrite(str(output_path), image):
        print(f"[warn] could not save adjusted image: {output_path}")
        return None
    return output_path


def annotated_image_path(output_dir, image_path):
    return output_dir / f"{image_path.stem}_labels.png"


def label_csv_path(output_dir, image_path):
    return output_dir / f"{image_path.stem}_labels.csv"


def save_annotated_image(output_dir, image_path, image):
    output_path = annotated_image_path(output_dir, image_path)
    if not cv2.imwrite(str(output_path), image):
        print(f"[warn] could not save annotated image: {output_path}")
        return None
    return output_path


def save_label_records(output_dir, image_path, records):
    output_path = label_csv_path(output_dir, image_path)
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "image",
                "label",
                "x",
                "y",
                "phi_deg",
                "psi_deg",
                "phi_new_deg",
                "theta_new_deg",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    image_path.name,
                    record["label"],
                    f"{record['x']:.3f}",
                    f"{record['y']:.3f}",
                    f"{record['phi']:.6f}",
                    f"{record['psi']:.6f}",
                    f"{record['phi_new']:.6f}",
                    f"{record['theta_new']:.6f}",
                ]
            )
    return output_path


def apply_manual_mask(image, mask):
    if mask is None:
        return image.copy()
    masked = image.copy()
    masked[mask == 0] = 0
    return masked


def paint_mask(mask, start_point, end_point, radius):
    if start_point is None:
        cv2.circle(mask, end_point, radius, 0, -1)
        return
    cv2.line(mask, start_point, end_point, 0, radius * 2, cv2.LINE_8)
    cv2.circle(mask, end_point, radius, 0, -1)


def load_existing_points(output_path):
    points = {}
    if not output_path.exists():
        return points

    with output_path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            image_name = row.get("image")
            if not image_name:
                continue
            points.setdefault(image_name, []).append((int(row["x"]), int(row["y"])))
    return points


def save_points(output_path, points_by_image):
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image", "x", "y"])
        for image_name in sorted(points_by_image):
            for x, y in points_by_image[image_name]:
                writer.writerow([image_name, x, y])


def find_white_blobs(image, min_area):
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    component_count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary,
        8,
    )
    height, width = gray.shape[:2]
    image_center = np.array([width / 2.0, height / 2.0])
    blobs = []

    for label in range(1, component_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        centroid = centroids[label]
        distance = float(np.linalg.norm(centroid - image_center))
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        blobs.append(
            {
                "bbox": (x, y, w, h),
                "centroid": (float(centroid[0]), float(centroid[1])),
                "area": area,
                "distance": distance,
            }
        )

    center_blob = min(blobs, key=lambda blob: blob["distance"], default=None)
    return blobs, center_blob


def find_upward_line_blobs(blobs, center_blob, count, max_x_distance):
    if center_blob is None:
        return []

    center_x, center_y = center_blob["centroid"]
    candidates = []
    for blob in blobs:
        if blob is center_blob:
            continue

        x, y = blob["centroid"]
        if y >= center_y:
            continue
        if abs(x - center_x) > max_x_distance:
            continue
        candidates.append(blob)

    candidates.sort(key=lambda blob: blob["centroid"][1], reverse=True)
    return candidates[:count]


def blob_angle_from_center(blob, center_blob):
    center_x, center_y = center_blob["centroid"]
    x, y = blob["centroid"]
    return np.degrees(np.arctan2(center_y - y, x - center_x)) % 360.0


def blob_radius_from_center(blob, center_blob):
    center_x, center_y = center_blob["centroid"]
    x, y = blob["centroid"]
    return float(np.hypot(x - center_x, y - center_y))


def angle_distance_degrees(angle_a, angle_b):
    return abs((angle_a - angle_b + 180.0) % 360.0 - 180.0)


def find_ring_blob_labels(
    blobs,
    center_blob,
    anchor_blob,
    count,
    radius_tolerance,
):
    if center_blob is None or anchor_blob is None:
        return []

    target_radius = blob_radius_from_center(anchor_blob, center_blob)
    anchor_angle = blob_angle_from_center(anchor_blob, center_blob)
    angle_step = 360.0 / count
    labels_by_index = {}

    for blob in blobs:
        if blob is center_blob:
            continue

        radius_error = abs(blob_radius_from_center(blob, center_blob) - target_radius)
        if radius_error > radius_tolerance:
            continue

        angle = blob_angle_from_center(blob, center_blob)
        clockwise_offset = (anchor_angle - angle) % 360.0
        point_index = int(round(clockwise_offset / angle_step)) % count + 1
        target_angle = (anchor_angle - (point_index - 1) * angle_step) % 360.0
        score = (angle_distance_degrees(angle, target_angle), radius_error)
        current = labels_by_index.get(point_index)
        if current is None or score < current["score"]:
            labels_by_index[point_index] = {"blob": blob, "score": score}

    labels_by_index[1] = {"blob": anchor_blob, "score": (0.0, 0.0)}
    return [
        (point_index, labels_by_index[point_index]["blob"])
        for point_index in sorted(labels_by_index)
    ]


def ring_point_counts(args):
    return (args.l1_ring_count,) + RING_POINT_COUNTS[1:]


def find_ring_levels(blobs, center_blob, anchor_blobs, point_counts, radius_tolerance):
    ring_levels = []
    for level, (anchor_blob, count) in enumerate(zip(anchor_blobs, point_counts), start=1):
        ring_levels.append(
            {
                "level": level,
                "expected_count": count,
                "labels": find_ring_blob_labels(
                    blobs,
                    center_blob,
                    anchor_blob,
                    count,
                    radius_tolerance,
                ),
            }
        )
    return ring_levels


def ring_reference_angles(level, point_index, point_count):
    phi = level * 10.0
    psi = (point_index - 1) * 360.0 / point_count
    return phi, psi


def camera_axis_angles(phi, psi):
    phi_radians = np.radians(phi)
    psi_radians = np.radians(psi)
    phi_new = np.degrees(np.arctan(np.tan(phi_radians) * np.cos(psi_radians)))
    theta_new = np.degrees(np.arctan(-np.tan(phi_radians) * np.sin(psi_radians)))
    return clean_zero_angle(phi_new), clean_zero_angle(theta_new)


def format_angle(value):
    if np.isclose(value, round(value), atol=0.05):
        return f"{value:.0f}"
    return f"{value:.1f}"


def clean_zero_angle(value):
    if np.isclose(value, 0.0, atol=0.0005):
        return 0.0
    return float(value)


def make_label_record(label, blob, phi, psi):
    x, y = blob["centroid"]
    phi_new, theta_new = camera_axis_angles(phi, psi)
    return {
        "label": label,
        "blob": blob,
        "x": float(x),
        "y": float(y),
        "phi": float(phi),
        "psi": float(psi),
        "phi_new": phi_new,
        "theta_new": theta_new,
    }


def build_label_records(center_blob, ring_levels):
    records = []
    if center_blob is not None:
        records.append(make_label_record("center", center_blob, 0.0, 0.0))

    for ring in ring_levels:
        level = ring["level"]
        for point_index, blob in ring["labels"]:
            phi, psi = ring_reference_angles(
                level,
                point_index,
                ring["expected_count"],
            )
            records.append(make_label_record(f"L{level}_{point_index}", blob, phi, psi))
    return records


def angular_label_lines(name, phi, psi):
    phi_new, theta_new = camera_axis_angles(phi, psi)
    return [
        (name, 0.38),
        (f"ph,ps=({format_angle(phi)},{format_angle(psi)})", 0.25),
        (f"phn,thn=({phi_new:.1f},{theta_new:.1f})", 0.25),
    ]


def label_record_lines(record):
    return [
        (record["label"], 0.38),
        (f"ph,ps=({format_angle(record['phi'])},{format_angle(record['psi'])})", 0.25),
        (f"phn,thn=({record['phi_new']:.1f},{record['theta_new']:.1f})", 0.25),
    ]


def draw_blob_label(display, blob, text, color):
    draw_blob_label_lines(display, blob, [(text, 0.45)], color)


def draw_blob_label_lines(display, blob, lines, color):
    x, y, w, _h = blob["bbox"]
    label_x = x + w + 5
    label_y = max(9, y - 3)
    for text, font_scale in lines:
        cv2.putText(
            display,
            text,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            1,
            cv2.LINE_AA,
        )
        _text_size, baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            1,
        )
        label_y += _text_size[1] + baseline + 2


def draw_blob_boxes(display, blobs, center_blob, upward_line_blobs=None, ring_levels=None):
    upward_line_blobs = upward_line_blobs or []
    ring_levels = ring_levels or []
    label_records = build_label_records(center_blob, ring_levels)
    upward_ids = {id(blob) for blob in upward_line_blobs}
    ring_ids = {
        id(record["blob"])
        for record in label_records
        if record["blob"] is not center_blob
    }

    for blob in blobs:
        if blob is center_blob:
            continue
        x, y, w, h = blob["bbox"]
        center_x, center_y = blob["centroid"]
        if id(blob) in ring_ids:
            color = (0, 165, 255)
            thickness = 2
        elif id(blob) in upward_ids:
            color = (255, 0, 255)
            thickness = 2
        else:
            color = (255, 160, 0)
            thickness = 1
        cv2.rectangle(display, (x, y), (x + w - 1, y + h - 1), color, thickness)
        cv2.circle(
            display,
            (int(round(center_x)), int(round(center_y))),
            2,
            (0, 0, 255),
            -1,
        )

    if center_blob is not None:
        x, y, w, h = center_blob["bbox"]
        center_x, center_y = center_blob["centroid"]
        cv2.rectangle(display, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
        cv2.circle(
            display,
            (int(round(center_x)), int(round(center_y))),
            4,
            (0, 255, 255),
            -1,
        )
        center_record = label_records[0]
        draw_blob_label_lines(display, center_blob, label_record_lines(center_record), (0, 255, 0))

    for record in label_records:
        blob = record["blob"]
        if blob is center_blob:
            continue
        center_x, center_y = blob["centroid"]
        draw_blob_label_lines(display, blob, label_record_lines(record), (0, 165, 255))
        cv2.circle(
            display,
            (int(round(center_x)), int(round(center_y))),
            3,
            (0, 165, 255),
            -1,
        )

    for index, blob in enumerate(upward_line_blobs, start=1):
        if id(blob) in ring_ids:
            continue
        center_x, center_y = blob["centroid"]
        draw_blob_label(display, blob, f"L{index}_1", (255, 0, 255))
        cv2.circle(
            display,
            (int(round(center_x)), int(round(center_y))),
            3,
            (255, 0, 255),
            -1,
        )


def draw_status_panel(display, lines):
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    line_gap = 8
    padding = 9
    text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    panel_width = max(width for width, _height in text_sizes) + (padding * 2)
    panel_height = (
        sum(height for _width, height in text_sizes)
        + line_gap * (len(lines) - 1)
        + padding * 2
    )
    panel_right = min(display.shape[1] - 1, 8 + panel_width)
    panel_bottom = min(display.shape[0] - 1, 8 + panel_height)
    cv2.rectangle(display, (8, 8), (panel_right, panel_bottom), (0, 0, 0), -1)

    baseline_y = 8 + padding
    for line, (_width, height) in zip(lines, text_sizes):
        baseline_y += height
        cv2.putText(
            display,
            line,
            (8 + padding, baseline_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        baseline_y += line_gap


def draw_display(
    image,
    points,
    scale,
    show_clicks,
    blobs=None,
    center_blob=None,
    upward_line_blobs=None,
    ring_levels=None,
    status_lines=None,
    mask_cursor=None,
    mask_radius=None,
):
    if image.ndim == 2:
        display = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        display = image.copy()

    draw_blob_boxes(display, blobs or [], center_blob, upward_line_blobs, ring_levels)

    if mask_cursor is not None and mask_radius is not None:
        cv2.circle(display, mask_cursor, mask_radius, (0, 255, 255), 1, cv2.LINE_AA)

    if show_clicks:
        for index, (x, y) in enumerate(points, start=1):
            cv2.circle(display, (x, y), 8, (0, 0, 255), -1)
            cv2.putText(
                display,
                str(index),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

    if scale < 1.0:
        height, width = display.shape[:2]
        display = cv2.resize(
            display,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    draw_status_panel(display, status_lines or [])
    return display


def main():
    args = parse_args()
    validate_args(args)

    image_paths = collect_images(args.images)
    if not image_paths:
        raise SystemExit(f"No images found from '{args.images}'")

    output_path = Path(args.output)
    save_filtered_dir = Path(args.save_filtered_dir)
    save_filtered_dir.mkdir(parents=True, exist_ok=True)
    save_label_dir = Path(args.save_label_dir)
    save_label_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = None if args.no_mask else Path(args.mask_dir)
    if mask_dir is not None:
        mask_dir.mkdir(parents=True, exist_ok=True)

    points_by_image = load_existing_points(output_path)
    window_name = "fisheye image clicks"
    image_index = 0

    print(f"Found {len(image_paths)} image(s)")
    print(
        "Preview: t: adjust threshold | f: run/toggle filter | "
        "m: mask mode | p: move on to center/line labels | "
        "s: save adjusted PNG"
    )
    print(
        "After move on: left-click: save point | right-click/drag: mask black | "
        "m: mask mode | z: undo mask | c: clear mask | u: undo point | "
        "p: save annotated PNG/CSV | s: save adjusted PNG | "
        "mask size in mask mode: -/[ smaller, +/] larger | "
        "n/right/space: next | left: previous | q/esc: quit"
    )
    print(f"Saving coordinates to: {output_path.resolve()}")
    if args.no_filter:
        print("Displaying original images")
    else:
        print("Displaying black/white threshold previews before center labels")
        print(f"Saving adjusted PNG images to: {save_filtered_dir.resolve()}")
    print(f"Saving annotated PNG images and label CSV files to: {save_label_dir.resolve()}")
    if not args.no_center_box:
        print("Drawing boxes around white blobs; press p to reveal the green center blob")
        if not args.no_up_line_labels:
            print(
                f"After p, annotating {args.up_line_count} upward center-line blobs "
                f"within {args.up_line_max_x_distance:g}px of the center blob"
            )
        if not args.no_l1_ring_labels:
            print(
                "After p, annotating ring labels with requested counts "
                f"{', '.join(str(count) for count in ring_point_counts(args))} "
                f"within radius tolerance {args.l1_ring_radius_tolerance:g}px"
            )
    if mask_dir is not None:
        print(f"Saving manual masks to: {mask_dir.resolve()}")

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    state = {
        "base_image": None,
        "source_gray": None,
        "image": None,
        "image_path": None,
        "image_name": "",
        "filter_stats": None,
        "threshold": args.threshold,
        "filter_enabled": False,
        "adjusting_threshold": False,
        "labels_visible": False,
        "mask": None,
        "mask_history": [],
        "mask_mode": args.start_mask_mode,
        "mask_cursor": None,
        "painting_mask": False,
        "last_mask_point": None,
        "mask_dirty": False,
        "blobs": [],
        "center_blob": None,
        "upward_line_blobs": [],
        "ring_levels": [],
        "scale": 1.0,
        "dirty": True,
    }

    def rebuild_binary_image():
        if args.no_filter or state["source_gray"] is None:
            return
        state["base_image"], state["filter_stats"] = filter_image(
            state["source_gray"],
            args,
            state["threshold"],
            state["filter_enabled"],
        )
        rebuild_image()

    def rebuild_image():
        if state["base_image"] is None:
            return
        state["image"] = apply_manual_mask(state["base_image"], state["mask"])
        state["blobs"] = []
        state["center_blob"] = None
        state["upward_line_blobs"] = []
        state["ring_levels"] = []
        if not args.no_center_box:
            state["blobs"], state["center_blob"] = find_white_blobs(
                state["image"],
                args.center_blob_min_area,
            )
            if state["labels_visible"]:
                upward_line_candidates = find_upward_line_blobs(
                    state["blobs"],
                    state["center_blob"],
                    args.up_line_count,
                    args.up_line_max_x_distance,
                )
                if not args.no_up_line_labels:
                    state["upward_line_blobs"] = upward_line_candidates
                if not args.no_l1_ring_labels:
                    state["ring_levels"] = find_ring_levels(
                        state["blobs"],
                        state["center_blob"],
                        upward_line_candidates,
                        ring_point_counts(args),
                        args.l1_ring_radius_tolerance,
                    )
        state["dirty"] = True

    def save_current_mask():
        if state["mask"] is None or state["image_path"] is None:
            return
        save_manual_mask(mask_dir, state["image_path"], state["mask"])
        state["mask_dirty"] = False

    def push_mask_history():
        if state["mask"] is None:
            return
        state["mask_history"].append(state["mask"].copy())
        state["mask_history"] = state["mask_history"][-20:]

    def adjust_mask_size(delta):
        if state["mask"] is None or not state["mask_mode"]:
            return
        args.mask_brush_radius = max(1, args.mask_brush_radius + delta)
        print(f"{state['image_name']}: mask size {args.mask_brush_radius}px")
        state["dirty"] = True

    def export_current_labels():
        if state["image"] is None or state["image_path"] is None:
            return
        if state["mask_dirty"]:
            save_current_mask()

        records = build_label_records(state["center_blob"], state["ring_levels"])
        points = points_by_image.setdefault(state["image_name"], [])
        annotated = draw_display(
            state["image"],
            points,
            1.0,
            args.show_clicks,
            state["blobs"],
            state["center_blob"],
            state["upward_line_blobs"],
            state["ring_levels"],
        )
        annotated_path = save_annotated_image(
            save_label_dir,
            state["image_path"],
            annotated,
        )
        label_path = save_label_records(save_label_dir, state["image_path"], records)
        if annotated_path is not None:
            print(f"{state['image_name']}: saved annotated image to {annotated_path}")
        print(
            f"{state['image_name']}: saved {len(records)} label row(s) to {label_path}"
        )

    def mouse_to_image(x, y):
        original_x = int(round(x / state["scale"]))
        original_y = int(round(y / state["scale"]))
        height, width = state["image"].shape[:2]
        original_x = max(0, min(width - 1, original_x))
        original_y = max(0, min(height - 1, original_y))
        return original_x, original_y

    def refresh():
        if state["image"] is None:
            return
        points = points_by_image.setdefault(state["image_name"], [])
        center_blob = state["center_blob"] if state["labels_visible"] else None
        status_lines = []
        if state["filter_stats"] is not None and not state["labels_visible"]:
            threshold_kind = "Otsu" if state["threshold"] is None else "manual"
            filter_mode = "on" if state["filter_enabled"] else "off"
            status_lines.append(
                f"Blobs: {len(state['blobs'])} | threshold: "
                f"{state['filter_stats']['threshold']:.1f} {threshold_kind} | "
                f"filter: {filter_mode}"
            )
            status_lines.append("Threshold: t | filter: f | mask mode: m | move on: p")
            status_lines.append("Save adjusted image: s")
            if state["adjusting_threshold"]:
                status_lines.append("Threshold: left/right or -/+ | Otsu: o | done: t")
        elif state["labels_visible"]:
            status_lines.append(f"Blobs: {len(state['blobs'])} | center labels ready")
            status_lines.append("Validate labels | export PNG/CSV: p | adjusted PNG: s")
            status_lines.append("Click points | mask mode: m | next: n | quit: q")
            if state["ring_levels"]:
                ring_counts = [
                    f"L{ring['level']} {len(ring['labels'])}/{ring['expected_count']}"
                    for ring in state["ring_levels"]
                ]
                for start in range(0, len(ring_counts), 4):
                    status_lines.append(
                        f"Ring labels: {' '.join(ring_counts[start:start + 4])}"
                    )
        if state["mask_mode"] and state["mask"] is not None:
            status_lines.append(
                f"Mask size: {args.mask_brush_radius}px | -/[ smaller | +/] larger"
            )
        display = draw_display(
            state["image"],
            points,
            state["scale"],
            args.show_clicks,
            state["blobs"],
            center_blob,
            state["upward_line_blobs"],
            state["ring_levels"],
            status_lines,
            state["mask_cursor"] if state["mask_mode"] else None,
            args.mask_brush_radius if state["mask_mode"] else None,
        )
        filter_text = ""
        if state["filter_stats"] is not None:
            filter_text = f" | threshold {state['filter_stats']['threshold']:.1f}"
        mode_text = ""
        if state["mask"] is not None:
            mode = "mask" if state["mask_mode"] else "points"
            mode_text = f" | mode {mode} | brush {args.mask_brush_radius}px"
        blob_text = f" | blobs {len(state['blobs'])}"
        if state["center_blob"] is not None:
            if state["labels_visible"]:
                x, y, w, h = state["center_blob"]["bbox"]
                blob_text += f" | center {x},{y},{w}x{h}"
                if state["upward_line_blobs"]:
                    blob_text += f" | up labels {len(state['upward_line_blobs'])}"
                if state["ring_levels"]:
                    ring_label_count = sum(
                        len(ring["labels"]) for ring in state["ring_levels"]
                    )
                    blob_text += f" | ring labels {ring_label_count}"
        title = (
            f"{state['image_name']} | {len(points)} point(s)"
            f"{filter_text}{mode_text}{blob_text}"
        )
        cv2.imshow(window_name, display)
        cv2.setWindowTitle(window_name, title)
        state["dirty"] = False

    def on_mouse(event, x, y, _flags, _userdata):
        if state["image"] is None:
            return
        can_mask = state["mask"] is not None
        if can_mask and state["mask_mode"]:
            state["mask_cursor"] = mouse_to_image(x, y)
            state["dirty"] = True

        if can_mask and state["painting_mask"]:
            if event == cv2.EVENT_MOUSEMOVE:
                current_point = mouse_to_image(x, y)
                paint_mask(
                    state["mask"],
                    state["last_mask_point"],
                    current_point,
                    args.mask_brush_radius,
                )
                state["last_mask_point"] = current_point
                state["mask_dirty"] = True
                rebuild_image()
                return
            if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                state["painting_mask"] = False
                state["last_mask_point"] = None
                if state["mask_dirty"]:
                    save_current_mask()
                    print(f"{state['image_name']}: saved manual mask")
                return

        should_start_mask = can_mask and (
            event == cv2.EVENT_RBUTTONDOWN
            or (state["mask_mode"] and event == cv2.EVENT_LBUTTONDOWN)
        )
        if should_start_mask:
            current_point = mouse_to_image(x, y)
            push_mask_history()
            paint_mask(state["mask"], None, current_point, args.mask_brush_radius)
            state["painting_mask"] = True
            state["last_mask_point"] = current_point
            state["mask_dirty"] = True
            rebuild_image()
            return

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if not state["labels_visible"]:
            print(f"{state['image_name']}: press p before saving clicked points")
            return

        original_x, original_y = mouse_to_image(x, y)

        points = points_by_image.setdefault(state["image_name"], [])
        points.append((original_x, original_y))
        save_points(output_path, points_by_image)
        print(f"{state['image_name']}: saved ({original_x}, {original_y})")
        state["dirty"] = True

    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        image_path = image_paths[image_index]
        image, filter_stats, source_gray = load_display_image(
            image_path,
            args,
            args.threshold,
            False,
        )
        if image is None:
            print(f"[skip] unreadable image: {image_path}")
            image_index = (image_index + 1) % len(image_paths)
            continue

        if filter_stats is not None:
            print(
                f"{image_path.name}: threshold={filter_stats['threshold']:.1f} "
                f"white_px={filter_stats['white_pixels']} "
                f"kept={filter_stats['kept_components']} "
                f"removed={filter_stats['removed_components']}"
            )

        state["base_image"] = image
        state["source_gray"] = source_gray
        state["image_path"] = image_path
        state["image_name"] = image_path.name
        state["filter_stats"] = filter_stats
        state["threshold"] = args.threshold
        state["filter_enabled"] = False
        state["adjusting_threshold"] = False
        state["labels_visible"] = args.no_filter
        state["mask"] = (
            None if args.no_mask else load_manual_mask(mask_dir, image_path, image.shape)
        )
        state["mask_history"] = []
        state["mask_cursor"] = None
        state["painting_mask"] = False
        state["last_mask_point"] = None
        state["mask_dirty"] = False
        rebuild_image()
        state["scale"], _ = display_scale(
            state["image"],
            args.max_display_width,
            args.max_display_height,
        )
        while True:
            if state["dirty"]:
                refresh()

            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                if state["mask_dirty"]:
                    save_current_mask()
                cv2.destroyAllWindows()
                return
            if (
                state["adjusting_threshold"]
                and key in (ord("-"), ord("_"), ord("["), 81)
            ):
                state["threshold"] = max(0.0, float(state["threshold"]) - 1.0)
                state["labels_visible"] = False
                rebuild_binary_image()
                continue
            if (
                state["adjusting_threshold"]
                and key in (ord("="), ord("+"), ord("]"), 83)
            ):
                state["threshold"] = min(255.0, float(state["threshold"]) + 1.0)
                state["labels_visible"] = False
                rebuild_binary_image()
                continue
            if key == ord("o") and state["filter_stats"] is not None:
                state["threshold"] = None
                state["adjusting_threshold"] = False
                state["labels_visible"] = False
                print(f"{state['image_name']}: using Otsu threshold")
                rebuild_binary_image()
                continue
            if key == ord("t") and state["filter_stats"] is not None:
                if not state["adjusting_threshold"]:
                    state["labels_visible"] = False
                    if state["threshold"] is None:
                        state["threshold"] = state["filter_stats"]["threshold"]
                        rebuild_binary_image()
                    else:
                        rebuild_image()
                    state["adjusting_threshold"] = True
                    print(
                        f"{state['image_name']}: threshold controls active "
                        "(left/right or -/+ adjust, o returns to Otsu)"
                    )
                else:
                    state["adjusting_threshold"] = False
                    state["dirty"] = True
                    print(
                        f"{state['image_name']}: threshold "
                        f"{state['filter_stats']['threshold']:.1f}"
                    )
                continue
            if key == ord("f") and state["filter_stats"] is not None:
                state["filter_enabled"] = not state["filter_enabled"]
                state["labels_visible"] = False
                state["adjusting_threshold"] = False
                mode = "on" if state["filter_enabled"] else "off"
                print(f"{state['image_name']}: filter {mode}")
                rebuild_binary_image()
                continue
            if key == ord("p"):
                if not state["labels_visible"]:
                    state["labels_visible"] = True
                    state["adjusting_threshold"] = False
                    rebuild_image()
                    print(f"{state['image_name']}: showing center and line labels")
                else:
                    export_current_labels()
                continue
            if key in (ord("n"), ord(" "), 83):
                if state["mask_dirty"]:
                    save_current_mask()
                image_index = (image_index + 1) % len(image_paths)
                break
            if key == 81:
                if state["mask_dirty"]:
                    save_current_mask()
                image_index = (image_index - 1) % len(image_paths)
                break
            if key == ord("u"):
                points = points_by_image.setdefault(state["image_name"], [])
                if points:
                    removed = points.pop()
                    save_points(output_path, points_by_image)
                    print(f"{state['image_name']}: removed {removed}")
                    state["dirty"] = True
            if key == ord("m") and state["mask"] is not None:
                state["mask_mode"] = not state["mask_mode"]
                if not state["mask_mode"]:
                    state["mask_cursor"] = None
                mode = "mask" if state["mask_mode"] else "points"
                print(f"{state['image_name']}: mode {mode}")
                state["dirty"] = True
            if (
                state["mask_mode"]
                and key in (ord("-"), ord("_"), ord("["))
            ):
                adjust_mask_size(-2)
                continue
            if (
                state["mask_mode"]
                and key in (ord("="), ord("+"), ord("]"))
            ):
                adjust_mask_size(2)
                continue
            if key == ord("z") and state["mask"] is not None:
                if state["mask_history"]:
                    state["mask"] = state["mask_history"].pop()
                    rebuild_image()
                    save_current_mask()
                    print(f"{state['image_name']}: undone last mask stroke")
            if key == ord("c") and state["mask"] is not None:
                push_mask_history()
                state["mask"][:] = 255
                rebuild_image()
                state["mask_dirty"] = True
                save_current_mask()
                print(f"{state['image_name']}: cleared manual mask")
            if key == ord("s") and state["image"] is not None:
                if state["mask_dirty"]:
                    save_current_mask()
                adjusted_output_path = save_adjusted_image(
                    save_filtered_dir,
                    state["image_path"],
                    state["image"],
                )
                if adjusted_output_path is not None:
                    print(f"{state['image_name']}: saved adjusted image to {adjusted_output_path}")

if __name__ == "__main__":
    main()
