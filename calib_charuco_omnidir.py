#!/usr/bin/env python3
"""
Calibrate a 220 degree FOV camera from ChArUco board images.

This script reuses the ChArUco detection workflow from calib_charuco.py, but
calibrates OpenCV's omnidirectional CMei camera model. This is a better match
than pinhole or standard fisheye for lenses that see beyond 180 degrees.

Examples:
    ./calib_charuco_omnidir.py --images calib_imgs_right --output omnidir_right.yaml
    ./calib_charuco_omnidir.py --images calib_imgs_left --output omnidir_left.yaml
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from calib_charuco_fisheye import (
    build_fisheye_points,
    choose_configuration,
    collect_images,
    detect_charuco,
    keep_best_detections,
    make_initial_camera_matrix,
    validate_args as validate_board_args,
)


if not hasattr(cv2, "omnidir"):
    raise SystemExit(
        "OpenCV omnidir module is required. Install an OpenCV contrib build."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate an OpenCV omnidirectional camera model from ChArUco images."
    )
    parser.add_argument(
        "--images",
        default="calib_imgs_right",
        help="Image directory or glob pattern. Default: calib_imgs_right",
    )
    parser.add_argument("--squares-x", type=int, default=9, help="Board squares along X.")
    parser.add_argument("--squares-y", type=int, default=14, help="Board squares along Y.")
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=20.0,
        help="Chessboard square size in millimeters.",
    )
    parser.add_argument(
        "--marker-size-mm",
        type=float,
        default=15.0,
        help="ArUco marker size in millimeters.",
    )
    parser.add_argument(
        "--dictionary",
        default="dict_5x5",
        help=(
            "ArUco dictionary name. Exact values like DICT_5X5_250 are supported. "
            "A family alias like dict_5x5 will auto-try 50/100/250/1000."
        ),
    )
    parser.add_argument(
        "--output",
        default="omnidir_charuco.yaml",
        help="Output YAML path. Default: omnidir_charuco.yaml",
    )
    parser.add_argument(
        "--min-corners",
        type=int,
        default=12,
        help="Minimum detected ChArUco corners per image to accept it.",
    )
    parser.add_argument(
        "--min-valid-images",
        type=int,
        default=15,
        help="Minimum accepted images required for calibration.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=50,
        help=(
            "Use at most this many valid images, keeping the ones with the most "
            "detected ChArUco corners. Default: 50"
        ),
    )
    parser.add_argument(
        "--initial-fov-deg",
        type=float,
        default=220.0,
        help="Initial FOV guess used to initialize K. Default: 220",
    )
    parser.add_argument(
        "--initial-xi",
        type=float,
        default=1.0,
        help="Initial omnidirectional xi guess. Default: 1.0",
    )
    parser.add_argument(
        "--no-auto-swap",
        action="store_true",
        help="Do not try the swapped board layout (squares-x <-> squares-y).",
    )
    parser.add_argument(
        "--free-skew",
        action="store_true",
        help="Estimate camera skew instead of fixing it to zero.",
    )
    parser.add_argument(
        "--fix-center",
        action="store_true",
        help="Keep the principal point fixed at the image center initial guess.",
    )
    parser.add_argument(
        "--show-detections",
        action="store_true",
        help="Show accepted ChArUco detections while loading images.",
    )
    parser.add_argument(
        "--detection-delay-ms",
        type=int,
        default=50,
        help="Delay for --show-detections preview windows.",
    )
    return parser.parse_args()


def omnidir_flags(args: argparse.Namespace) -> int:
    flags = cv2.omnidir.CALIB_USE_GUESS
    if not args.free_skew:
        flags |= cv2.omnidir.CALIB_FIX_SKEW
    if args.fix_center:
        flags |= cv2.omnidir.CALIB_FIX_CENTER
    return flags


def compute_view_errors(
    object_points_all: list[np.ndarray],
    image_points_all: list[np.ndarray],
    rvecs: list[np.ndarray],
    tvecs: list[np.ndarray],
    used_indices: list[int],
    camera_matrix: np.ndarray,
    xi: np.ndarray,
    dist_coeffs: np.ndarray,
) -> list[float]:
    errors = []
    for output_i, source_i in enumerate(used_indices):
        reprojected, _ = cv2.omnidir.projectPoints(
            object_points_all[source_i],
            rvecs[output_i],
            tvecs[output_i],
            camera_matrix,
            float(np.asarray(xi).ravel()[0]),
            dist_coeffs,
        )
        residual = image_points_all[source_i].reshape(-1, 2) - reprojected.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(residual * residual, axis=1)))))
    return errors


def save_yaml(
    output_path: str,
    args: argparse.Namespace,
    dictionary_name: str,
    image_size: tuple[int, int],
    camera_matrix: np.ndarray,
    xi: np.ndarray,
    dist_coeffs: np.ndarray,
    rms: float,
    view_errors: list[float],
    detected_images: int,
    used_images: int,
    flags: int,
) -> None:
    fs = cv2.FileStorage(output_path, cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise SystemExit(f"Failed to open output file: {output_path}")

    fs.write("model", "opencv_omnidir_charuco")
    fs.write("dictionary", dictionary_name)
    fs.write("squares_x", int(args.squares_x))
    fs.write("squares_y", int(args.squares_y))
    fs.write("square_size_mm", float(args.square_size_mm))
    fs.write("marker_size_mm", float(args.marker_size_mm))
    fs.write("object_point_units", "millimeters")
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("detected_images", int(detected_images))
    fs.write("used_images", int(used_images))
    fs.write("omnidir_flags", int(flags))
    fs.write("rms", float(rms))
    fs.write("mean_view_error", float(np.mean(view_errors) if view_errors else 0.0))
    fs.write("max_view_error", float(np.max(view_errors) if view_errors else 0.0))
    fs.write("K", camera_matrix)
    fs.write("xi", xi)
    fs.write("D", dist_coeffs)
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeffs)
    fs.release()


def main() -> int:
    args = parse_args()
    validate_board_args(args)
    if args.initial_xi <= 0:
        raise SystemExit("--initial-xi must be positive")

    image_paths = collect_images(args.images)
    if not image_paths:
        raise SystemExit(f"No images found from '{args.images}'")

    print(f"Found {len(image_paths)} images")
    (
        dictionary_name,
        dictionary,
        board,
        selected_squares_x,
        selected_squares_y,
    ) = choose_configuration(image_paths, args)
    args.squares_x = selected_squares_x
    args.squares_y = selected_squares_y

    result = detect_charuco(
        image_paths=image_paths,
        board=board,
        dictionary=dictionary,
        min_corners=args.min_corners,
        show_detections=args.show_detections,
        detection_delay_ms=args.detection_delay_ms,
        quiet=False,
    )

    if args.show_detections:
        cv2.destroyAllWindows()

    detected_images = len(result["charuco_corners"])
    if result["image_size"] is None or detected_images < args.min_valid_images:
        raise SystemExit(
            f"Need at least {args.min_valid_images} valid images, found {detected_images}"
        )

    limited = keep_best_detections(result, args.max_images)
    if len(limited["charuco_corners"]) != detected_images:
        print(
            f"Keeping the best {len(limited['charuco_corners'])} images "
            f"out of {detected_images} valid detections"
        )
    result = limited
    object_points_all, image_points_all = build_fisheye_points(result, board)

    camera_matrix = make_initial_camera_matrix(
        result["image_size"], args.initial_fov_deg
    )
    xi = np.array([[args.initial_xi]], dtype=np.float64)
    dist_coeffs = np.zeros((1, 4), dtype=np.float64)
    flags = omnidir_flags(args)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        300,
        1e-8,
    )

    rms, camera_matrix, xi, dist_coeffs, rvecs, tvecs, idx = cv2.omnidir.calibrate(
        object_points_all,
        image_points_all,
        result["image_size"],
        camera_matrix,
        xi,
        dist_coeffs,
        flags,
        criteria,
    )

    used_indices = (
        [int(value) for value in idx.flatten()]
        if idx is not None and len(idx) > 0
        else list(range(len(rvecs)))
    )
    view_errors = compute_view_errors(
        object_points_all=object_points_all,
        image_points_all=image_points_all,
        rvecs=rvecs,
        tvecs=tvecs,
        used_indices=used_indices,
        camera_matrix=camera_matrix,
        xi=xi,
        dist_coeffs=dist_coeffs,
    )

    save_yaml(
        output_path=args.output,
        args=args,
        dictionary_name=dictionary_name,
        image_size=result["image_size"],
        camera_matrix=camera_matrix,
        xi=xi,
        dist_coeffs=dist_coeffs,
        rms=rms,
        view_errors=view_errors,
        detected_images=detected_images,
        used_images=len(used_indices),
        flags=flags,
    )

    print("\n=== Omnidirectional ChArUco calibration complete ===")
    print(f"Dictionary: {dictionary_name}")
    print(f"Detected images: {detected_images}/{len(image_paths)}")
    print(f"Used images: {len(used_indices)}")
    print(f"Image size: {result['image_size'][0]} x {result['image_size'][1]}")
    print(f"RMS reprojection error: {rms:.6f}")
    print(f"Mean per-view error: {np.mean(view_errors):.6f}")
    print(f"Max per-view error: {np.max(view_errors):.6f}")
    print("K:")
    print(camera_matrix)
    print("xi:")
    print(xi.ravel())
    print("D:")
    print(dist_coeffs.ravel())
    print(f"Saved YAML: {os.path.abspath(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
