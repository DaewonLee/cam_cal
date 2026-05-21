#!/usr/bin/env python3
"""
Calibrate an ultra-wide/fisheye camera from ChArUco board images.

This is meant for your 220 degree FOV CSI cameras. It uses ChArUco detection
like calib_charuco.py, but calibrates with OpenCV's fisheye model instead of
the pinhole/rational model.

Examples:
    ./calib_charuco_fisheye.py --images calib_imgs_right --output fisheye_right.yaml
    ./calib_charuco_fisheye.py --images calib_imgs_left --output fisheye_left.yaml
"""

from __future__ import annotations

import argparse
import glob
import math
import os
from pathlib import Path

import cv2
import numpy as np


if not hasattr(cv2, "aruco"):
    raise SystemExit("OpenCV aruco module is required. Install an OpenCV contrib build.")
if not hasattr(cv2, "fisheye"):
    raise SystemExit("OpenCV fisheye module is required.")


ARUCO_DICTIONARIES = {
    name: getattr(cv2.aruco, name)
    for name in dir(cv2.aruco)
    if name.startswith("DICT_")
}

FAMILY_ALIASES = {
    "DICT_4X4": ["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000"],
    "DICT_5X5": ["DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000"],
    "DICT_6X6": ["DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000"],
    "DICT_7X7": ["DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate an OpenCV fisheye camera model from ChArUco images."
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
        default="fisheye_charuco.yaml",
        help="Output YAML path. Default: fisheye_charuco.yaml",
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
        default=100,
        help=(
            "Use at most this many valid images, keeping the ones with the most "
            "detected ChArUco corners. Default: 100"
        ),
    )
    parser.add_argument(
        "--initial-fov-deg",
        type=float,
        default=220.0,
        help=(
            "Initial equidistant FOV guess for fisheye calibration. "
            "Set <=0 to let OpenCV initialize K. Default: 220"
        ),
    )
    parser.add_argument(
        "--no-auto-swap",
        action="store_true",
        help="Do not try the swapped board layout (squares-x <-> squares-y).",
    )
    parser.add_argument(
        "--no-check-cond",
        action="store_true",
        help="Disable cv2.fisheye.CALIB_CHECK_COND if calibration is rejected.",
    )
    parser.add_argument(
        "--free-skew",
        action="store_true",
        help="Estimate camera skew instead of fixing it to zero.",
    )
    parser.add_argument(
        "--fix-principal-point",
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


def normalize_dictionary_name(name: str) -> str:
    normalized = name.strip().upper().replace("-", "_")
    if not normalized.startswith("DICT_"):
        normalized = f"DICT_{normalized}"
    return normalized


def resolve_dictionary_candidates(name: str) -> list[str]:
    normalized = normalize_dictionary_name(name)
    if normalized in ARUCO_DICTIONARIES:
        return [normalized]
    if normalized in FAMILY_ALIASES:
        return FAMILY_ALIASES[normalized]
    raise SystemExit(
        f"Unsupported dictionary '{name}'. Try one of: "
        f"{', '.join(sorted(ARUCO_DICTIONARIES))}"
    )


def collect_images(images_arg: str) -> list[str]:
    image_dir = Path(images_arg)
    if image_dir.is_dir():
        image_paths: list[str] = []
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
            image_paths.extend(str(path) for path in sorted(image_dir.glob(pattern)))
        return sorted(image_paths)
    return sorted(glob.glob(images_arg))


def create_charuco_board(args: argparse.Namespace, dictionary_name: str):
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[dictionary_name])
    square_size_m = args.square_size_mm / 1000.0
    marker_size_m = args.marker_size_mm / 1000.0

    if hasattr(cv2.aruco, "CharucoBoard_create"):
        board = cv2.aruco.CharucoBoard_create(
            args.squares_x,
            args.squares_y,
            square_size_m,
            marker_size_m,
            dictionary,
        )
    else:
        board = cv2.aruco.CharucoBoard(
            (args.squares_x, args.squares_y),
            square_size_m,
            marker_size_m,
            dictionary,
        )
    return dictionary, board


def get_chessboard_corners(board) -> np.ndarray:
    if hasattr(board, "getChessboardCorners"):
        return board.getChessboardCorners()
    return board.chessboardCorners


def detect_charuco(
    image_paths: list[str],
    board,
    dictionary,
    min_corners: int,
    show_detections: bool = False,
    detection_delay_ms: int = 50,
    quiet: bool = False,
) -> dict:
    charuco_corners_all = []
    charuco_ids_all = []
    used_paths = []
    image_size = None
    total_corners = 0

    for image_path in image_paths:
        image = cv2.imread(image_path)
        if image is None:
            if not quiet:
                print(f"[skip] unreadable image: {image_path}")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = gray.shape[::-1]

        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise SystemExit(
                f"Image size mismatch: expected {image_size}, got {current_size} in {image_path}"
            )

        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
        if marker_ids is None or len(marker_ids) < 2:
            if not quiet:
                count = 0 if marker_ids is None else len(marker_ids)
                print(f"[skip] only {count} markers: {image_path}")
            continue

        _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, board
        )

        if charuco_ids is None or charuco_corners is None or len(charuco_ids) < min_corners:
            if not quiet:
                count = 0 if charuco_ids is None else len(charuco_ids)
                print(f"[skip] only {count} ChArUco corners: {image_path}")
            continue

        charuco_corners_all.append(charuco_corners.astype(np.float64))
        charuco_ids_all.append(charuco_ids.astype(np.int32))
        used_paths.append(image_path)
        total_corners += len(charuco_ids)

        if not quiet:
            print(f"[ok] {image_path}: {len(charuco_ids)} ChArUco corners")

        if show_detections:
            vis = image.copy()
            cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids)
            cv2.imshow("accepted ChArUco detections", vis)
            key = cv2.waitKey(max(1, detection_delay_ms)) & 0xFF
            if key in (27, ord("q")):
                show_detections = False

    return {
        "charuco_corners": charuco_corners_all,
        "charuco_ids": charuco_ids_all,
        "used_paths": used_paths,
        "image_size": image_size,
        "total_corners": total_corners,
    }


def choose_configuration(image_paths: list[str], args: argparse.Namespace):
    candidates = resolve_dictionary_candidates(args.dictionary)
    layout_candidates = [(args.squares_x, args.squares_y)]
    swapped_layout = (args.squares_y, args.squares_x)
    if not args.no_auto_swap and swapped_layout != layout_candidates[0]:
        layout_candidates.append(swapped_layout)

    best = None
    for squares_x, squares_y in layout_candidates:
        trial_args = argparse.Namespace(**vars(args))
        trial_args.squares_x = squares_x
        trial_args.squares_y = squares_y

        for dictionary_name in candidates:
            dictionary, board = create_charuco_board(trial_args, dictionary_name)
            result = detect_charuco(
                image_paths=image_paths,
                board=board,
                dictionary=dictionary,
                min_corners=args.min_corners,
                quiet=True,
            )
            score = (len(result["charuco_corners"]), result["total_corners"])
            if best is None or score > best["score"]:
                best = {
                    "dictionary_name": dictionary_name,
                    "dictionary": dictionary,
                    "board": board,
                    "score": score,
                    "squares_x": squares_x,
                    "squares_y": squares_y,
                }

    if best is None or best["score"][0] == 0:
        raise SystemExit(
            "Could not detect a usable ChArUco board with the requested dictionary family."
        )

    print(
        "Selected board:",
        f"{best['squares_x']} x {best['squares_y']}",
        "| dictionary:",
        best["dictionary_name"],
        f"({best['score'][0]} valid images, {best['score'][1]} total corners)",
    )
    return (
        best["dictionary_name"],
        best["dictionary"],
        best["board"],
        best["squares_x"],
        best["squares_y"],
    )


def keep_best_detections(result: dict, max_images: int | None) -> dict:
    if max_images is None or max_images <= 0:
        return result
    if len(result["charuco_corners"]) <= max_images:
        return result

    packed = list(
        zip(
            result["used_paths"],
            result["charuco_corners"],
            result["charuco_ids"],
        )
    )
    packed.sort(key=lambda item: len(item[2]), reverse=True)
    packed = packed[:max_images]

    return {
        "used_paths": [item[0] for item in packed],
        "charuco_corners": [item[1] for item in packed],
        "charuco_ids": [item[2] for item in packed],
        "image_size": result["image_size"],
        "total_corners": sum(len(item[2]) for item in packed),
    }


def build_fisheye_points(result: dict, board) -> tuple[list[np.ndarray], list[np.ndarray]]:
    # OpenCV's fisheye extrinsic initializer is numerically sensitive when
    # ChArUco object points are expressed in meters for small boards. Use
    # millimeters for stable initialization; K/D are unaffected by this scale.
    chessboard_corners = get_chessboard_corners(board).astype(np.float64) * 1000.0
    object_points_all = []
    image_points_all = []

    for charuco_corners, charuco_ids in zip(
        result["charuco_corners"], result["charuco_ids"]
    ):
        object_points = chessboard_corners[charuco_ids.flatten()]
        object_points_all.append(object_points.reshape(1, -1, 3).astype(np.float64))
        image_points_all.append(charuco_corners.reshape(1, -1, 2).astype(np.float64))

    return object_points_all, image_points_all


def make_initial_camera_matrix(image_size: tuple[int, int], initial_fov_deg: float) -> np.ndarray:
    width, height = image_size
    if initial_fov_deg <= 0:
        return np.zeros((3, 3), dtype=np.float64)

    half_fov_rad = math.radians(initial_fov_deg) / 2.0
    if half_fov_rad <= 0 or half_fov_rad >= math.pi:
        raise SystemExit("--initial-fov-deg must be between 0 and 360")

    focal = (min(width, height) / 2.0) / half_fov_rad
    return np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def calibration_flags(args: argparse.Namespace) -> int:
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
    if args.initial_fov_deg > 0:
        flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    if not args.no_check_cond:
        flags |= cv2.fisheye.CALIB_CHECK_COND
    if not args.free_skew:
        flags |= cv2.fisheye.CALIB_FIX_SKEW
    if args.fix_principal_point:
        flags |= cv2.fisheye.CALIB_FIX_PRINCIPAL_POINT
    return flags


def compute_view_errors(
    object_points_all: list[np.ndarray],
    image_points_all: list[np.ndarray],
    rvecs: list[np.ndarray],
    tvecs: list[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> list[float]:
    view_errors = []

    for object_points, image_points, rvec, tvec in zip(
        object_points_all, image_points_all, rvecs, tvecs
    ):
        reprojected, _ = cv2.fisheye.projectPoints(
            object_points, rvec, tvec, camera_matrix, dist_coeffs
        )
        residual = image_points.reshape(-1, 2) - reprojected.reshape(-1, 2)
        error = np.sqrt(np.mean(np.sum(residual * residual, axis=1)))
        view_errors.append(float(error))

    return view_errors


def save_yaml(
    output_path: str,
    args: argparse.Namespace,
    dictionary_name: str,
    image_size: tuple[int, int],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rms: float,
    view_errors: list[float],
    valid_images: int,
    flags: int,
) -> None:
    fs = cv2.FileStorage(output_path, cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise SystemExit(f"Failed to open output file: {output_path}")

    fs.write("model", "opencv_fisheye_charuco")
    fs.write("dictionary", dictionary_name)
    fs.write("squares_x", int(args.squares_x))
    fs.write("squares_y", int(args.squares_y))
    fs.write("square_size_mm", float(args.square_size_mm))
    fs.write("marker_size_mm", float(args.marker_size_mm))
    fs.write("object_point_units", "millimeters")
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("valid_images", int(valid_images))
    fs.write("fisheye_flags", int(flags))
    fs.write("rms", float(rms))
    fs.write("mean_view_error", float(np.mean(view_errors) if view_errors else 0.0))
    fs.write("max_view_error", float(np.max(view_errors) if view_errors else 0.0))
    fs.write("K", camera_matrix)
    fs.write("D", dist_coeffs)
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeffs)
    fs.release()


def validate_args(args: argparse.Namespace) -> None:
    if args.marker_size_mm >= args.square_size_mm:
        raise SystemExit("marker-size-mm must be smaller than square-size-mm")
    if args.squares_x < 2 or args.squares_y < 2:
        raise SystemExit("squares-x and squares-y must be at least 2")
    if args.min_corners < 4:
        raise SystemExit("--min-corners must be at least 4")
    if args.min_valid_images < 3:
        raise SystemExit("--min-valid-images must be at least 3")


def main() -> int:
    args = parse_args()
    validate_args(args)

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

    valid_images = len(result["charuco_corners"])
    if result["image_size"] is None or valid_images < args.min_valid_images:
        raise SystemExit(
            f"Need at least {args.min_valid_images} valid images, found {valid_images}"
        )

    limited = keep_best_detections(result, args.max_images)
    if len(limited["charuco_corners"]) != valid_images:
        print(
            f"Keeping the best {len(limited['charuco_corners'])} images "
            f"out of {valid_images} valid detections"
        )
    result = limited
    valid_images = len(result["charuco_corners"])

    object_points_all, image_points_all = build_fisheye_points(result, board)

    camera_matrix = make_initial_camera_matrix(
        result["image_size"], args.initial_fov_deg
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(valid_images)]
    tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(valid_images)]
    flags = calibration_flags(args)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        300,
        1e-8,
    )

    try:
        rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.fisheye.calibrate(
            object_points_all,
            image_points_all,
            result["image_size"],
            camera_matrix,
            dist_coeffs,
            rvecs,
            tvecs,
            flags,
            criteria,
        )
    except cv2.error as exc:
        if not args.no_check_cond:
            print(
                "\nCalibration failed. If the error is an ill-conditioned matrix, "
                "try adding --no-check-cond after collecting more varied images."
            )
        raise

    view_errors = compute_view_errors(
        object_points_all=object_points_all,
        image_points_all=image_points_all,
        rvecs=rvecs,
        tvecs=tvecs,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )

    save_yaml(
        output_path=args.output,
        args=args,
        dictionary_name=dictionary_name,
        image_size=result["image_size"],
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rms=rms,
        view_errors=view_errors,
        valid_images=valid_images,
        flags=flags,
    )

    print("\n=== Fisheye ChArUco calibration complete ===")
    print(f"Dictionary: {dictionary_name}")
    print(f"Used images: {valid_images}/{len(image_paths)}")
    print(f"Image size: {result['image_size'][0]} x {result['image_size'][1]}")
    print(f"RMS reprojection error: {rms:.6f}")
    print(f"Mean per-view error: {np.mean(view_errors):.6f}")
    print(f"Max per-view error: {np.max(view_errors):.6f}")
    print("K:")
    print(camera_matrix)
    print("D:")
    print(dist_coeffs.ravel())
    print(f"Saved YAML: {os.path.abspath(args.output)}")
    print(
        "\nNote: OpenCV fisheye is a practical calibration model, but a true 220 degree "
        "lens can exceed what this model represents perfectly at the far edges. "
        "Use an omnidirectional model if full-edge geometry is critical."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
