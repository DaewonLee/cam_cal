#!/usr/bin/env python3
import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calibrate a pinhole camera from ChArUco board images."
    )
    parser.add_argument(
        "--images",
        default="calib_imgs_left",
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
        default="pinhole_calib_left_model7.yaml",
        help="Output YAML path. Default: pinhole_calib_left_model7.yaml",
    )
    parser.add_argument(
        "--min-corners",
        type=int,
        default=10,
        help="Minimum detected ChArUco corners per image to accept it.",
    )
    parser.add_argument(
        "--min-valid-images",
        type=int,
        default=10,
        help="Minimum accepted images required for calibration.",
    )
    parser.add_argument(
        "--rational-model",
        action="store_true",
        help="Estimate k4, k5, k6 in addition to the standard distortion terms.",
    )
    parser.add_argument(
        "--fix-k3-up",
        action="store_true",
        help="Fix k3, k4, k5, and k6 to zero for a simpler distortion model.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=80,
        help=(
            "Use at most this many valid images, keeping the ones with the most "
            "detected ChArUco corners. Default: 80"
        ),
    )
    parser.add_argument(
        "--no-auto-swap",
        action="store_true",
        help="Do not try the swapped board layout (squares-x <-> squares-y).",
    )
    return parser.parse_args()


def normalize_dictionary_name(name):
    normalized = name.strip().upper().replace("-", "_")
    if not normalized.startswith("DICT_"):
        normalized = f"DICT_{normalized}"
    return normalized


def resolve_dictionary_candidates(name):
    normalized = normalize_dictionary_name(name)
    if normalized in ARUCO_DICTIONARIES:
        return [normalized]
    if normalized in FAMILY_ALIASES:
        return FAMILY_ALIASES[normalized]
    raise SystemExit(
        f"Unsupported dictionary '{name}'. Try one of: "
        f"{', '.join(sorted(ARUCO_DICTIONARIES))}"
    )


def collect_images(images_arg):
    image_dir = Path(images_arg)
    if image_dir.is_dir():
        image_paths = []
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
            image_paths.extend(str(path) for path in sorted(image_dir.glob(pattern)))
        return sorted(image_paths)
    return sorted(glob.glob(images_arg))


def create_board(args, dictionary_name):
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[dictionary_name])
    board = cv2.aruco.CharucoBoard_create(
        args.squares_x,
        args.squares_y,
        args.square_size_mm / 1000.0,
        args.marker_size_mm / 1000.0,
        dictionary,
    )
    return dictionary, board


def detect_charuco(image_paths, board, dictionary, min_corners, quiet=False):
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

        charuco_corners_all.append(charuco_corners)
        charuco_ids_all.append(charuco_ids)
        used_paths.append(image_path)
        total_corners += len(charuco_ids)

        if not quiet:
            print(f"[ok] {image_path}: {len(charuco_ids)} ChArUco corners")

    return {
        "charuco_corners": charuco_corners_all,
        "charuco_ids": charuco_ids_all,
        "used_paths": used_paths,
        "image_size": image_size,
        "total_corners": total_corners,
    }


def choose_configuration(image_paths, args):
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
            dictionary, board = create_board(trial_args, dictionary_name)
            result = detect_charuco(
                image_paths, board, dictionary, args.min_corners, quiet=True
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


def calibration_flags(args):
    flags = 0
    if args.rational_model:
        flags |= cv2.CALIB_RATIONAL_MODEL
    if args.fix_k3_up:
        flags |= cv2.CALIB_FIX_K3
        flags |= cv2.CALIB_FIX_K4
        flags |= cv2.CALIB_FIX_K5
        flags |= cv2.CALIB_FIX_K6
    return flags


def get_chessboard_corners(board):
    if hasattr(board, "getChessboardCorners"):
        return board.getChessboardCorners()
    return board.chessboardCorners


def compute_view_errors(board, charuco_ids_all, charuco_corners_all, rvecs, tvecs, camera_matrix, dist_coeffs):
    chessboard_corners = get_chessboard_corners(board)
    view_errors = []

    for charuco_ids, charuco_corners, rvec, tvec in zip(
        charuco_ids_all, charuco_corners_all, rvecs, tvecs
    ):
        object_points = chessboard_corners[charuco_ids.flatten()]
        reprojected, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera_matrix, dist_coeffs
        )
        error = cv2.norm(charuco_corners, reprojected, cv2.NORM_L2) / len(reprojected)
        view_errors.append(float(error))

    return view_errors


def keep_best_detections(result, max_images):
    if max_images is None or len(result["charuco_corners"]) <= max_images:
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


def save_yaml(output_path, args, dictionary_name, image_size, camera_matrix, dist_coeffs, rms, view_errors, valid_images):
    fs = cv2.FileStorage(output_path, cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise SystemExit(f"Failed to open output file: {output_path}")

    fs.write("model", "pinhole")
    fs.write("dictionary", dictionary_name)
    fs.write("squares_x", args.squares_x)
    fs.write("squares_y", args.squares_y)
    fs.write("square_size_mm", float(args.square_size_mm))
    fs.write("marker_size_mm", float(args.marker_size_mm))
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("valid_images", int(valid_images))
    fs.write("rms", float(rms))
    fs.write("mean_view_error", float(np.mean(view_errors) if view_errors else 0.0))
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeffs)
    fs.release()


def main():
    args = parse_args()

    if args.marker_size_mm >= args.square_size_mm:
        raise SystemExit("marker-size-mm must be smaller than square-size-mm")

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
        quiet=False,
    )

    valid_images = len(result["charuco_corners"])
    if result["image_size"] is None or valid_images < args.min_valid_images:
        raise SystemExit(
            f"Need at least {args.min_valid_images} valid images, found {valid_images}"
        )

    if args.max_images is not None:
        limited = keep_best_detections(result, args.max_images)
        if len(limited["charuco_corners"]) != valid_images:
            print(
                f"Keeping the best {len(limited['charuco_corners'])} images "
                f"out of {valid_images} valid detections"
            )
        result = limited
        valid_images = len(result["charuco_corners"])

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-9,
    )
    flags = calibration_flags(args)

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        result["charuco_corners"],
        result["charuco_ids"],
        board,
        result["image_size"],
        None,
        None,
        flags=flags,
        criteria=criteria,
    )

    view_errors = compute_view_errors(
        board=board,
        charuco_ids_all=result["charuco_ids"],
        charuco_corners_all=result["charuco_corners"],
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
    )

    print("\n=== Calibration complete ===")
    print(f"Dictionary: {dictionary_name}")
    print(f"Used images: {valid_images}/{len(image_paths)}")
    print(f"Image size: {result['image_size'][0]} x {result['image_size'][1]}")
    print(f"RMS reprojection error: {rms:.6f}")
    print(f"Mean per-view error: {np.mean(view_errors):.6f}")
    print("Camera matrix:")
    print(camera_matrix)
    print("Distortion coefficients:")
    print(dist_coeffs.ravel())
    print(f"Saved YAML: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
