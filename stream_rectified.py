#!/usr/bin/env python3
"""
Live rectified preview for the two Raspberry Pi CSI cameras.

Default rig mapping:
    camera 0 -> right -> omnidir_right.yaml
    camera 1 -> left  -> omnidir_left.yaml

Run:
    ./stream_rectified.py

Controls:
    q, ESC   quit
    r        toggle raw/rectified preview
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


RECTIFY_FLAGS = {
    "perspective": cv2.omnidir.RECTIFY_PERSPECTIVE if hasattr(cv2, "omnidir") else 1,
    "cylindrical": cv2.omnidir.RECTIFY_CYLINDRICAL if hasattr(cv2, "omnidir") else 2,
    "longlat": cv2.omnidir.RECTIFY_LONGLATI if hasattr(cv2, "omnidir") else 3,
    "stereographic": cv2.omnidir.RECTIFY_STEREOGRAPHIC if hasattr(cv2, "omnidir") else 4,
}


@dataclass
class Calibration:
    path: Path
    model: str
    image_size: tuple[int, int]
    K: np.ndarray
    D: np.ndarray
    xi: Optional[np.ndarray] = None


@dataclass
class CameraView:
    side: str
    camera_id: int
    calibration: Calibration
    map1: np.ndarray
    map2: np.ndarray
    camera: object


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream rectified live previews from two calibrated CSI cameras."
    )
    parser.add_argument("--right-camera", type=int, default=0, help="Right camera ID.")
    parser.add_argument("--left-camera", type=int, default=1, help="Left camera ID.")
    parser.add_argument(
        "--right-yaml",
        type=Path,
        default=Path("omnidir_right.yaml"),
        help="Right camera calibration YAML.",
    )
    parser.add_argument(
        "--left-yaml",
        type=Path,
        default=Path("omnidir_left.yaml"),
        help="Left camera calibration YAML.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=0,
        help="Capture width. Default: calibration image width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=0,
        help="Capture height. Default: calibration image height.",
    )
    parser.add_argument("--fps", type=float, default=20.0, help="Camera frame rate.")
    parser.add_argument(
        "--mode",
        choices=sorted(RECTIFY_FLAGS),
        default="perspective",
        help=(
            "Omnidirectional rectification projection. perspective gives straight "
            "lines but crops FOV; longlat preserves more of a 220 degree lens."
        ),
    )
    parser.add_argument(
        "--focal-scale",
        type=float,
        default=0.6,
        help=(
            "Scale applied to the output virtual camera focal length. Smaller values "
            "show wider FOV in perspective/stereographic modes. Default: 0.6"
        ),
    )
    parser.add_argument(
        "--out-width",
        type=int,
        default=0,
        help="Rectified output width per camera. Default: capture width.",
    )
    parser.add_argument(
        "--out-height",
        type=int,
        default=0,
        help="Rectified output height per camera. Default: capture height.",
    )
    parser.add_argument(
        "--preview-width",
        type=int,
        default=640,
        help="Displayed width per camera. Rectification still uses full output size.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Start in raw preview mode. Press r to toggle while running.",
    )
    parser.add_argument(
        "--no-label",
        action="store_true",
        help="Do not draw side/model labels on the preview.",
    )
    return parser.parse_args()


def read_matrix(fs: cv2.FileStorage, key: str, required: bool = True) -> Optional[np.ndarray]:
    node = fs.getNode(key)
    if node.empty():
        if required:
            raise SystemExit(f"Missing '{key}' in calibration YAML")
        return None
    value = node.mat()
    if value is None and required:
        raise SystemExit(f"Invalid matrix '{key}' in calibration YAML")
    return value


def read_scalar(fs: cv2.FileStorage, key: str, required: bool = True) -> Optional[float]:
    node = fs.getNode(key)
    if node.empty():
        if required:
            raise SystemExit(f"Missing '{key}' in calibration YAML")
        return None
    return float(node.real())


def read_string(fs: cv2.FileStorage, key: str, default: str = "") -> str:
    node = fs.getNode(key)
    if node.empty():
        return default
    return node.string()


def load_calibration(path: Path) -> Calibration:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Failed to open calibration YAML: {path}")

    try:
        model = read_string(fs, "model", default="")
        width = int(read_scalar(fs, "image_width"))
        height = int(read_scalar(fs, "image_height"))
        K = read_matrix(fs, "K")
        D = read_matrix(fs, "D")
        xi = read_matrix(fs, "xi", required=False)
    finally:
        fs.release()

    if not model:
        model = "opencv_fisheye"
    if K is None or D is None:
        raise SystemExit(f"Calibration YAML is missing K or D: {path}")

    return Calibration(
        path=path,
        model=model,
        image_size=(width, height),
        K=K.astype(np.float64),
        D=D.astype(np.float64),
        xi=xi.astype(np.float64) if xi is not None else None,
    )


def output_camera_matrix(
    calibration: Calibration,
    output_size: tuple[int, int],
    focal_scale: float,
) -> np.ndarray:
    if focal_scale <= 0:
        raise SystemExit("--focal-scale must be positive")

    out_width, out_height = output_size
    sx = out_width / calibration.image_size[0]
    sy = out_height / calibration.image_size[1]
    scale = min(sx, sy) * focal_scale

    P = calibration.K.copy()
    P[0, 0] *= scale
    P[1, 1] *= scale
    P[0, 1] *= scale
    P[0, 2] = out_width / 2.0
    P[1, 2] = out_height / 2.0
    return P


def build_maps(
    calibration: Calibration,
    output_size: tuple[int, int],
    mode: str,
    focal_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    R = np.eye(3, dtype=np.float64)
    P = output_camera_matrix(calibration, output_size, focal_scale)

    if "omnidir" in calibration.model:
        if calibration.xi is None:
            raise SystemExit(f"Omnidirectional YAML is missing xi: {calibration.path}")
        if not hasattr(cv2, "omnidir"):
            raise SystemExit("This OpenCV build does not include cv2.omnidir.")
        return cv2.omnidir.initUndistortRectifyMap(
            calibration.K,
            calibration.D.reshape(1, -1),
            calibration.xi.reshape(1, 1),
            R,
            P,
            output_size,
            cv2.CV_16SC2,
            RECTIFY_FLAGS[mode],
        )

    if "fisheye" in calibration.model:
        return cv2.fisheye.initUndistortRectifyMap(
            calibration.K,
            calibration.D.reshape(-1, 1),
            R,
            P,
            output_size,
            cv2.CV_16SC2,
        )

    raise SystemExit(
        f"Unsupported calibration model '{calibration.model}' in {calibration.path}"
    )


def open_camera(camera_id: int, width: int, height: int, fps: float):
    try:
        from picamera2 import Picamera2
    except ImportError as exc:
        raise SystemExit(
            "Picamera2 is required for Raspberry Pi CSI cameras. "
            "Install it with: sudo apt install python3-picamera2 python3-opencv"
        ) from exc

    picam2 = Picamera2(camera_id)
    config = picam2.create_video_configuration(
        main={"size": (width, height), "format": "RGB888"},
        controls={"FrameRate": fps},
    )
    picam2.configure(config)
    picam2.start()
    return picam2


def close_camera(camera) -> None:
    if camera is None:
        return
    try:
        camera.stop()
    except Exception:
        pass
    try:
        camera.close()
    except Exception:
        pass


def capture_bgr(camera) -> np.ndarray:
    # Picamera2's RGB888 stream is BGR in the numpy array, matching OpenCV.
    return camera.capture_array("main")


def resize_for_preview(frame: np.ndarray, preview_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if preview_width <= 0 or preview_width == width:
        return frame
    preview_height = max(1, int(height * preview_width / width))
    return cv2.resize(frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA)


def label_frame(frame: np.ndarray, text: str) -> np.ndarray:
    labeled = frame.copy()
    cv2.putText(
        labeled,
        text,
        (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        5,
        cv2.LINE_AA,
    )
    cv2.putText(
        labeled,
        text,
        (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return labeled


def stack_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    max_height = max(left.shape[0], right.shape[0])
    if left.shape[0] < max_height:
        left = cv2.copyMakeBorder(
            left, 0, max_height - left.shape[0], 0, 0, cv2.BORDER_CONSTANT
        )
    if right.shape[0] < max_height:
        right = cv2.copyMakeBorder(
            right, 0, max_height - right.shape[0], 0, 0, cv2.BORDER_CONSTANT
        )
    return np.hstack((left, right))


def validate_sizes(calibrations: list[Calibration], width: int, height: int) -> None:
    for calibration in calibrations:
        if calibration.image_size != (width, height):
            raise SystemExit(
                f"{calibration.path} was calibrated at "
                f"{calibration.image_size[0]}x{calibration.image_size[1]}, "
                f"but capture is {width}x{height}. Recalibrate or use --width/--height "
                "matching the YAML."
            )


def main() -> int:
    args = parse_args()
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")

    right_calib = load_calibration(args.right_yaml)
    left_calib = load_calibration(args.left_yaml)

    if right_calib.image_size != left_calib.image_size and (args.width <= 0 or args.height <= 0):
        raise SystemExit(
            "Left and right YAML image sizes differ. Pass explicit --width and --height."
        )

    width = args.width or right_calib.image_size[0]
    height = args.height or right_calib.image_size[1]
    output_size = (
        args.out_width or width,
        args.out_height or height,
    )
    validate_sizes([right_calib, left_calib], width, height)

    right_maps = build_maps(right_calib, output_size, args.mode, args.focal_scale)
    left_maps = build_maps(left_calib, output_size, args.mode, args.focal_scale)

    right_camera = None
    left_camera = None
    show_raw = args.raw

    print(f"Opening right camera {args.right_camera}: {args.right_yaml}")
    print(f"Opening left camera {args.left_camera}: {args.left_yaml}")
    print(f"Capture size: {width} x {height} at {args.fps:g} fps")
    print(f"Output size per camera: {output_size[0]} x {output_size[1]}")
    print(f"Mode: {args.mode}; focal scale: {args.focal_scale:g}")
    print("Controls: r toggle raw/rectified | q/ESC quit | Ctrl+C quit")

    try:
        right_camera = open_camera(args.right_camera, width, height, args.fps)
        left_camera = open_camera(args.left_camera, width, height, args.fps)
        time.sleep(1.0)

        while True:
            right_raw = capture_bgr(right_camera)
            left_raw = capture_bgr(left_camera)

            if show_raw:
                right_frame = right_raw
                left_frame = left_raw
                view_name = "raw"
            else:
                right_frame = cv2.remap(
                    right_raw, right_maps[0], right_maps[1], cv2.INTER_LINEAR
                )
                left_frame = cv2.remap(
                    left_raw, left_maps[0], left_maps[1], cv2.INTER_LINEAR
                )
                view_name = f"rectified {args.mode}"

            if not args.no_label:
                right_frame = label_frame(right_frame, f"RIGHT cam {args.right_camera} | {view_name}")
                left_frame = label_frame(left_frame, f"LEFT cam {args.left_camera} | {view_name}")

            right_preview = resize_for_preview(right_frame, args.preview_width)
            left_preview = resize_for_preview(left_frame, args.preview_width)
            combined = stack_side_by_side(left_preview, right_preview)
            cv2.imshow("Rectified CSI Cameras", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("r"):
                show_raw = not show_raw

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        close_camera(left_camera)
        close_camera(right_camera)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
