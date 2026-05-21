#!/usr/bin/env python3
"""
Capture calibration images from Raspberry Pi CSI cameras one camera at a time.

Camera mapping for this rig:
    camera 0 -> right -> calib_imgs_right/
    camera 1 -> left  -> calib_imgs_left/

Controls with preview:
    s        save current frame
    n        move to the next camera when running --side both
    q, ESC   quit

For 220 degree lenses, keep these raw images unchanged and calibrate afterward
with a fisheye or omnidirectional model at the same resolution.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


IMAGE_PATTERN = re.compile(r"^(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


@dataclass(frozen=True)
class CameraJob:
    side: str
    camera_id: int
    out_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture ChArUco/calibration images from Pi CSI cameras."
    )
    parser.add_argument(
        "--side",
        choices=("right", "left", "both"),
        default="both",
        help="Which camera to capture. Default: both, sequentially.",
    )
    parser.add_argument(
        "--right-camera",
        type=int,
        default=0,
        help="Picamera2 ID for the right camera. Default: 0",
    )
    parser.add_argument(
        "--left-camera",
        type=int,
        default=1,
        help="Picamera2 ID for the left camera. Default: 1",
    )
    parser.add_argument(
        "--right-dir",
        type=Path,
        default=Path("calib_imgs_right"),
        help="Directory for right camera images.",
    )
    parser.add_argument(
        "--left-dir",
        type=Path,
        default=Path("calib_imgs_left"),
        help="Directory for left camera images.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Capture width. Use the same resolution you will calibrate/use later.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=960,
        help="Capture height. 4:3 is often safer for very wide lenses than 16:9.",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Camera frame rate.")
    parser.add_argument(
        "--preview-width",
        type=int,
        default=960,
        help="Displayed preview width. Saved images keep full capture size.",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        choices=range(1, 101),
        metavar="1-100",
        help="JPEG quality for saved calibration images.",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=1.0,
        help="Seconds to wait after starting each camera before capture.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Run without OpenCV windows. Requires --interval.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.0,
        help="Automatically save one image every N seconds.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Stop each camera after saving this many images. Default: unlimited.",
    )
    return parser.parse_args()


def build_jobs(args: argparse.Namespace) -> list[CameraJob]:
    right = CameraJob("right", args.right_camera, args.right_dir)
    left = CameraJob("left", args.left_camera, args.left_dir)
    if args.side == "right":
        return [right]
    if args.side == "left":
        return [left]
    return [right, left]


def next_index(out_dir: Path) -> int:
    indexes: list[int] = []
    if out_dir.exists():
        for path in out_dir.iterdir():
            match = IMAGE_PATTERN.match(path.name)
            if match:
                indexes.append(int(match.group(1)))
    return max(indexes, default=0) + 1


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


def capture_bgr_frame(camera) -> np.ndarray:
    # Picamera2's RGB888 format is laid out as BGR in the numpy array, which
    # is exactly what OpenCV imshow/imwrite expect.
    return camera.capture_array("main")


def resize_for_preview(frame: np.ndarray, preview_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if preview_width <= 0 or preview_width == width:
        return frame
    preview_height = max(1, int(height * (preview_width / width)))
    return cv2.resize(frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA)


def draw_overlay(
    frame: np.ndarray,
    job: CameraJob,
    saved_count: int,
    next_idx: int,
    can_advance: bool,
) -> np.ndarray:
    overlay = frame.copy()
    controls = "s: save"
    if can_advance:
        controls += " | n: next camera"
    controls += " | q/ESC: quit"

    lines = [
        f"{job.side.upper()} camera {job.camera_id} -> {job.out_dir}",
        f"{controls} | saved this run: {saved_count} | next: {next_idx}.jpg",
    ]
    for i, text in enumerate(lines):
        y = 34 + i * 34
        cv2.putText(
            overlay,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return overlay


def save_frame(out_dir: Path, frame: np.ndarray, idx: int, quality: int) -> bool:
    out_path = out_dir / f"{idx}.jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    if cv2.imwrite(str(out_path), frame, params):
        print(f"Saved: {out_path}")
        return True
    print(f"Failed to save: {out_path}")
    return False


def capture_job(
    job: CameraJob,
    args: argparse.Namespace,
    can_advance: bool,
) -> tuple[int, bool]:
    job.out_dir.mkdir(parents=True, exist_ok=True)
    idx = next_index(job.out_dir)
    saved_count = 0
    camera = None
    last_auto_save = time.monotonic()

    print()
    print(f"Opening {job.side} camera {job.camera_id}")
    print(f"Saving to: {job.out_dir}")

    try:
        camera = open_camera(job.camera_id, args.width, args.height, args.fps)
        if args.warmup > 0:
            time.sleep(args.warmup)

        while True:
            frame = capture_bgr_frame(camera)
            should_save = False
            advance = False

            if args.interval > 0 and time.monotonic() - last_auto_save >= args.interval:
                should_save = True
                last_auto_save = time.monotonic()

            if not args.no_preview:
                preview = draw_overlay(frame, job, saved_count, idx, can_advance)
                preview = resize_for_preview(preview, args.preview_width)
                cv2.imshow("CSI Calibration Capture", preview)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    return saved_count, False
                if key == ord("n") and can_advance:
                    advance = True
                if key == ord("s"):
                    should_save = True

            if should_save and save_frame(job.out_dir, frame, idx, args.quality):
                saved_count += 1
                idx += 1
                if args.max_images > 0 and saved_count >= args.max_images:
                    advance = True

            if advance:
                return saved_count, True

    finally:
        close_camera(camera)


def validate_args(args: argparse.Namespace) -> None:
    if args.width <= 0 or args.height <= 0:
        raise SystemExit("--width and --height must be positive")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if args.interval < 0:
        raise SystemExit("--interval must not be negative")
    if args.max_images < 0:
        raise SystemExit("--max-images must not be negative")
    if args.no_preview and args.interval <= 0:
        raise SystemExit("--no-preview requires --interval so images can be saved")
    if args.no_preview and args.side == "both" and args.max_images <= 0:
        raise SystemExit("--no-preview --side both requires --max-images")


def main() -> int:
    args = parse_args()
    validate_args(args)

    jobs = build_jobs(args)
    print(f"Capture size: {args.width} x {args.height} at {args.fps:g} fps")
    print(f"Camera mapping: right={args.right_camera}, left={args.left_camera}")
    if len(jobs) > 1:
        print("Controls: 's' save | 'n' next camera | 'q' quit | ESC quit")
    else:
        print("Controls: 's' save | 'q' quit | ESC quit")

    total_saved = 0
    try:
        for index, job in enumerate(jobs):
            can_advance = index < len(jobs) - 1
            saved_count, continue_next = capture_job(job, args, can_advance)
            total_saved += saved_count
            if not continue_next:
                break
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if not args.no_preview:
            cv2.destroyAllWindows()

    print(f"Saved {total_saved} images total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
