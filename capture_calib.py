#!/usr/bin/env python3
import cv2
import os
import re
from pathlib import Path

OUT_DIR = Path("./calib_imgs_left")
CAM_INDEX = 49

# Optional: set these if you want a fixed capture resolution
WIDTH = None   # e.g. 1280
HEIGHT = None  # e.g. 720

def next_index(out_dir: Path) -> int:
    """Return next integer filename index based on existing N.jpg files."""
    if not out_dir.exists():
        return 1
    pat = re.compile(r"^(\d+)\.jpg$", re.IGNORECASE)
    nums = []
    for p in out_dir.iterdir():
        m = pat.match(p.name)
        if m:
            nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx = next_index(OUT_DIR)

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {CAM_INDEX}")

    # Try to set resolution if requested
    if WIDTH is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(WIDTH))
    if HEIGHT is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(HEIGHT))

    # Read one frame to know actual size
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Failed to read from camera.")
    h, w = frame.shape[:2]
    print(f"Camera opened. Resolution: {w}x{h}")
    print("Controls: 's' save | 'q' quit | ESC quit")

    saved_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed; exiting.")
            break

        # Overlay status text
        overlay = frame.copy()
        cv2.putText(
            overlay,
            f"Press 's' to save | saved: {saved_count} | next: {idx}.jpg",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Calibration Capture", overlay)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):  # ESC or q
            break
        elif key == ord('s'):
            out_path = OUT_DIR / f"{idx}.jpg"
            # Write at JPEG quality 95
            ok_write = cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok_write:
                print(f"Saved: {out_path}")
                saved_count += 1
                idx += 1
            else:
                print(f"Failed to save: {out_path}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
