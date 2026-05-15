import cv2
import numpy as np
import glob
import os

# --- USER SETTINGS ---
CHECKERBOARD = (9, 6)          # inner corners (columns, rows)
SQUARE_SIZE_M = 0.0263          # meters (25mm -> 0.025)
IMG_GLOB = "calib_imgs/*.jpg"  # put your images here
OUTPUT_YAML = "fisheye_calib.yaml"
# ---------------------

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)

objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[0, :, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_M

objpoints = []
imgpoints = []

images = sorted(glob.glob(IMG_GLOB))
if not images:
    raise SystemExit(f"No images found at {IMG_GLOB}")

img_shape = None

for fname in images:
    img = cv2.imread(fname)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img_shape is None:
        img_shape = gray.shape[::-1]  # (w,h)
    else:
        if gray.shape[::-1] != img_shape:
            raise SystemExit("All images must have the same resolution")

    found, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if found:
        corners2 = cv2.cornerSubPix(gray, corners, (3,3), (-1,-1), criteria)
        objpoints.append(objp)
        imgpoints.append(corners2)
        vis = cv2.drawChessboardCorners(img.copy(), CHECKERBOARD, corners2, found)
        cv2.imshow("corners", vis)
        cv2.waitKey(50)
    else:
        print("No corners:", fname)

cv2.destroyAllWindows()

N_OK = len(objpoints)
if N_OK < 10:
    raise SystemExit(f"Not enough valid images with detected corners: {N_OK}")

K = np.zeros((3, 3))
D = np.zeros((4, 1))
rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]

flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv2.fisheye.CALIB_CHECK_COND + cv2.fisheye.CALIB_FIX_SKEW

rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
    objpoints, imgpoints, img_shape, K, D, rvecs, tvecs, flags,
    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
)

print("\n=== Calibration done ===")
print("RMS reprojection error:", rms)
print("K:\n", K)
print("D:\n", D.ravel())
print("Image size:", img_shape)

fs = cv2.FileStorage(OUTPUT_YAML, cv2.FILE_STORAGE_WRITE)
fs.write("image_width", img_shape[0])
fs.write("image_height", img_shape[1])
fs.write("K", K)
fs.write("D", D)
fs.release()
print("Saved:", OUTPUT_YAML)
