#!/usr/bin/env python3
import cv2
import numpy as np
import glob

# --- USER SETTINGS ---
CHECKERBOARD = (15, 9)           # inner corners (cols, rows)
SQUARE_SIZE_M = 0.02          # meters
IMG_GLOB = "calib_imgs_right/*.jpg"
OUTPUT_YAML = "pinhole_calib_right.yaml"

# Choose distortion complexity:
USE_RATIONAL_MODEL = False      # True -> estimate k4,k5,k6 (helps very wide lenses)
FIX_K3_AND_UP = False           # True -> only k1,k2,p1,p2 (often stable if data is limited)
# ---------------------

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)

# Object points: (0,0,0), (1,0,0), ... scaled by square size
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_M

objpoints = []  # 3D points in world coordinates
imgpoints = []  # 2D points in image coordinates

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
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_FAST_CHECK
            + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if found:
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp.copy())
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

# Initial guesses (optional but can help)
K = np.eye(3, dtype=np.float64)
dist = np.zeros((14, 1), dtype=np.float64)  # big enough container; OpenCV will use what it needs

# Calibration flags
flags = 0
flags |= cv2.CALIB_FIX_ASPECT_RATIO * 0  # keep off unless you know you need it
flags |= cv2.CALIB_ZERO_TANGENT_DIST * 0 # keep off unless you want p1=p2=0

if USE_RATIONAL_MODEL:
    flags |= cv2.CALIB_RATIONAL_MODEL  # adds k4,k5,k6 (useful for wide lenses)

if FIX_K3_AND_UP:
    flags |= cv2.CALIB_FIX_K3
    flags |= cv2.CALIB_FIX_K4
    flags |= cv2.CALIB_FIX_K5
    flags |= cv2.CALIB_FIX_K6

# Run calibration
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, img_shape, K, dist, None, None, flags=flags
)

print("\n=== Pinhole calibration done ===")
print("RMS reprojection error:", rms)
print("K:\n", K)

# dist is typically: [k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tx, ty] depending on flags
d = dist.ravel()
print("dist (raw):\n", d)

# Common subset for standard model
if len(d) >= 5:
    print("\nStandard terms:")
    print(f"  k1={d[0]: .6f}, k2={d[1]: .6f}, p1={d[2]: .6f}, p2={d[3]: .6f}, k3={d[4]: .6f}")

print("Image size:", img_shape)

# Save to YAML
fs = cv2.FileStorage(OUTPUT_YAML, cv2.FILE_STORAGE_WRITE)
fs.write("image_width", img_shape[0])
fs.write("image_height", img_shape[1])
fs.write("K", K)
fs.write("dist", dist)
fs.write("rms", rms)
fs.release()
print("Saved:", OUTPUT_YAML)
