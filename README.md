# Camera Calibration Utilities

This repository includes camera capture and calibration helpers for Raspberry Pi
CSI cameras and wide-angle fisheye calibration images.

## Dome fisheye dot labels

`calibrate_dome_fisheye.py` interactively cleans a dome fisheye dot image,
detects blobs, labels the dome points, and exports their image and angular
coordinates.

The dome label layout expects the center point plus eight radial levels:

| Level | Phi | Point count |
| --- | --- | --- |
| center | 0 degrees | 1 |
| L1 | 10 degrees | 6 |
| L2 | 20 degrees | 8 |
| L3 | 30 degrees | 10 |
| L4 | 40 degrees | 15 |
| L5 | 50 degrees | 18 |
| L6 | 60 degrees | 20 |
| L7 | 70 degrees | 25 |
| L8 | 80 degrees | 30 |

For each level, `Lk_1` uses `psi = 0` degrees. The remaining points use the
expected angular spacing `360 / point_count` around that level.

### Requirements

Use Python with OpenCV and NumPy available:

```bash
python -m pip install opencv-python numpy
```

On a Raspberry Pi, use the OpenCV installation that matches the camera and GUI
environment when possible.

### Run

When taking an image, align the straight blobs with vertical line from center to upward. 
Put dome fisheye images in `fisheye_img_right/`, or pass another directory or
glob with `--images`:

```bash
python calibrate_dome_fisheye.py
```

```bash
python calibrate_dome_fisheye.py --images "my_dome_images/*.jpg"
```

The image opens in a black/white threshold preview. Boxes show the currently
detected blobs and the status panel shows the blob count. Adjust the threshold, filter and mask so that the total number of blobs is 133. It should be nice looking pattern.


### Interactive workflow

Before labels are accepted:

| Key or action | Result |
| --- | --- |
| `t` | Enter or leave threshold adjustment |
| Left/right arrow, `-`, `+`, `[` or `]` while adjusting threshold | Change the threshold |
| `o` | Return to Otsu thresholding |
| `f` | Toggle the median/small-component filter |
| `m` | Toggle mask mode |
| Left-click/drag in mask mode, or right-click/drag | Paint a black mask |
| `-`, `+`, `[` or `]` in mask mode | Change the mask brush size |
| `z` | Undo the last mask stroke |
| `c` | Clear the current manual mask |
| `s` | Save the adjusted black/white image |
| `p` | Show center, ring labels, and angular text |

After the first `p`, validate the labels in the image. The overlay includes:

- label name such as `L4_11`
- reference dome angles `(phi, psi)`
- transformed camera-axis angles `(phi_new, theta_new)`

The transformed angles use:

```text
phi_new = atan(tan(phi) * cos(psi))
theta_new = atan(-tan(phi) * sin(psi))
```

Press `p` again after validation to export the annotated image and CSV.

### Outputs

With the default paths:

| Output | Default path |
| --- | --- |
| Adjusted black/white image saved with `s` | `fisheye_img_right_bw/<stem>.png` |
| Manual mask | `fisheye_img_right_masks/<stem>_mask.png` |
| Annotated image saved by the second `p` | `fisheye_img_right_labels/<stem>_labels.png` |
| Label CSV saved by the second `p` | `fisheye_img_right_labels/<stem>_labels.csv` |

The label CSV contains:

```text
image,label,x,y,phi_deg,psi_deg,phi_new_deg,theta_new_deg
```

`x` and `y` are detected blob centroids in original image pixels. If a blob is
not detected on an outer level, that point is not exported; the on-image status
panel shows found and expected label counts for each level.

Useful path overrides include:

```bash
python calibrate_dome_fisheye.py \
  --images "my_dome_images/*.png" \
  --save-filtered-dir dome_bw \
  --save-label-dir dome_labels \
  --mask-dir dome_masks
```
