#!/usr/bin/env bash
set -euo pipefail

# Simultaneous hello/preview test for two Raspberry Pi CSI cameras.
#
# Examples:
#   ./hello_dual_cameras.sh
#   NOPREVIEW=1 ./hello_dual_cameras.sh
#   TIMEOUT_MS=5000 ./hello_dual_cameras.sh
#   CAMERAS="0 1" ./hello_dual_cameras.sh --width 1280 --height 720

TIMEOUT_MS="${TIMEOUT_MS:-0}"
NOPREVIEW="${NOPREVIEW:-0}"
CAMERAS="${CAMERAS:-0 1}"

if [[ -n "${CAMERA_APP:-}" ]]; then
    camera_app="$CAMERA_APP"
elif command -v libcamera-hello >/dev/null 2>&1; then
    camera_app="libcamera-hello"
elif command -v rpicam-hello >/dev/null 2>&1; then
    camera_app="rpicam-hello"
else
    echo "Could not find libcamera-hello or rpicam-hello on PATH." >&2
    echo "Try: sudo apt install rpicam-apps" >&2
    exit 127
fi

preview_args=()
if [[ "$NOPREVIEW" == "1" ]]; then
    preview_args+=(--nopreview)
fi

echo "Using: $camera_app"
echo "Cameras: $CAMERAS"
echo "Timeout: ${TIMEOUT_MS} ms"
echo "Press Ctrl+C to stop both cameras."

camera_pids=()

stop_cameras() {
    if ((${#camera_pids[@]})); then
        echo
        echo "Stopping cameras..."
        kill "${camera_pids[@]}" >/dev/null 2>&1 || true
        wait "${camera_pids[@]}" >/dev/null 2>&1 || true
    fi
}

trap stop_cameras INT TERM EXIT

for camera_id in $CAMERAS; do
    echo
    echo "=== Starting camera ${camera_id} ==="
    "$camera_app" --camera "$camera_id" --timeout "$TIMEOUT_MS" "${preview_args[@]}" "$@" &
    camera_pids+=("$!")
done

echo
echo "Both cameras are running."

set +e
wait -n "${camera_pids[@]}"
exit_code="$?"
set -e

stop_cameras
trap - INT TERM EXIT

exit "$exit_code"
