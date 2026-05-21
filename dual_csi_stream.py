#!/usr/bin/env python3
"""
Stream two Raspberry Pi CSI cameras as MJPEG over HTTP.

Run on the Raspberry Pi:
    python3 dual_csi_stream.py

Then open from another device on the same network:
    http://<raspberry-pi-ip>:8000

Useful checks if a camera does not open:
    libcamera-hello --list-cameras
"""

from __future__ import annotations

import argparse
import html
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
from picamera2 import Picamera2


BOUNDARY = "FRAME"


class CameraStream:
    def __init__(
        self,
        camera_id: int,
        width: int,
        height: int,
        fps: float,
        jpeg_quality: int,
    ) -> None:
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self.latest_jpeg: Optional[bytes] = None
        self.last_error: Optional[str] = None
        self.frame_id = 0
        self.frames_encoded = 0
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._picam2: Optional[Picamera2] = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
        if self._picam2 is not None:
            try:
                self._picam2.stop()
            except Exception:
                pass
            try:
                self._picam2.close()
            except Exception:
                pass

    def wait_for_frame(
        self, last_seen: int = -1, timeout: float = 2.0
    ) -> tuple[int, Optional[bytes]]:
        deadline = time.monotonic() + timeout
        with self._condition:
            while (
                self.last_error is None
                and (self.latest_jpeg is None or self.frame_id == last_seen)
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
            return self.frame_id, self.latest_jpeg

    def _run(self) -> None:
        try:
            picam2 = Picamera2(self.camera_id)
            self._picam2 = picam2
            config = picam2.create_video_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"},
                controls={"FrameRate": self.fps},
            )
            picam2.configure(config)
            picam2.start()
            time.sleep(1.0)

            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
            min_frame_time = 1.0 / self.fps if self.fps > 0 else 0.0
            next_frame_at = time.monotonic()

            while not self._stop.is_set():
                now = time.monotonic()
                if now < next_frame_at:
                    time.sleep(next_frame_at - now)
                next_frame_at = time.monotonic() + min_frame_time

                frame_rgb = picam2.capture_array("main")
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                ok, jpeg = cv2.imencode(".jpg", frame_bgr, encode_params)
                if not ok:
                    self.last_error = "JPEG encoding failed"
                    continue

                with self._condition:
                    self.latest_jpeg = jpeg.tobytes()
                    self.frame_id += 1
                    self.frames_encoded += 1
                    self.last_error = None
                    self._condition.notify_all()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            with self._condition:
                self._condition.notify_all()


def page_html(host: str, streams: list[CameraStream]) -> bytes:
    cards = []
    for stream in streams:
        cards.append(
            f"""
            <section class="camera">
              <header>
                <h2>Camera {stream.camera_id}</h2>
                <a href="/snapshot/{stream.camera_id}.jpg">snapshot</a>
              </header>
              <img src="/stream/{stream.camera_id}.mjpg" alt="Camera {stream.camera_id} stream">
            </section>
            """
        )

    body = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dual CSI Camera Stream</title>
  <style>
    :root {{
      color-scheme: dark;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #101316;
      color: #f4f7fb;
    }}
    body {{
      margin: 0;
      min-height: 100vh;
    }}
    main {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr));
      gap: 12px;
      padding: 12px;
    }}
    .topbar {{
      align-items: center;
      background: #1b2229;
      border-bottom: 1px solid #303a44;
      display: flex;
      justify-content: space-between;
      padding: 10px 12px;
    }}
    h1, h2 {{
      font-size: 16px;
      font-weight: 650;
      margin: 0;
    }}
    h2 {{
      color: #dce6ef;
    }}
    .camera {{
      background: #171c21;
      border: 1px solid #303a44;
      border-radius: 8px;
      overflow: hidden;
    }}
    .camera header {{
      align-items: center;
      display: flex;
      height: 42px;
      justify-content: space-between;
      padding: 0 10px;
    }}
    a {{
      color: #86c8ff;
      font-size: 14px;
      text-decoration: none;
    }}
    img {{
      aspect-ratio: {streams[0].width} / {streams[0].height};
      background: #07090b;
      display: block;
      object-fit: contain;
      width: 100%;
    }}
    .host {{
      color: #aab7c4;
      font-size: 13px;
      overflow-wrap: anywhere;
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <h1>Dual CSI Camera Stream</h1>
    <div class="host">{html.escape(host)}</div>
  </div>
  <main>
    {''.join(cards)}
  </main>
</body>
</html>
"""
    return body.encode("utf-8")


class StreamServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        streams: list[CameraStream],
    ) -> None:
        super().__init__(server_address, handler_class)
        self.streams = {stream.camera_id: stream for stream in streams}


class Handler(BaseHTTPRequestHandler):
    server: StreamServer

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write(
            f"{self.address_string()} - [{self.log_date_time_string()}] {fmt % args}\n"
        )

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            host = self.headers.get("Host", f"{self.server.server_name}:{self.server.server_port}")
            content = page_html(host, list(self.server.streams.values()))
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if self.path == "/health":
            lines = []
            for camera_id, stream in sorted(self.server.streams.items()):
                status = "ok" if stream.latest_jpeg is not None and stream.last_error is None else "starting"
                if stream.last_error:
                    status = stream.last_error
                lines.append(
                    f"camera {camera_id}: {status}; frames={stream.frames_encoded}"
                )
            content = ("\n".join(lines) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        camera_id = self._camera_id_from_path("/snapshot/", ".jpg")
        if camera_id is not None:
            self._send_snapshot(camera_id)
            return

        camera_id = self._camera_id_from_path("/stream/", ".mjpg")
        if camera_id is not None:
            self._send_stream(camera_id)
            return

        self.send_error(404, "Not found")

    def _camera_id_from_path(self, prefix: str, suffix: str) -> Optional[int]:
        if not self.path.startswith(prefix) or not self.path.endswith(suffix):
            return None
        value = self.path[len(prefix) : -len(suffix)]
        try:
            return int(value)
        except ValueError:
            return None

    def _stream_for(self, camera_id: int) -> Optional[CameraStream]:
        return self.server.streams.get(camera_id)

    def _send_snapshot(self, camera_id: int) -> None:
        stream = self._stream_for(camera_id)
        if stream is None:
            self.send_error(404, f"Unknown camera {camera_id}")
            return
        _frame_id, frame = stream.wait_for_frame()
        if frame is None:
            self.send_error(503, stream.last_error or "No frame available yet")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(frame)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(frame)

    def _send_stream(self, camera_id: int) -> None:
        stream = self._stream_for(camera_id)
        if stream is None:
            self.send_error(404, f"Unknown camera {camera_id}")
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header(
            "Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}"
        )
        self.end_headers()

        last_seen = -1
        while True:
            frame_id, frame = stream.wait_for_frame(last_seen=last_seen, timeout=5.0)
            if frame is None:
                if stream.last_error:
                    break
                continue
            if frame_id == last_seen:
                if stream.last_error:
                    break
                continue
            last_seen = frame_id

            try:
                self.wfile.write(f"--{BOUNDARY}\r\n".encode("ascii"))
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame)}\r\n".encode("ascii"))
                self.wfile.write(b"\r\n")
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream two Raspberry Pi CSI cameras over HTTP as MJPEG."
    )
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind address")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port")
    parser.add_argument(
        "--cameras",
        default="0,1",
        help="Comma-separated Picamera2 camera IDs, usually 0,1",
    )
    parser.add_argument("--width", type=int, default=1280, help="Stream width")
    parser.add_argument("--height", type=int, default=720, help="Stream height")
    parser.add_argument("--fps", type=float, default=20.0, help="Target frames per second")
    parser.add_argument(
        "--quality",
        type=int,
        default=85,
        choices=range(1, 101),
        metavar="1-100",
        help="JPEG quality",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    camera_ids = [int(item.strip()) for item in args.cameras.split(",") if item.strip()]
    if not camera_ids:
        raise SystemExit("At least one camera ID is required")

    streams = [
        CameraStream(
            camera_id=camera_id,
            width=args.width,
            height=args.height,
            fps=args.fps,
            jpeg_quality=args.quality,
        )
        for camera_id in camera_ids
    ]

    for stream in streams:
        stream.start()

    server = StreamServer((args.host, args.port), Handler, streams)
    stop = threading.Event()

    def shutdown(_signum: int, _frame: object) -> None:
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    print(f"Streaming {camera_ids} at http://{args.host}:{args.port}")
    print("Open /health to check camera status. Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    finally:
        server.server_close()
        for stream in streams:
            stream.stop()
        stop.set()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
