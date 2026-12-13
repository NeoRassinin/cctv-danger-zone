"""Send one frame from a local video to the inference API; no temporary images."""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=Path("video/input.mp4"))
    parser.add_argument("--second", type=float, default=0)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    try:
        if not cap.isOpened() or args.second < 0:
            parser.error("Video must exist and time must be nonnegative")
        cap.set(cv2.CAP_PROP_POS_MSEC, args.second * 1000)
        ok, frame = cap.read()
        if not ok:
            parser.error("Cannot read requested frame")
    finally:
        cap.release()
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    headers = {"Content-Type": "image/jpeg"}
    if os.getenv("API_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["API_TOKEN"]
    request = urllib.request.Request(
        args.url.rstrip("/") + "/v1/detect", data=encoded.tobytes(), headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            print(json.dumps(json.load(response), indent=2, ensure_ascii=False))
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code}: {exc.read().decode(errors='replace')}") from None


if __name__ == "__main__":
    main()
