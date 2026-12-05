"""Extract original-resolution images for manual annotation at a fixed rate."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2


def extract(path, output, sample_fps):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(source_fps) or not 0 < sample_fps <= source_fps:
        cap.release()
        raise ValueError(f"Invalid sampling/source FPS: {sample_fps}/{source_fps}")

    images = output / path.stem
    images.mkdir()
    rows = []
    decoded = 0
    next_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if decoded == next_index:
                name = f"{path.stem}_frame_{decoded:06d}.jpg"
                destination = images / name
                if not cv2.imwrite(str(destination), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Cannot write {destination}")
                rows.append(
                    {
                        "image": destination.relative_to(output).as_posix(),
                        "video": path.name,
                        "frame_index": decoded,
                        "time_s": round(decoded / source_fps, 6),
                        "width": width,
                        "height": height,
                    }
                )
                next_index = round(len(rows) * source_fps / sample_fps)
            decoded += 1
    finally:
        cap.release()
    if decoded != expected or not rows:
        raise ValueError(f"Incomplete decoding of {path}: {decoded}/{expected} frames")
    summary = {
        "video": path.name,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_fps": source_fps,
        "source_frames": decoded,
        "sample_fps": sample_fps,
        "extracted_images": len(rows),
        "width": width,
        "height": height,
    }
    print(f"{path.name}: {len(rows)} images ({width}x{height})")
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=Path("video"))
    parser.add_argument("--files", nargs="+", default=["Camera_0000.mp4", "input.mp4"])
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=Path("data/annotation_frames"))
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    paths = [args.videos / name for name in args.files]
    if any(not path.is_file() for path in paths):
        parser.error("All source videos must exist")
    if len({path.stem for path in paths}) != len(paths):
        parser.error("Video names must have unique stems")
    if args.output.exists():
        parser.error("Output already exists; choose a new --output to preserve annotations")
    args.output.mkdir(parents=True)
    rows, summaries = [], []
    for path in paths:
        video_rows, summary = extract(path, args.output, args.fps)
        rows.extend(video_rows)
        summaries.append(summary)
    with (args.output / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "purpose": "Images for manual annotation; not verified ground truth",
        "sampling": "Nearest frame to t=k/sample_fps, starting at t=0; zero-based indices",
        "image_format": "JPEG quality 95, original resolution, no resize or crop",
        "videos": summaries,
        "total_images": len(rows),
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Total: {len(rows)} images in {args.output.resolve()}")


if __name__ == "__main__":
    main()
