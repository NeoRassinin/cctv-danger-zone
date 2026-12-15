"""Resumable OpenRouter image preannotation with spending limits and YOLO export."""

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import tempfile
import threading
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2

MODEL = "google/gemini-3.8-flash"
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
PROMPT = """Annotate this warehouse CCTV image for object detection. Find ALL real people,
including small/distant and partially occluded people. Do not label reflections,
printed people, machinery, racks, pallets, or guess invisible body parts.
For each person provide a tight box enclosing their VISIBLE extent (include helmet).
helmet_status: present only for a visible industrial hardhat; absent only when the
head is sufficiently visible to establish no hardhat; otherwise unknown.
vest_status: present only for a visible high-visibility safety vest; absent only
when the visible upper-body clothing clearly establishes no safety vest; otherwise unknown.
For helmet_box use a tight hardhat box when present, a tight visible head box when
absent, and null when unknown. For vest_box use a tight visible safety-vest box when
present, a visible upper-torso box (not the whole person) when absent, null when unknown.
A missing detection is NOT proof of missing PPE. Be conservative on distant figures
and occlusions, but still label the person. Do not infer identity or demographics.
All boxes are [ymin,xmin,ymax,xmax] on a 0..1000 scale relative to the FULL supplied
image, never pixels; ymin<ymax and xmin<xmax. Never swap x and y.
needs_review flags ambiguity, occlusions, tiny people, or uncertain localization.
notes: brief annotation issues only, no transcription of warehouse signs.
Return only the requested JSON. An image with no people has persons: []."""

BOX = {
    "type": "array",
    "items": {"type": "integer", "minimum": 0, "maximum": 1000},
    "minItems": 4,
    "maxItems": 4,
}
STATUS = {"type": "string", "enum": ["present", "absent", "unknown"]}
PERSON = {
    "type": "object",
    "properties": {
        "person_box": BOX,
        "helmet_status": STATUS,
        "helmet_box": {"anyOf": [BOX, {"type": "null"}]},
        "vest_status": STATUS,
        "vest_box": {"anyOf": [BOX, {"type": "null"}]},
    },
    "required": ["person_box", "helmet_status", "helmet_box", "vest_status", "vest_box"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "persons": {"type": "array", "items": PERSON},
        "needs_review": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": ["persons", "needs_review", "notes"],
    "additionalProperties": False,
}


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def api(key, endpoint, payload=None):
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/" + endpoint,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace").replace(key, "[REDACTED]")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {detail[:800]}") from None


def credits(key):
    data = api(key, "credits")["data"]
    account = float(data["total_credits"]) - float(data["total_usage"])
    key_limit = api(key, "key")["data"].get("limit_remaining")
    return min(account, float(key_limit)) if key_limit is not None else account


def validate_box(box):
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"Invalid bounding box: {box}")
    if any(type(v) is not int or not 0 <= v <= 1000 for v in box):
        raise ValueError(f"Out-of-range bounding box: {box}")
    if not (box[0] < box[2] and box[1] < box[3]):
        raise ValueError(f"Degenerate bounding box: {box}")


def objects_from(annotation):
    if type(annotation["needs_review"]) is not bool or not isinstance(annotation["notes"], str):
        raise ValueError("Invalid review fields")
    objects = []
    for index, person in enumerate(annotation["persons"]):
        validate_box(person["person_box"])
        objects.append({"class_id": 0, "box": person["person_box"], "person_index": index})
        for kind, present, absent in [("helmet", 1, 2), ("vest", 3, 4)]:
            status, box = person[kind + "_status"], person[kind + "_box"]
            if status not in {"present", "absent", "unknown"}:
                raise ValueError("Invalid PPE status")
            if status == "unknown":
                if box is not None:
                    raise ValueError("Unknown PPE must not have a box")
                continue
            validate_box(box)
            objects.append(
                {
                    "class_id": present if status == "present" else absent,
                    "box": box,
                    "person_index": index,
                }
            )
    return objects


class Budget:
    def __init__(self, maximum, spent):
        self.maximum, self.spent, self.reserved = maximum, spent, 0.0
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def reserve(self, amount):
        with self.lock:
            if self.stop.is_set() or self.spent + self.reserved + amount > self.maximum:
                raise RuntimeError("Budget limit reached; no request sent")
            self.reserved += amount

    def settle(self, reservation, actual):
        with self.lock:
            self.reserved -= reservation
            self.spent += actual


def annotate(row, args, key, budget, reservation):
    source = args.frames / row["image"]
    target = args.output / "raw" / (source.stem + ".json")
    budget.reserve(reservation)
    cost = reservation  # Uncertain failures conservatively consume the reservation.
    try:
        image_bytes = source.read_bytes()
        payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + base64.b64encode(image_bytes).decode(),
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 4096,
            "reasoning": {"effort": "low", "exclude": True},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "warehouse_people_ppe",
                    "strict": True,
                    "schema": SCHEMA,
                },
            },
            "provider": {"require_parameters": True, "data_collection": "deny"},
        }
        response = api(key, "chat/completions", payload)
        cost = float(response["usage"]["cost"])
        # Preserve billed responses even if parsing or geometry validation fails.
        record = {
            "image": row["image"],
            "source_sha256": hashlib.sha256(image_bytes).hexdigest(),
            "reviewed": False,
            "cost_usd": cost,
            "response": response,
            "created_utc": datetime.now(UTC).isoformat(),
        }
        write_json(target, record)
        if response["choices"][0]["finish_reason"] != "stop":
            raise ValueError("Incomplete model output")
        annotation = json.loads(response["choices"][0]["message"]["content"])
        objects_from(annotation)
        record["annotation"] = annotation
        write_json(target, record)
        return source.name, cost, len(annotation["persons"])
    except Exception as exc:
        budget.stop.set()
        write_json(
            args.output / "errors" / (source.stem + ".json"),
            {
                "image": row["image"],
                "error": str(exc).replace(key, "[REDACTED]"),
                "reserved_or_actual_cost_usd": cost,
            },
        )
        raise
    finally:
        budget.settle(reservation, cost)


def export(args, rows):
    counts, review_rows, completed, billed = Counter(), [], [], 0.0
    for path in sorted((args.output / "raw").glob("*.json")):
        billed += json.loads(path.read_text(encoding="utf-8"))["cost_usd"]
    for row in rows:
        source = args.frames / row["image"]
        raw = args.output / "raw" / (source.stem + ".json")
        if not raw.exists():
            continue
        record = json.loads(raw.read_text(encoding="utf-8"))
        if "annotation" not in record:
            continue
        annotation = record["annotation"]
        objects = objects_from(annotation)
        lines = []
        image = cv2.imread(str(source))
        height, width = image.shape[:2]
        for obj in objects:
            ymin, xmin, ymax, xmax = obj["box"]
            class_id = obj["class_id"]
            lines.append(
                f"{class_id} {(xmin + xmax) / 2000:.6f} {(ymin + ymax) / 2000:.6f} "
                f"{(xmax - xmin) / 1000:.6f} {(ymax - ymin) / 1000:.6f}"
            )
            counts[CLASSES[class_id]] += 1
            x1, y1, x2, y2 = (
                round(xmin * width / 1000),
                round(ymin * height / 1000),
                round(xmax * width / 1000),
                round(ymax * height / 1000),
            )
            color = (0, 60, 255) if class_id in (2, 4) else (0, 210, 0)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                image,
                CLASSES[class_id],
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        label_path = args.output / "labels" / (source.stem + ".txt")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        preview = args.frames / "gemini_previews" / source.name
        preview.parent.mkdir(exist_ok=True)
        cv2.putText(
            image,
            "AUTO GEMINI - NOT HUMAN VERIFIED",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        if not cv2.imwrite(str(preview), image):
            raise OSError(f"Cannot write {preview}")
        unknown = sum(
            p[kind + "_status"] == "unknown"
            for p in annotation["persons"]
            for kind in ["helmet", "vest"]
        )
        review_rows.append(
            {
                "image": row["image"],
                "video": row["video"],
                "time_s": row["time_s"],
                "people": len(annotation["persons"]),
                "objects": len(objects),
                "reviewed": False,
                "model_needs_review": annotation["needs_review"],
                "unknown_ppe": unknown,
                "notes": annotation["notes"],
                "cost_usd": record["cost_usd"],
            }
        )
        completed.append((source, label_path))
    if review_rows:
        with (args.output / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(review_rows[0]))
            writer.writeheader()
            writer.writerows(review_rows)
    manifest = {
        "kind": "automatic_gemini_prelabels",
        "verified_ground_truth": False,
        "model": MODEL,
        "classes": dict(enumerate(CLASSES)),
        "bbox": "YOLO normalized cx,cy,w,h; raw boxes normalized yxyx 0..1000",
        "prompt": PROMPT,
        "schema": SCHEMA,
        "completed": len(completed),
        "expected": len(rows),
        "cost_usd": billed,
        "objects": dict(counts),
        "all_images_require_human_review": True,
        "unknown_policy": "Unknown PPE omitted from labels, preserved in raw JSON and review.csv",
        "training_note": (
            "Review labels before training; these are not validation/test ground truth"
        ),
        "source_manifest": json.loads((args.frames / "manifest.json").read_text(encoding="utf-8")),
    }
    write_json(args.output / "manifest.json", manifest)
    (args.output / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    archive = args.frames / "gemini_yolo.zip"
    with ZipFile(archive, "w", compression=ZIP_STORED) as bundle:
        for source, label in completed:
            bundle.write(source, "images/" + source.name)
            bundle.write(label, "labels/" + label.name)
        bundle.write(args.output / "classes.txt", "classes.txt")
        bundle.write(args.output / "manifest.json", "manifest.json")
    print(
        json.dumps(
            {
                "completed": len(completed),
                "cost_usd": billed,
                "objects": dict(counts),
                "archive": str(archive),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=Path("data/annotation_frames"))
    parser.add_argument("--output", type=Path, default=Path("data/annotations_gemini"))
    parser.add_argument("--budget-usd", type=float, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.budget_usd) or args.budget_usd <= 0 or not 1 <= args.workers <= 8:
        parser.error("Budget must be positive and workers between 1 and 8")
    for folder in ["raw", "labels", "errors"]:
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    with (args.frames / "frames.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if args.export_only:
        export(args, rows)
        return
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        key = (Path(tempfile.gettempdir()) / "cctv-danger-zone-openrouter.key").read_text().strip()
    available = credits(key)
    models = api(key, "models")["data"]
    model = next(m for m in models if m["id"] == MODEL)
    if "image" not in model["architecture"]["input_modalities"]:
        raise ValueError("Selected model does not support images")
    # Reserve 50k input + maximum output tokens for every in-flight request.
    reservation = 50000 * float(model["pricing"]["prompt"]) + 4096 * float(
        model["pricing"]["completion"]
    )
    spent = sum(
        json.loads(p.read_text(encoding="utf-8"))["cost_usd"]
        for p in (args.output / "raw").glob("*.json")
    )
    budget = Budget(min(args.budget_usd, spent + max(0, available - 0.15)), spent)
    selected = rows
    if args.pilot:
        names = {
            "Camera_0000_frame_000000.jpg",
            "Camera_0000_frame_000480.jpg",
            "Camera_0000_frame_001320.jpg",
            "input_frame_000000.jpg",
            "input_frame_000200.jpg",
            "input_frame_000425.jpg",
        }
        selected = [r for r in rows if Path(r["image"]).name in names]
    pending = [
        r
        for r in selected
        if not (args.output / "raw" / (Path(r["image"]).stem + ".json")).exists()
    ]
    print(
        f"Available ${available:.6f}; run ceiling ${budget.maximum:.6f}; "
        f"already spent ${spent:.6f}; pending {len(pending)}",
        flush=True,
    )
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(annotate, r, args, key, budget, reservation) for r in pending
            ]
            for index, future in enumerate(as_completed(futures), 1):
                try:
                    name, cost, people = future.result()
                    print(
                        f"[{index}/{len(pending)}] {name}: {people} people, ${cost:.6f}; "
                        f"total ${budget.spent:.6f}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"STOP: {str(exc).replace(key, '[REDACTED]')}", flush=True)
                    for other in futures:
                        other.cancel()
                    break
    finally:
        export(args, rows)
    print(f"Remaining account/key credits: ${credits(key):.6f}", flush=True)


if __name__ == "__main__":
    main()
