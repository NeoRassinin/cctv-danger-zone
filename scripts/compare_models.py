"""Compare baseline/fine-tuned detectors on the same fixed validation and test sets."""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / ".venv/ultralytics")
)
os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import matplotlib
import numpy as np
import psutil
import torch
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/training"
DATASET = ROOT / "data/training_dataset"
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
WEIGHTS = {"baseline": ROOT / "models/ppe.pt", "finetuned": ROOT / "models/ppe_finetuned.pt"}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_labels(path, prediction=False):
    columns = 6 if prediction else 5
    if not path.exists() or not path.stat().st_size:
        return np.empty((0, columns))
    return np.loadtxt(path, ndmin=2)


def xyxy(boxes):
    result = np.empty_like(boxes)
    result[:, :2] = boxes[:, :2] - boxes[:, 2:] / 2
    result[:, 2:] = boxes[:, :2] + boxes[:, 2:] / 2
    return result


def fixed_counts(truth, predictions, confidence=0.25):
    """Confidence-ordered class-aware matching, IoU >= .5, one prediction per target."""
    predictions = predictions[predictions[:, 5] >= confidence]
    predictions = predictions[np.argsort(-predictions[:, 5])]
    target_boxes, pred_boxes = xyxy(truth[:, 1:5]), xyxy(predictions[:, 1:5])
    matched, true_positives = set(), np.zeros(len(predictions), dtype=bool)
    for index, prediction in enumerate(predictions):
        candidates = [
            i for i, gt in enumerate(truth) if i not in matched and gt[0] == prediction[0]
        ]
        if not candidates:
            continue
        boxes, box = target_boxes[candidates], pred_boxes[index]
        intersection = np.maximum(
            0, np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2])
        ).prod(axis=1)
        area_a = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        area_b = (box[2:] - box[:2]).prod()
        overlap = intersection / np.maximum(area_a + area_b - intersection, 1e-12)
        best = int(overlap.argmax())
        if overlap[best] >= 0.5:
            matched.add(candidates[best])
            true_positives[index] = True
    result = []
    for class_id in range(5):
        mask = predictions[:, 0] == class_id
        tp = int((mask & true_positives).sum())
        fp = int(mask.sum()) - tp
        fn = int((truth[:, 0] == class_id).sum()) - tp
        result.append([tp, fp, fn])
    return np.asarray(result, dtype=int)


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return precision, recall, f1


def evaluate(model_name, weights, split):
    name = f"eval_{model_name}_{split}"
    model = YOLO(str(weights))
    validation_directory = {}

    def capture_directory(validator):
        validation_directory["path"] = Path(validator.save_dir)

    model.add_callback("on_val_end", capture_directory)
    metrics = model.val(
        data=str(DATASET / "data.yaml"),
        split=split,
        imgsz=960,
        batch=4,
        device=0,
        workers=0,
        classes=list(range(5)),
        conf=0.001,
        iou=0.7,
        max_det=100,
        half=False,
        rect=False,
        augment=False,
        save_txt=True,
        save_conf=True,
        plots=True,
        save_json=False,
        project=str(REPORT / "artifacts"),
        name=name,
        exist_ok=False,
    )
    save_dir = validation_directory["path"]
    counts = np.zeros((5, 3), dtype=int)
    errors = []
    images = sorted((DATASET / "images" / split).glob("*.jpg"))
    for image in images:
        truth = read_labels(DATASET / "labels" / split / (image.stem + ".txt"))
        predictions = read_labels(save_dir / "labels" / (image.stem + ".txt"), True)
        current = fixed_counts(truth, predictions)
        counts += current
        tp, fp, fn = current.sum(axis=0).tolist()
        errors.append(
            {"model": model_name, "split": split, "image": image.name, "tp": tp, "fp": fp, "fn": fn}
        )
    tp, fp, fn = counts.sum(axis=0).tolist()
    precision, recall, f1 = prf(tp, fp, fn)
    overall = {
        "model": model_name,
        "split": split,
        "images": len(images),
        "objects": tp + fn,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision_conf025_iou050": precision,
        "recall_conf025_iou050": recall,
        "f1_conf025_iou050": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
    per_class = []
    ap_indices = {int(c): i for i, c in enumerate(metrics.box.ap_class_index)}
    for class_id, label in enumerate(CLASSES):
        tp, fp, fn = counts[class_id].tolist()
        precision, recall, f1 = prf(tp, fp, fn)
        index = ap_indices.get(class_id)
        per_class.append(
            {
                "model": model_name,
                "split": split,
                "class": label,
                "objects": tp + fn,
                "AP50": float(metrics.box.ap50[index]) if index is not None else None,
                "AP50_95": float(metrics.box.ap[index]) if index is not None else None,
                "precision_conf025_iou050": precision,
                "recall_conf025_iou050": recall,
                "f1_conf025_iou050": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
    print(json.dumps(overall), flush=True)
    return overall, per_class, errors, save_dir


def benchmark(weights, images):
    model = YOLO(str(weights))
    arrays = [cv2.imread(str(p)) for p in images]
    kwargs = {
        "imgsz": 960,
        "conf": 0.25,
        "iou": 0.7,
        "max_det": 100,
        "classes": list(range(5)),
        "device": "cpu",
        "half": False,
        "rect": False,
        "verbose": False,
    }
    for image in arrays[:3]:
        model.predict(image, **kwargs)
    timings, rss = [], []
    process = psutil.Process()
    for image in arrays:
        started = time.perf_counter()
        model.predict(image, **kwargs)
        timings.append((time.perf_counter() - started) * 1000)
        rss.append(process.memory_info().rss / 1024**2)
    return {
        "samples": len(timings),
        "warmup": 3,
        "threads": torch.get_num_threads(),
        "mean_ms": float(np.mean(timings)),
        "p50_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "fps": 1000 / float(np.mean(timings)),
        "process_peak_rss_mb": max(rss),
        "scope": "Batch=1; preprocessing+inference+NMS+Python overhead, no decoding or IO",
    }


def plot_comparison(per_class):
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(5)
    for model, offset, color in [("baseline", -0.18, "#557a95"), ("finetuned", 0.18, "#30a46c")]:
        selected = {
            r["class"]: r for r in per_class if r["split"] == "test" and r["model"] == model
        }
        values = [selected[label]["AP50_95"] for label in CLASSES]
        bars = ax.bar(positions + offset, values, width=0.36, label=model, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set(
        xticks=positions,
        xticklabels=CLASSES,
        ylim=(0, 1.08),
        ylabel="AP@0.5:0.95",
        title="Camera_0001: baseline vs fine-tuned YOLOv8s",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(
        0.5,
        0.015,
        "Automatic Gemini labels; same episode, held-out camera view",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(REPORT / "comparison.png", dpi=160)
    plt.close(fig)


def previews(directories):
    folder = REPORT / "artifacts/comparison_previews"
    folder.mkdir(exist_ok=True)
    for frame_index in [0, 360, 720, 1080, 1440, 1770]:
        stem = f"Camera_0001_frame_{frame_index:06d}"
        path = DATASET / "images/test" / (stem + ".jpg")
        if not path.exists():
            continue
        panels = []
        for model in ["baseline", "finetuned"]:
            image = cv2.imread(str(path))
            height, width = image.shape[:2]
            predictions = read_labels(
                directories[(model, "test")] / "labels" / (stem + ".txt"), True
            )
            for prediction in predictions[predictions[:, 5] >= 0.25]:
                class_id, cx, cy, bw, bh, confidence = prediction
                x1, x2 = round((cx - bw / 2) * width), round((cx + bw / 2) * width)
                y1, y2 = round((cy - bh / 2) * height), round((cy + bh / 2) * height)
                color = (0, 40, 255) if int(class_id) in [2, 4] else (0, 220, 0)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    image,
                    f"{CLASSES[int(class_id)]} {confidence:.2f}",
                    (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
            cv2.putText(
                image,
                f"{model} | {frame_index / 30:.1f}s | conf=0.25",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            panels.append(cv2.resize(image, (960, 540)))
        cv2.imwrite(str(folder / (stem + ".jpg")), np.hstack(panels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    comparison, classes, errors, directories = [], [], [], {}
    for model_name, weights in WEIGHTS.items():
        for split in ["val", "test"]:
            overall, per_class, image_errors, save_dir = evaluate(model_name, weights, split)
            comparison.append(overall)
            classes.extend(per_class)
            errors.extend(image_errors)
            directories[(model_name, split)] = save_dir
    write_csv(REPORT / "comparison.csv", comparison)
    write_csv(REPORT / "per_class.csv", classes)
    write_csv(REPORT / "image_errors.csv", errors)
    plot_comparison(classes)
    previews(directories)
    cpu = {}
    if not args.skip_benchmark:
        images = sorted((DATASET / "images/test").glob("*.jpg"))
        images = [images[i] for i in np.linspace(0, len(images) - 1, 20).round().astype(int)]
        for model_name, weights in WEIGHTS.items():
            cpu[model_name] = benchmark(weights, images)
            print(json.dumps({"cpu_model": model_name, **cpu[model_name]}), flush=True)
    metadata = {
        "comparison": comparison,
        "cpu": cpu,
        "per_class": classes,
        "cpu_identifier": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "cpu_logical_cores": psutil.cpu_count(),
        "evaluation": {
            "imgsz": 960,
            "ap_conf": 0.001,
            "operating_conf": 0.25,
            "nms_iou": 0.7,
            "match_iou": 0.5,
            "classes": CLASSES,
        },
        "weights_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in WEIGHTS.items()
        },
        "limitations": [
            "Automatic Gemini labels, not human-verified ground truth",
            "Same episode and people seen from different camera views",
            "Frames selected for complete PPE labels; difficult frames excluded",
            "Detection metrics only; event-level alerts and shift-level false alarms unmeasured",
            "CPU throughput does not include video decoding, tracking or event rules",
        ],
    }
    (REPORT / "comparison.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
