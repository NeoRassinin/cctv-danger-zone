"""Build video-separated datasets from Gemini prelabels without random frame splitting."""

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

MODEL_NAMES = [
    "person",
    "hardhat",
    "no-hardhat",
    "safety vest",
    "no-safety vest",
    "no-mask",
    "gloves",
    "safety shoes",
    "excavator",
    "wheel loader",
    "dump truck",
    "goggles",
    "no-goggles",
    "no-gloves",
]
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/training_dataset"
REPORT = ROOT / "reports/training"


def complete(annotation):
    """Exclude uncertain frames rather than train unknown PPE as background."""
    return not annotation["needs_review"] and all(
        person[kind + "_status"] != "unknown"
        for person in annotation["persons"]
        for kind in ["helmet", "vest"]
    )


def load_records(frames, annotations):
    with (frames / "frames.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for row in rows:
        stem = Path(row["image"]).stem
        raw = annotations / "raw" / (stem + ".json")
        record = json.loads(raw.read_text(encoding="utf-8"))
        if "annotation" not in record:
            raise ValueError(f"Missing valid annotation: {raw}")
        source = frames / row["image"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != record["source_sha256"]:
            raise ValueError(f"Source image changed: {source}")
        label = annotations / "labels" / (stem + ".txt")
        records.append((row, record, source, label))
    return records


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    sources = [
        (ROOT / "data/annotation_frames", ROOT / "data/annotations_gemini"),
        (ROOT / "data/evaluation_frames", ROOT / "data/evaluation_gemini"),
    ]
    decisions, summary, seen = [], {}, {}
    split_for = {
        "Camera_0000.mp4": "train",
        "input.mp4": "train",
        "Camera_0002.mp4": "val",
        "Camera_0001.mp4": "test",
    }
    for frames, annotations in sources:
        for row, record, source, label in load_records(frames, annotations):
            split = split_for[row["video"]]
            eligible = complete(record["annotation"])
            digest = record["source_sha256"]
            if digest in seen and seen[digest] != split:
                raise ValueError(f"Exact duplicate across splits: {source}")
            seen[digest] = split
            item = summary.setdefault(
                split,
                {"available": 0, "included": 0, "excluded": 0, "objects": Counter(), "videos": {}},
            )
            item["available"] += 1
            item["included" if eligible else "excluded"] += 1
            video = item["videos"].setdefault(row["video"], {"included": 0, "excluded": 0})
            video["included" if eligible else "excluded"] += 1
            decisions.append(
                {
                    "split": split,
                    "video": row["video"],
                    "image": row["image"],
                    "frame_index": row["frame_index"],
                    "time_s": row["time_s"],
                    "included": eligible,
                    "image_sha256": digest,
                    "model_needs_review": record["annotation"]["needs_review"],
                    "reason": "complete model labels" if eligible else "review flag or unknown PPE",
                }
            )
            if not eligible:
                continue
            for folder in ["images", "labels"]:
                (DATASET / folder / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, DATASET / "images" / split / source.name)
            shutil.copy2(label, DATASET / "labels" / split / label.name)
            for line in label.read_text(encoding="utf-8").splitlines():
                class_id = int(line.split()[0])
                if not 0 <= class_id <= 4:
                    raise ValueError(f"Unexpected target class in {label}")
                item["objects"][MODEL_NAMES[class_id]] += 1
    for split in ["train", "val", "test"]:
        if not summary.get(split, {}).get("included"):
            raise ValueError(f"No complete frames in {split}")
        actual = len(list((DATASET / "images" / split).glob("*.jpg")))
        if actual != summary[split]["included"]:
            raise ValueError(f"Stale images in generated {split} directory")
    config = {
        "path": DATASET.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(MODEL_NAMES)),
    }
    (DATASET / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with (REPORT / "split_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    metadata = {
        "splits": summary,
        "seed": 42,
        "verified_ground_truth": False,
        "label_source": "google/gemini-3.8-flash; no human verification",
        "selection": "Exclude frames with model review flag or any unknown PPE status",
        "source_separation": "Separate video files; no random frame split; exact hashes checked",
        "dependence": (
            "Camera_0000/0001/0002 appear to show the same episode and people "
            "from different cameras"
        ),
        "interpretation": "Cross-view exploratory evaluation, not independent shifts or people",
        "classes": dict(enumerate(MODEL_NAMES)),
        "head_policy": "Keep original 14-class head and evaluate only target classes 0..4",
    }
    (REPORT / "dataset_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
