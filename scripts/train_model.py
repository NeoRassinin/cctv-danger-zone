"""Fine-tune local PPE weights using a fixed configuration and validation-only selection."""

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / ".venv/ultralytics")
)
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["WANDB_DISABLED"] = "true"

import torch
from ultralytics import YOLO, settings

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--name", default="finetune_v1")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this configured experiment")
    settings.update({"sync": False, "wandb": False, "mlflow": False, "comet": False})
    torch.set_num_threads(8)
    report = ROOT / "reports/training"
    config = {
        "data": str(ROOT / "data/training_dataset/data.yaml"),
        "epochs": args.epochs,
        "patience": 8,
        "imgsz": 960,
        "batch": 4,
        "device": 0,
        "workers": 0,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.1,
        "weight_decay": 0.0005,
        "warmup_epochs": 3,
        "freeze": 10,
        "seed": 42,
        "deterministic": True,
        "amp": False,
        "cache": False,
        "plots": True,
        "val": True,
        "save": True,
        "mosaic": 0.3,
        "close_mosaic": 5,
        "mixup": 0.0,
        "scale": 0.2,
        "translate": 0.05,
        "fliplr": 0.5,
        "degrees": 0.0,
        "perspective": 0.0,
        "hsv_h": 0.01,
        "hsv_s": 0.3,
        "hsv_v": 0.2,
        "project": str(report / "artifacts"),
        "name": args.name,
        "exist_ok": False,
    }
    source = ROOT / "models/ppe.pt"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    metadata = {
        "source_weights": "models/ppe.pt",
        "source_sha256": source_hash,
        "config": config,
        "started_utc": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "selection": "Ultralytics best.pt selected on validation fitness; test unused",
        "status": "running",
    }
    report.mkdir(parents=True, exist_ok=True)
    metadata_path = report / "training_run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    model = YOLO(str(source))
    model.train(**config)
    best = Path(model.trainer.best)
    destination = ROOT / "models/ppe_finetuned.pt"
    shutil.copy2(best, destination)
    shutil.copy2(model.trainer.save_dir / "results.csv", report / "history.csv")
    if (model.trainer.save_dir / "results.png").exists():
        shutil.copy2(model.trainer.save_dir / "results.png", report / "learning_curves.png")
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("Baseline weights changed")
    metadata.update(
        {
            "status": "complete",
            "elapsed_s": time.perf_counter() - started,
            "finished_utc": datetime.now(UTC).isoformat(),
            "best_weights": str(destination.relative_to(ROOT)),
            "best_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "best_epoch": int(model.trainer.stopper.best_epoch),
            "epochs_completed": int(model.trainer.epoch) + 1,
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
