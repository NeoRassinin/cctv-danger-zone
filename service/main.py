"""Single-worker CPU inference API. Run: python -m uvicorn service.main:app."""

import asyncio
import hashlib
import io
import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv/ultralytics").resolve()))
os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from PIL import Image, JpegImagePlugin, PngImagePlugin, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO, settings

from scripts.annotate import associate

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["person", "helmet", "no_helmet", "vest", "no_vest"]
LOGGER = logging.getLogger("cctv.inference")


@dataclass(frozen=True)
class Config:
    weights: Path = ROOT / "models/ppe_finetuned.pt"
    imgsz: int = 640
    threads: int = 8
    max_inflight: int = 2
    max_bytes: int = 5 * 1024 * 1024
    max_pixels: int = 12_000_000
    token: str = ""
    expected_sha256: str = ""

    @classmethod
    def from_env(cls):
        return cls(
            weights=Path(os.getenv("MODEL_PATH", str(cls.weights))),
            imgsz=int(os.getenv("MODEL_IMGSZ", "640")),
            threads=int(os.getenv("TORCH_THREADS", "8")),
            max_inflight=int(os.getenv("MAX_INFLIGHT", "2")),
            token=os.getenv("API_TOKEN", ""),
            expected_sha256=os.getenv("MODEL_SHA256", ""),
        )


def decode_image(data, config):
    if data.startswith(b"\xff\xd8\xff"):
        reader = JpegImagePlugin.JpegImageFile
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        reader = PngImagePlugin.PngImageFile
    else:
        raise HTTPException(422, "Invalid JPEG/PNG image")
    try:
        # Explicit readers avoid unrelated format plugins / automatic dependency installation.
        with reader(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise HTTPException(415, "Only JPEG and PNG are accepted")
            if image.width * image.height > config.max_pixels:
                raise HTTPException(413, "Image dimensions exceed pixel limit")
            image.verify()
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as exc:
        raise HTTPException(422, "Invalid image") from exc
    if frame is None:
        raise HTTPException(422, "Invalid image")
    return frame


class Detector:
    def __init__(self, config):
        self.config = config
        self.lock = threading.Lock()
        self.sha256 = hashlib.sha256(config.weights.read_bytes()).hexdigest()
        expected = config.expected_sha256
        if not expected and config.weights.resolve() == Config.weights.resolve():
            expected = json.loads((ROOT / "reports/training/training_run.json").read_text())[
                "best_sha256"
            ]
        if expected and not secrets.compare_digest(expected, self.sha256):
            raise ValueError("Model SHA256 does not match expected artifact")
        torch.set_num_threads(config.threads)
        settings.update({"sync": False, "wandb": False, "mlflow": False, "comet": False})
        self.model = YOLO(str(config.weights))
        self.predict(np.zeros((config.imgsz, config.imgsz, 3), dtype=np.uint8))

    def predict(self, frame):
        with self.lock:
            result = self.model.predict(
                frame,
                device="cpu",
                imgsz=self.config.imgsz,
                rect=False,
                conf=0.25,
                iou=0.7,
                classes=list(range(5)),
                max_det=100,
                verbose=False,
            )[0]
        objects = [
            {
                "label": LABELS[int(box.cls.item())],
                "confidence": round(float(box.conf.item()), 6),
                "bbox": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            }
            for box in result.boxes
        ]
        people = associate(objects)
        return objects, people

    def infer(self, data):
        started = time.perf_counter()
        frame = decode_image(data, self.config)
        objects, people = self.predict(frame)
        return {
            "width": frame.shape[1],
            "height": frame.shape[0],
            "objects": objects,
            "people": people,
            "model_sha256": self.sha256,
            "processing_ms": round((time.perf_counter() - started) * 1000, 3),
            "bbox_format": "xyxy, original-image pixels",
            "scope": "single frame; PPE observations, not confirmed violation events",
        }


def create_app(config=None, detector_factory=Detector):
    config = config or Config.from_env()
    if not (
        1 <= config.threads <= 32
        and 1 <= config.max_inflight <= 8
        and 320 <= config.imgsz <= 1280
        and config.imgsz % 32 == 0
    ):
        raise ValueError("Invalid thread, admission or image-size configuration")

    @asynccontextmanager
    async def lifespan(application):
        application.state.ready = False
        application.state.inflight = 0
        application.state.counts = {"ok": 0, "rejected": 0, "failed": 0}
        application.state.detector = await run_in_threadpool(detector_factory, config)
        application.state.ready = True
        yield
        application.state.ready = False

    application = FastAPI(title="Warehouse PPE inference", version="1.0.0", lifespan=lifespan)

    @application.get("/health")
    async def health():
        return {"status": "alive"}

    @application.get("/ready")
    async def ready(request: Request):
        if not getattr(request.app.state, "ready", False):
            raise HTTPException(503, "Model is not ready")
        return {
            "status": "ready",
            "model_sha256": request.app.state.detector.sha256,
            "device": "cpu",
            "imgsz": config.imgsz,
            "threads": config.threads,
            "max_inflight": config.max_inflight,
            "authentication": bool(config.token),
        }

    @application.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request):
        state = request.app.state
        return "\n".join(
            [
                "# TYPE cctv_requests_total counter",
                *(f'cctv_requests_total{{result="{k}"}} {v}' for k, v in state.counts.items()),
                "# TYPE cctv_inflight gauge",
                f"cctv_inflight {state.inflight}",
                "",
            ]
        )

    @application.post(
        "/v1/detect",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    media: {"schema": {"type": "string", "format": "binary"}}
                    for media in ["image/jpeg", "image/png"]
                },
            }
        },
    )
    async def detect(request: Request):
        state = request.app.state
        if config.token and not secrets.compare_digest(
            request.headers.get("authorization", ""), "Bearer " + config.token
        ):
            raise HTTPException(401, "Invalid credentials")
        if not getattr(state, "ready", False):
            raise HTTPException(503, "Model is not ready")
        if request.headers.get("content-type", "").split(";")[0] not in {"image/jpeg", "image/png"}:
            raise HTTPException(415, "Content-Type must be image/jpeg or image/png")
        if state.inflight >= config.max_inflight:
            state.counts["rejected"] += 1
            raise HTTPException(429, "Inference capacity exceeded", headers={"Retry-After": "1"})
        # This increment has no await: admission is atomic in one event loop/worker.
        state.inflight += 1
        started = time.perf_counter()
        try:
            data = bytearray()
            try:
                async with asyncio.timeout(5):
                    async for chunk in request.stream():
                        if len(data) + len(chunk) > config.max_bytes:
                            raise HTTPException(413, "Image exceeds byte limit")
                        data.extend(chunk)
            except TimeoutError:
                raise HTTPException(408, "Image upload timeout") from None
            # Shield the worker on disconnect: do not release admission while it still runs.
            task = asyncio.create_task(run_in_threadpool(state.detector.infer, bytes(data)))
            try:
                response = await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise
            state.counts["ok"] += 1
            response["request_ms"] = round((time.perf_counter() - started) * 1000, 3)
            return response
        except HTTPException:
            state.counts["failed"] += 1
            raise
        except Exception:
            state.counts["failed"] += 1
            LOGGER.exception("Inference failed")
            raise HTTPException(500, "Inference failed") from None
        finally:
            state.inflight -= 1

    return application


app = create_app()
