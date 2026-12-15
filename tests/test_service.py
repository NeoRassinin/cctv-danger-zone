import asyncio
import hashlib
import io
import subprocess
import sys
import time
from dataclasses import replace

import httpx
import numpy as np
import psutil
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from scripts.annotate import associate
from scripts.load_test import stop_server
from service.main import Config, Detector, create_app


def jpeg():
    stream = io.BytesIO()
    Image.new("RGB", (48, 32)).save(stream, format="JPEG")
    return stream.getvalue()


class FakeDetector:
    sha256 = "test-artifact"

    def __init__(self, config):
        self.config = config

    def infer(self, data):
        from service.main import decode_image

        frame = decode_image(data, self.config)
        time.sleep(0.05)
        return {"width": frame.shape[1], "height": frame.shape[0], "objects": [], "people": []}


def test_contract_and_limits():
    app = create_app(replace(Config(), token="test-token", max_bytes=1500), FakeDetector)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["model_sha256"] == "test-artifact"
        assert (
            client.post(
                "/v1/detect", content=jpeg(), headers={"Content-Type": "image/jpeg"}
            ).status_code
            == 401
        )
        headers = {"Content-Type": "image/jpeg", "Authorization": "Bearer test-token"}
        response = client.post("/v1/detect", content=jpeg(), headers=headers)
        assert response.status_code == 200
        assert response.json()["width"] == 48
        assert client.post("/v1/detect", content=b"invalid", headers=headers).status_code == 422
        assert client.post("/v1/detect", content=b"x" * 1501, headers=headers).status_code == 413
        assert (
            client.post(
                "/v1/detect", content=b"{}", headers={**headers, "Content-Type": "application/json"}
            ).status_code
            == 415
        )
        assert app.state.inflight == 0
        assert 'result="ok"} 1' in client.get("/metrics").text


def test_pixel_limit_and_model_failure_release_slot():
    class Broken(FakeDetector):
        def infer(self, data):
            if data == b"broken":
                raise RuntimeError("private implementation details")
            return super().infer(data)

    app = create_app(replace(Config(), max_pixels=100), Broken)
    with TestClient(app) as client:
        headers = {"Content-Type": "image/jpeg"}
        assert client.post("/v1/detect", content=jpeg(), headers=headers).status_code == 413
        response = client.post("/v1/detect", content=b"broken", headers=headers)
        assert response.status_code == 500
        assert "private" not in response.text
        assert app.state.inflight == 0


def test_concurrent_admission_and_recovery():
    async def scenario():
        app = create_app(replace(Config(), max_inflight=1), FakeDetector)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            responses = await asyncio.gather(
                *[
                    client.post(
                        "/v1/detect", content=jpeg(), headers={"Content-Type": "image/jpeg"}
                    )
                    for _ in range(4)
                ]
            )
            assert sorted(r.status_code for r in responses) == [200, 429, 429, 429]
            assert app.state.inflight == 0
            assert (await client.get("/ready")).status_code == 200
            assert (
                await client.post(
                    "/v1/detect", content=jpeg(), headers={"Content-Type": "image/jpeg"}
                )
            ).status_code == 200

    asyncio.run(scenario())


def test_missing_or_corrupt_weights_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        Detector(replace(Config(), weights=tmp_path / "missing.pt"))
    path = tmp_path / "fake.pt"
    path.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="SHA256"):
        Detector(replace(Config(), weights=path, expected_sha256="0" * 64))


def test_real_model_contract():
    """Real local weights: validates loading, hash and the network tensor path."""
    config = replace(Config(), imgsz=640, threads=2)
    detector = Detector(config)
    assert detector.sha256 == hashlib.sha256(config.weights.read_bytes()).hexdigest()
    objects, people = detector.predict(np.zeros((64, 96, 3), dtype=np.uint8))
    assert isinstance(objects, list) and isinstance(people, list)
    assert all(
        obj["label"] in {"person", "helmet", "no_helmet", "vest", "no_vest"} for obj in objects
    )


def test_missing_or_contradictory_ppe_stays_unknown():
    person = {"label": "person", "bbox": [0, 0, 100, 200], "confidence": 0.9}
    assert associate([person])[0]["helmet"] == "unknown"
    objects = [
        person,
        {"label": "helmet", "bbox": [25, 0, 75, 30], "confidence": 0.9},
        {"label": "no_helmet", "bbox": [25, 0, 75, 30], "confidence": 0.8},
    ]
    assert associate(objects)[0]["helmet"] == "unknown"


def test_benchmark_terminates_owned_process_tree():
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    time.sleep(0.3)
    parent = psutil.Process(process.pid)
    children = parent.children(recursive=True)
    stop_server(process, children)
    assert process.poll() is not None
    assert all(not child.is_running() for child in children)
