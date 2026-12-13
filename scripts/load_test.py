"""Start a real local HTTP server, exercise CPU inference, save measured load results."""

import argparse
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import cv2
import httpx
import matplotlib
import numpy as np
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stop_server(process, children):
    """Stop only this run's server tree, including the Windows venv redirector child."""
    targets = list(children)
    with suppress(psutil.NoSuchProcess):
        targets.append(psutil.Process(process.pid))
    for target in targets:
        with suppress(psutil.NoSuchProcess):
            target.terminate()
    _, alive = psutil.wait_procs(targets, timeout=10)
    for target in alive:
        target.kill()
    process.wait(timeout=5)


def payloads():
    result, manifest = [], []
    for video, seconds in [
        ("Camera_0001.mp4", [0, 10, 20, 30, 40]),
        ("input.mp4", [0, 4, 8, 12, 16]),
    ]:
        cap = cv2.VideoCapture(str(ROOT / "video" / video))
        if not cap.isOpened():
            raise ValueError(f"Cannot open {video}")
        for second in seconds:
            cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode {video} at {second}")
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("JPEG encoding failed")
            data = encoded.tobytes()
            result.append(data)
            manifest.append(
                {
                    "video": video,
                    "second": second,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        cap.release()
    return result, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/inference")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    artifacts = args.output / "artifacts"
    artifacts.mkdir(exist_ok=True)
    data, inputs = payloads()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "MODEL_IMGSZ": "640",
        "TORCH_THREADS": "8",
        "MAX_INFLIGHT": "2",
        "API_TOKEN": "",
        "PYTHONIOENCODING": "utf-8",
    }
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "service.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--limit-concurrency",
        "32",
        "--timeout-keep-alive",
        "5",
        "--no-access-log",
    ]
    rows, resources, summaries = [], [], []
    phase = ["startup"]
    stop = threading.Event()
    started = time.perf_counter()
    with (artifacts / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        owned_children = []
        try:
            ready = None
            with httpx.Client(timeout=30, trust_env=False) as client:
                for _ in range(120):
                    if process.poll() is not None:
                        raise RuntimeError("Server exited; inspect artifacts/server.log")
                    try:
                        response = client.get(base + "/ready", timeout=1)
                        if response.status_code == 200:
                            ready = response.json()
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.5)
                if ready is None:
                    raise RuntimeError("Readiness timeout")
                owned_children = psutil.Process(process.pid).children(recursive=True)
                warmup = client.post(
                    base + "/v1/detect", content=data[0], headers={"Content-Type": "image/jpeg"}
                )
                warmup.raise_for_status()
                sample = warmup.json()
                assert sample["width"] == 1920 and sample["height"] == 1080
                assert sample["objects"], "Smoke image unexpectedly has no detections"
                (args.output / "smoke_response.json").write_text(
                    json.dumps(sample, indent=2) + "\n"
                )
                for index in range(3):
                    client.post(
                        base + "/v1/detect",
                        content=data[index],
                        headers={"Content-Type": "image/jpeg"},
                    ).raise_for_status()

            def monitor():
                server = psutil.Process(process.pid)
                # Windows venv python.exe can be a launcher; include the actual server child.
                tree = [server, *server.children(recursive=True)]
                for item in tree:
                    item.cpu_percent()
                with httpx.Client(timeout=2, trust_env=False) as observer:
                    while not stop.wait(0.25):
                        begin = time.perf_counter()
                        try:
                            status = observer.get(base + "/health").status_code
                            resources.append(
                                {
                                    "phase": phase[0],
                                    "elapsed_s": begin - started,
                                    "rss_mb": sum(item.memory_info().rss for item in tree)
                                    / 1024**2,
                                    "cpu_percent": sum(item.cpu_percent() for item in tree),
                                    "health_ms": (time.perf_counter() - begin) * 1000,
                                    "health_status": status,
                                }
                            )
                        except (httpx.HTTPError, psutil.Error):
                            resources.append(
                                {
                                    "phase": phase[0],
                                    "elapsed_s": begin - started,
                                    "rss_mb": 0,
                                    "cpu_percent": 0,
                                    "health_ms": (time.perf_counter() - begin) * 1000,
                                    "health_status": 0,
                                }
                            )

            sensor = threading.Thread(target=monitor, daemon=True)
            sensor.start()
            for concurrency in [1, 2, 4, 8]:
                phase[0] = f"clients_{concurrency}"
                stage_start = time.perf_counter()
                deadline = stage_start + args.seconds

                def worker(worker_id, deadline=deadline, concurrency=concurrency):
                    local, counter = [], worker_id
                    with httpx.Client(timeout=30, trust_env=False) as client:
                        while time.perf_counter() < deadline:
                            begin = time.perf_counter()
                            try:
                                response = client.post(
                                    base + "/v1/detect",
                                    content=data[counter % len(data)],
                                    headers={"Content-Type": "image/jpeg"},
                                )
                                code = response.status_code
                                if code == 200:
                                    body = response.json()
                                    assert body["model_sha256"] == ready["model_sha256"]
                                    assert isinstance(body["objects"], list)
                            except (httpx.HTTPError, ValueError, AssertionError):
                                code = 0
                            local.append(
                                {
                                    "concurrency": concurrency,
                                    "status": code,
                                    "latency_ms": (time.perf_counter() - begin) * 1000,
                                    "elapsed_s": begin - started,
                                    "input_index": counter % len(data),
                                }
                            )
                            counter += 1
                            if code != 200:
                                time.sleep(0.05)
                    return local

                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    stage_rows = [
                        r for result in pool.map(worker, range(concurrency)) for r in result
                    ]
                duration = time.perf_counter() - stage_start
                rows.extend(stage_rows)
                counts = Counter(r["status"] for r in stage_rows)
                latencies = [r["latency_ms"] for r in stage_rows if r["status"] == 200]
                summary = {
                    "concurrency": concurrency,
                    "duration_s": duration,
                    "requests": len(stage_rows),
                    "ok": counts[200],
                    "rejected_429": counts[429],
                    "unexpected_errors": sum(n for c, n in counts.items() if c not in [200, 429]),
                    "successful_rps": counts[200] / duration,
                    "total_rps": len(stage_rows) / duration,
                    "p50_ms": float(np.percentile(latencies, 50)),
                    "p95_ms": float(np.percentile(latencies, 95)),
                    "p99_ms": float(np.percentile(latencies, 99)),
                }
                summaries.append(summary)
                print(json.dumps(summary), flush=True)
            phase[0] = "recovery"
            with httpx.Client(timeout=30, trust_env=False) as client:
                recovery = [
                    client.post(
                        base + "/v1/detect",
                        content=data[i % len(data)],
                        headers={"Content-Type": "image/jpeg"},
                    ).status_code
                    for i in range(10)
                ]
                counters = client.get(base + "/metrics").text
            stop.set()
            sensor.join(timeout=3)
            write_csv(args.output / "requests.csv", rows)
            write_csv(args.output / "resources.csv", resources)
            write_csv(args.output / "summary.csv", summaries)
            result = {
                "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "method": (
                    "Real HTTP, closed loop, persistent connections, 50ms backoff after rejection"
                ),
                "seconds_per_stage": args.seconds,
                "ready": ready,
                "inputs": inputs,
                "platform": platform.platform(),
                "cpu": os.getenv("PROCESSOR_IDENTIFIER", ""),
                "logical_cores": psutil.cpu_count(),
                "python": platform.python_version(),
                "server_command": command[1:],
                "stages": summaries,
                "rss_peak_mb": max(r["rss_mb"] for r in resources),
                "health_p95_ms": float(np.percentile([r["health_ms"] for r in resources], 95)),
                "health_failures": sum(r["health_status"] != 200 for r in resources),
                "recovery_statuses": recovery,
                "server_metrics": counters,
                "limitations": [
                    "Local Windows CPU process; not Docker or a production host",
                    "640px service load metrics do not establish 960px detection accuracy",
                    "Short closed-loop test; not a soak test or SLA proof",
                ],
            }
            (args.output / "load_test.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            labels = [str(s["concurrency"]) for s in summaries]
            axes[0].bar(labels, [s["successful_rps"] for s in summaries])
            axes[0].set_ylabel("Successful requests/s")
            axes[1].plot(labels, [s["p95_ms"] for s in summaries], marker="o")
            axes[1].set_ylabel("Successful HTTP p95, ms")
            axes[2].bar(labels, [s["ok"] for s in summaries], label="200")
            axes[2].bar(
                labels,
                [s["rejected_429"] for s in summaries],
                bottom=[s["ok"] for s in summaries],
                label="429",
            )
            axes[2].set_ylabel("Requests")
            axes[2].legend()
            for ax in axes:
                ax.set_xlabel("Concurrent clients")
            fig.suptitle("CPU HTTP inference, imgsz=640, one worker, admission=2")
            fig.tight_layout()
            fig.savefig(args.output / "load_test.png", dpi=160)
            plt.close(fig)
            assert all(s["unexpected_errors"] == 0 for s in summaries)
            assert summaries[-1]["rejected_429"] > 0
            assert all(code == 200 for code in recovery)
            assert result["health_failures"] == 0
            print("Load test and recovery checks passed.", flush=True)
        finally:
            stop.set()
            stop_server(process, owned_children)


if __name__ == "__main__":
    main()
