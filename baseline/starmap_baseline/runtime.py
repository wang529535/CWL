"""Run manifests and phase-level time and memory measurements."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_version() -> dict:
    def git(*args: str) -> str:
        completed = subprocess.run(["git", *args], text=True, capture_output=True, check=False)
        return completed.stdout.strip() if completed.returncode == 0 else ""

    return {"commit": git("rev-parse", "HEAD") or None,
            "dirty": bool(git("status", "--porcelain", "--untracked-files=normal"))}


def environment(device) -> dict:
    import scipy
    import torch

    info = {"device": str(device), "platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda, "threads": torch.get_num_threads(),
            "host_ram_mib": psutil.virtual_memory().total / 2**20, "git": code_version()}
    if device.type == "cuda":
        info.update(gpu=torch.cuda.get_device_name(device),
                    gpu_mib=torch.cuda.get_device_properties(device).total_memory / 2**20)
        if executable := shutil.which("nvidia-smi"):
            result = subprocess.run(
                [executable, "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, capture_output=True, check=False,
            )
            info["nvidia_driver"] = result.stdout.splitlines()[0] if result.stdout else None
    return info


class Measurements:
    def __init__(self, device=None):
        self.device = device
        self.phases = {}
        self.process = psutil.Process()

    @contextmanager
    def phase(self, name: str):
        cuda = self.device is not None and self.device.type == "cuda"
        if cuda:
            import torch

            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        rss_start = self.process.memory_info().rss
        peak = [rss_start]
        done = threading.Event()

        def collect():
            while not done.wait(0.02):
                peak[0] = max(peak[0], self.process.memory_info().rss)

        sampler = threading.Thread(target=collect, daemon=True)
        sampler.start()
        try:
            yield
        finally:
            done.set()
            sampler.join()
            if cuda:
                torch.cuda.synchronize(self.device)
            stats = {
                "seconds": time.perf_counter() - start,
                "host_rss_peak_mib": max(peak[0], self.process.memory_info().rss) / 2**20,
                "host_rss_start_mib": rss_start / 2**20,
            }
            if cuda:
                stats.update(gpu_allocated_mib=torch.cuda.max_memory_allocated(self.device) / 2**20,
                             gpu_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2**20)
            self.phases[name] = stats
