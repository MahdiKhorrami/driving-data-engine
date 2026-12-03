"""Optional NVIDIA process-independent device sampling; never invents GPU data."""
from __future__ import annotations

import csv
import io
import shutil
import subprocess
import threading
import time


class GPUSampler:
    """Device-wide samples can include other users/processes; report that scope."""
    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples = []
        self.unavailable_reason = None
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if not shutil.which("nvidia-smi"):
            self.unavailable_reason = "nvidia-smi not found"
            return self
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self):
        while not self._stop.is_set():
            try:
                result = subprocess.run([
                    "nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
                for row in csv.reader(io.StringIO(result.stdout)):
                    index, name, memory, utilization = [x.strip() for x in row]
                    self.samples.append({"time_unix": time.time(), "index": int(index),
                                         "name": name, "memory_mib": float(memory),
                                         "utilization_percent": float(utilization)})
            except (OSError, ValueError, subprocess.SubprocessError):
                self.unavailable_reason = "GPU telemetry command failed or returned unavailable fields"
                break
            self._stop.wait(self.interval)

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=6)

    def report(self) -> dict:
        return {"scope": "device-wide on the machine running this command; not per-process",
                "samples": self.samples, "unavailable_reason": self.unavailable_reason}
