"""資源保護：低優先順序、溫度上限、單次連續 GPU 時間上限。"""
import os
import subprocess
import time

import psutil

TEMP_LIMIT_C = 80
BURST_S = 100.0  # 規定不超過 120 秒，留餘裕
REST_S = 12.0
MIN_FREE_GB = 2.0


class TooHot(RuntimeError):
    pass


def low_priority() -> None:
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)


def gpu_status() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    ).stdout.strip().split(",")
    return {"temp_c": float(out[0]), "vram_mb": float(out[1]), "util": float(out[2])}


class LowMemory(RuntimeError):
    pass


class GpuGuard:
    """每個計算區塊之後呼叫 tick()；到時間就休息，太熱就中止。"""

    def __init__(self) -> None:
        self.t0 = self.last = time.perf_counter()
        self.max_temp = 0.0
        self.max_vram = 0.0
        self.max_rss_mb = 0.0
        self.max_burst = 0.0
        self.rests = 0

    def tick(self) -> None:
        now = time.perf_counter()
        if now - self.last > 4.0:
            s = gpu_status()
            self.max_temp = max(self.max_temp, s["temp_c"])
            self.max_vram = max(self.max_vram, s["vram_mb"])
            self.max_rss_mb = max(self.max_rss_mb, psutil.Process().memory_info().rss / 2**20)
            self.last = now
            if psutil.virtual_memory().available < MIN_FREE_GB * 2**30:
                raise LowMemory(f"系統可用記憶體低於 {MIN_FREE_GB} GB，讓給正式站")
            if s["temp_c"] > TEMP_LIMIT_C:
                raise TooHot(f"GPU {s['temp_c']}°C > {TEMP_LIMIT_C}°C")
        self.max_burst = max(self.max_burst, now - self.t0)
        if now - self.t0 > BURST_S:
            time.sleep(REST_S)
            self.rests += 1
            self.t0 = self.last = time.perf_counter()

    def report(self) -> dict:
        return {"max_temp_c": self.max_temp, "max_vram_total_mb": self.max_vram,
                "max_rss_mb": round(self.max_rss_mb), "max_burst_s": round(self.max_burst, 1), "rests": self.rests}
