"""CPU／GPU 測速：同一題（開放空間圓柱 Re=100，含邊界與量力），float32。
CPU 上限 6 執行緒；整機 CPU 低於 60% 才開始量，並記下當時的負載。"""
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import psutil

import sys as _s

_s.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from numba import set_num_threads

from wtl.cpu import CpuSim
from wtl.cylinder import setup
from wtl.geometry import build_links, circle
from wtl.guard import GpuGuard, gpu_status, low_priority

DS = (10, 20, 28, 40)
REPS = 7


def wait_idle(limit=60, timeout=600):
    t = time.time()
    while (c := psutil.cpu_percent(2.0)) >= limit:
        if time.time() - t > timeout:
            raise SystemExit(f"等了 {timeout} 秒 CPU 仍 {c}%，沒有測")
    return c


def cpu_sim(d, info, threads):
    nx, ny = info["nx"], info["ny"]
    lk = build_links(nx, ny, [circle(20 * d - 0.5, ny / 2 - 0.5, d / 2)])
    return CpuSim(nx, ny, info["nu"], lk, info["uin"], wall_y=False, u=np.zeros((ny, nx)), v=np.zeros((ny, nx)), threads=threads)


def main():
    low_priority()
    rows, guard = [], GpuGuard()
    for d in DS:
        g, info = setup("free", d, 100, 0.05)
        cells = info["cells"]
        row = {"D": d, "cells": cells, "nx": info["nx"], "ny": info["ny"]}
        for _ in range(5):
            g.advance()
        blocks = max(2, int(1.0 * 2.5e9 / cells / g.block))
        load = wait_idle()
        v = []
        for _ in range(REPS):
            t = time.perf_counter()
            for _ in range(blocks):
                g.advance()
            v.append(cells * blocks * g.block / (time.perf_counter() - t) / 1e6)
            guard.tick()
        row["gpu"] = {"mlups": st.median(v), "min": min(v), "max": max(v), "cpu_load_before": load, "status": gpu_status()}
        del g
        for th in (1, 6):
            c = cpu_sim(d, info, th)
            set_num_threads(th)
            n = max(4, 2 * int(1.0 * (40e6 * (1 + 0.6 * (th - 1))) / cells))
            c.advance(4)
            v, loads = [], []
            for _ in range(REPS if th == 6 else 5):
                loads.append(wait_idle())
                t = time.perf_counter()
                c.advance(n)
                v.append(cells * n / (time.perf_counter() - t) / 1e6)
            row[f"cpu{th}"] = {"mlups": st.median(v), "min": min(v), "max": max(v), "cpu_load_before": loads}
            del c
        row["speedup_vs_cpu6"] = row["gpu"]["mlups"] / row["cpu6"]["mlups"]
        row["speedup_vs_cpu1"] = row["gpu"]["mlups"] / row["cpu1"]["mlups"]
        rows.append(row)
        print(d, cells, {k: round(row[k]["mlups"], 1) for k in ("gpu", "cpu1", "cpu6")}, f"x{row['speedup_vs_cpu6']:.1f}", flush=True)
    out = {"precision": "float32", "problem": "free cylinder Re=100, 含邊界與量力", "reps": REPS, "unit": "MLUPS（每秒百萬格更新）",
           "cpu": "i7-12700，低於標準優先順序", "gpu": "RTX 3070", "rows": rows, "guard": guard.report(),
           "rss_mb": psutil.Process().memory_info().rss // 2**20}
    (ROOT / "results" / "bench.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


main()
