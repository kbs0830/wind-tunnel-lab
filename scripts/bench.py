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
REPS = 15
P_CORES = [0, 2, 4, 6, 8, 10]  # 6 顆效能核心各一條，讓 CPU 用最有利的條件跑


def wait_idle(limit=60, timeout=1200):
    t = time.time()
    while (c := psutil.cpu_percent(0.7)) >= limit:
        if time.time() - t > timeout:
            raise SystemExit(f"等了 {timeout} 秒 CPU 仍 {c}%，沒有測")
    return c


def sample(fn):
    """跑一次，回傳（秒數, 其他程式同時用掉的 CPU %）。"""
    me = psutil.Process()
    s0, p0, t = psutil.cpu_times(), me.cpu_times(), time.perf_counter()
    fn()
    dt = time.perf_counter() - t
    s1, p1 = psutil.cpu_times(), me.cpu_times()
    busy = sum(s1) - sum(s0) - (s1.idle - s0.idle)  # interrupt、dpc 算忙，誤差很小
    other = busy - (p1.user + p1.system - p0.user - p0.system)
    return dt, max(0.0, 100 * other / (dt * psutil.cpu_count()))


def stats(v, bg):
    return {"mlups": st.median(v), "min": min(v), "max": max(v), "samples": [round(x, 1) for x in v], "other_cpu_pct": [round(x) for x in bg]}


def cpu_sim(d, info, threads):
    nx, ny = info["nx"], info["ny"]
    lk = build_links(nx, ny, [circle(20 * d - 0.5, ny / 2 - 0.5, d / 2)])
    return CpuSim(nx, ny, info["nu"], lk, info["uin"], wall_y=False, u=np.zeros((ny, nx)), v=np.zeros((ny, nx)), threads=threads)


def main():
    low_priority()
    psutil.Process().cpu_affinity(P_CORES)
    rows, guard = [], GpuGuard()
    for d in DS:
        g, info = setup("free", d, 100, 0.05)
        cells = info["cells"]
        row = {"D": d, "cells": cells, "nx": info["nx"], "ny": info["ny"]}
        sims = {"gpu": (g, max(2, int(0.5 * 4e9 / cells / g.block)) * g.block)}
        for th in (1, 6):
            sims[f"cpu{th}"] = (cpu_sim(d, info, th), max(4, 2 * int(0.4 * (90e6 if th == 1 else 200e6) / cells)))
        for k, (s, n) in sims.items():
            if k == "gpu":
                fn = lambda s=s, n=n: [s.advance() for _ in range(n // s.block)]
            else:
                set_num_threads(int(k[3:]))
                fn = lambda s=s, n=n: s.advance(n)
            for _ in range(2):
                fn()  # 暖機
            v, bg = [], []
            for _ in range(REPS):
                wait_idle()
                dt, other = sample(fn)
                v.append(cells * n / dt / 1e6)
                bg.append(other)
                guard.tick()
            row[k] = stats(v, bg)
        row["speedup_vs_cpu6"] = row["gpu"]["mlups"] / row["cpu6"]["mlups"]
        row["speedup_vs_cpu6_best"] = row["gpu"]["mlups"] / row["cpu6"]["max"]
        row["speedup_vs_cpu1"] = row["gpu"]["mlups"] / row["cpu1"]["mlups"]
        rows.append(row)
        print(d, cells, {k: [round(row[k][m]) for m in ("min", "mlups", "max")] for k in sims},
              f"中位數 x{row['speedup_vs_cpu6']:.1f}，對 CPU 最快一次 x{row['speedup_vs_cpu6_best']:.1f}", flush=True)
    out = {"precision": "float32", "problem": "free cylinder Re=100, 含邊界與量力", "reps": REPS, "unit": "MLUPS（每秒百萬格更新）",
           "cpu": "i7-12700，低於標準優先順序，固定在 6 顆效能核心", "gpu": "RTX 3070", "rows": rows, "guard": guard.report(),
           "rss_mb": psutil.Process().memory_info().rss // 2**20}
    (ROOT / "results" / "bench.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


main()
