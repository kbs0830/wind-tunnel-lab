"""記憶體守門員：可用記憶體連續兩次高於 8 GB 才跑下一項，一項一個程序，做過的跳過。
用法：python scripts/when_free.py cyl|bench|demo|test …（照順序）"""
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

import sys as _s

_s.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
NEED_GB, MAX_WAIT_S = 8.0, 3 * 3600
free = lambda: psutil.virtual_memory().available / 2**30


def gate():
    t, hits = time.time(), 0
    while True:
        g = free()
        hits = hits + 1 if g > NEED_GB else 0
        if hits == 2:  # 量完馬上跑，中間不再等
            return g
        if time.time() - t > MAX_WAIT_S:
            raise SystemExit(f"等太久，可用只有 {g:.1f} GB")
        time.sleep(8)


def jobs(kind):
    if kind == "cyl":
        names = subprocess.run([sys.executable, "scripts/run_cylinder.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout
        for n in re.findall(r"^(?:ch|free)\w+$", names, re.M):
            if not (ROOT / f"results/cyl_{n}.json").exists() and n != "ch100_d10":
                yield ["scripts/run_cylinder.py", n]
    elif kind == "bench":
        yield ["scripts/bench.py"]
    elif kind in ("cylinder", "airfoil", "train"):
        yield ["scripts/demo.py", kind]
    elif kind == "demo":
        for n in ("cylinder", "airfoil", "train"):
            yield ["scripts/demo.py", n]
    elif kind == "test":
        yield ["-m", "pytest", "-q", "tests"]


for kind in sys.argv[1:]:
    for a in list(jobs(kind)):
        g = gate()
        print(f"[{time.strftime('%H:%M:%S')}] 可用 {g:.1f} GB → {' '.join(a)}", flush=True)
        r = subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip() and not re.search(r"warp|cuda|cache|\"cpu|Devices", x, re.I)]
        print("\n".join(lines[-14:]), f"\n（結束碼 {r.returncode}）", flush=True)
