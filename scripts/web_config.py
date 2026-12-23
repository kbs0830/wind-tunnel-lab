"""網頁版格子設定的取捨：計算範圍、風速設定對 St、Cd 的影響（標準同 criteria D 組）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")
import psutil

from wtl.cylinder import run
from wtl.guard import GpuGuard, low_priority

low_priority()
g = GpuGuard()
for d, w, up, down, um in ((20, 32, 12, 39, 0.08), (20, 32, 16, 35, 0.08), (20, 32, 12, 39, 0.05), (20, 32, 12, 39, 0.1), (16, 40, 14, 50, 0.08), (20, 38, 14, 37, 0.08)):
    assert psutil.virtual_memory().available > 8 * 2**30, "可用記憶體不到 8 GB"
    o = run("webcfg", "free", d, 100, um=um, tconv=170, width=w, up=up, down=down, guard=g)
    print(f"D{d} H{w} up{up} down{down} U{um} cells {o['cells']} St {o['St']:.4f} ({(o['St']/.1644-1)*100:+.1f}%) Cd {o['Cd_mean']:.3f} ({(o['Cd_mean']/1.325-1)*100:+.1f}%) Clrms {o['Cl_rms']:.3f} ({(o['Cl_rms']/.228-1)*100:+.1f}%) settle {o['settled_Cl']:.3f}", flush=True)
