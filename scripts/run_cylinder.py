"""跑圓柱案例。用法：python scripts/run_cylinder.py 名稱 [名稱…]；不給名稱就列出清單。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wtl.cylinder import run
from wtl.guard import GpuGuard, low_priority

CASES = {
    # B：管道 Re=20（穩定）
    **{f"ch20_d{d}": dict(kind="channel", d=d, re=20, tconv=80) for d in (20, 40, 80)},
    # 對照：沒改之前的弱可壓版，誤差跟速度設定的平方成正比
    **{f"ch20_d20_comp_u{int(u * 1000):03d}": dict(kind="channel", d=20, re=20, um=u, tconv=80, comp=True)
       for u in (0.1, 0.05, 0.025)},
    # C、E：管道 Re=100
    "ch100_d10": dict(kind="channel", d=10, re=100),
    "ch100_d20": dict(kind="channel", d=20, re=100),
    "ch100_d40": dict(kind="channel", d=40, re=100, save_fields=True),
    "ch100_d80": dict(kind="channel", d=80, re=100, tconv=80, init="ch100_d40", save_fields=True),
    "ch100_d160": dict(kind="channel", d=160, re=100, tconv=65, init="ch100_d80"),
    # 馬赫數（速度設定）敏感度
    "ch100_d40_u025": dict(kind="channel", d=40, re=100, um=0.025, tconv=80, init="ch100_d40"),
    # D、E：開放空間
    "free100_d10": dict(kind="free", d=10, re=100, tconv=200),
    "free100_d20": dict(kind="free", d=20, re=100, tconv=200, save_fields=True),
    "free100_d40": dict(kind="free", d=40, re=100, tconv=110, init="free100_d20"),
    "free80_d20": dict(kind="free", d=20, re=80, tconv=250),
    "free150_d20": dict(kind="free", d=20, re=150, tconv=200),
    # 計算範圍大小的影響
    "free100_d20_w20": dict(kind="free", d=20, re=100, tconv=200, width=20),
    "free100_d20_w80": dict(kind="free", d=20, re=100, tconv=200, width=80),
}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    low_priority()
    names = sys.argv[1:]
    if not names:
        print("\n".join(CASES))
    g = GpuGuard()
    for n in names:
        o = run(n, guard=g, **CASES[n])
        keys = ("St", "St_spread", "Cd_drift", "Cl_mean", "Cd_mean", "Cd_max", "Cl_max", "Cl_rms", "settled_Cd", "settled_Cl", "wall_s")
        print(n, {k: round(o[k], 5) for k in keys if k in o}, "MLUPS", round(o["cells"] * o["steps"] / o["wall_s"] / 1e6), flush=True)
    print(g.report())
