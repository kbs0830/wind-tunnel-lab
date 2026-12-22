"""從 results/ 的數字畫圖、並逐條對照 docs/criteria.md 產生 results/verdict.json。"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys as _s

_s.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RES, MED = ROOT / "results", ROOT / "media"
BLUE, ORANGE, AQUA, INK, INK2, GRID, SURF = "#338ced", "#e76624", "#00a888", "#efefef", "#9c9c9c", "#303030", "#191919"
plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False, "font.size": 12, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#474747", "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def j(n):
    return json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def dress(ax, xs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.minorticks_off()


def convergence():
    ds = [20, 40, 80, 160]
    r = [j(f"cyl_ch100_d{d}") for d in ds]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, k, t, band, lim in zip(axs, ("St", "Cd_max", "Cl_max"), ("漩渦頻率 St", "阻力係數最大值", "升力係數最大值"),
                                   ((0.295, 0.305), (3.22, 3.24), (0.99, 1.01)), ((0.29, 0.31), (3.15, 3.4), (0.94, 1.06))):
        y = [a[k] for a in r]
        ax.axhspan(*band, color="#474747", alpha=0.7, lw=0)
        ax.text(20, band[0], "文獻範圍", color=INK2, va="top", fontsize=10.5)
        ax.plot(ds, y, "-o", color=BLUE, lw=2, ms=8, mec=SURF, mew=2)
        for i, v in enumerate(y):
            ax.annotate(f"{v:.4f}" if k == "St" else f"{v:.3f}", (ds[i], v), (8 if k == "Cd_max" else 0, 11), textcoords="offset points", ha="left" if k == "Cd_max" and i < 3 else "center", color=INK, fontsize=11)
        dress(ax, ds)
        ax.set(title=t, xlabel="圓柱直徑切成幾格", ylim=lim, xlim=(16, 200))
    fig.suptitle("格子切越細，三個數字都停在文獻範圍附近（管道圓柱，Re=100）", x=0.01, ha="left", fontsize=15)
    fig.tight_layout()
    fig.savefig(MED / "convergence.png", dpi=130)


def strouhal():
    fig, ax = plt.subplots(figsize=(8, 4.8))
    re = np.linspace(55, 180, 200)
    ax.plot(re, -3.3265 / re + 0.1816 + 1.6e-4 * re, color=INK2, lw=2)
    ax.text(166, 0.1835, "文獻公式\n（Williamson）", color=INK2, ha="center", va="top")
    p = [j(n) for n in ("cyl_free80_d20", "cyl_free100_d40", "cyl_free150_d20")]
    ax.plot([a["Re"] for a in p], [a["St"] for a in p], "o", color=BLUE, ms=10, mec=SURF, mew=2)
    for a in p:
        ax.annotate(f"模擬 {a['St']:.4f}", (a["Re"], a["St"]), (0, 14), textcoords="offset points", ha="center", color=INK)
    ax.set(title="風速改變時，漩渦頻率也跟著文獻公式走（開放空間圓柱）", xlabel="雷諾數 Re", ylabel="漩渦頻率 St", ylim=(0.12, 0.2))
    fig.tight_layout()
    fig.savefig(MED / "strouhal.png", dpi=130)


def speed():
    b = j("bench")
    fig, ax = plt.subplots(figsize=(8.8, 5))
    x = np.array([r["cells"] / 1e6 for r in b["rows"]])
    for k, c, n in (("gpu", BLUE, "RTX 3070"), ("cpu6", ORANGE, "CPU 6 執行緒")):
        y, lo, hi = (np.array([r[k][m] for r in b["rows"]]) for m in ("mlups", "min", "max"))
        ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(x, y, "-o", color=c, lw=2, ms=8, mec=SURF, mew=2)
        ax.text(x[-1] * 1.12, y[-1], n, color=INK, va="center")
        for u, v in zip(x, y):
            ax.annotate(f"{v:,.0f}", (u, v), (0, 11), textcoords="offset points", ha="center", color=INK, fontsize=11)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v * 100:.0f} 萬" for v in x])
    ax.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set(xlim=(x[0] * 0.85, x[-1] * 2.2), ylim=(10, 12000), xlabel="格子總數", ylabel="每秒更新幾百萬格（對數刻度）")
    ax.set_title("百萬格以上，顯卡快二十倍以上", loc="left", fontsize=15, pad=26)
    ax.text(0, 1.02, "線＝15 次中位數，淡色帶＝最慢到最快；CPU 受同時在跑的其他工作干擾，所以帶子很寬", transform=ax.transAxes, color=INK2, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(MED / "speed.png", dpi=130)


def verdict():
    e = lambda a, b: abs(a / b - 1)
    a1, a2, a3 = (j(f"exact_{n}") for n in ("a1_poiseuille", "a2_taylor_green", "a3_couette"))
    b1 = j("cyl_ch20_d80")
    c = {d: j(f"cyl_ch100_d{d}") for d in (20, 40, 80, 160)}
    f = {d: j(f"cyl_free100_d{d}") for d in (10, 20, 40)}
    m, fin = f[40], c[160]
    rows = [("A1", a1["rel_L2"], "≤0.1%", a1["rel_L2"] <= 1e-3),
            ("A2", [min(a2["order"]), a2["rel_L2"][-1]], "階數≥1.8、誤差≤0.5%", min(a2["order"]) >= 1.8 and a2["rel_L2"][-1] <= 5e-3),
            ("A3", [min(a3["order"]), a3["rel_L2"][-1], a3["torque_err"][-1]], "階數≥1.7、≤0.5%、扭矩≤1%",
             min(a3["order"]) >= 1.7 and a3["rel_L2"][-1] <= 5e-3 and a3["torque_err"][-1] <= 1e-2),
            ("B1", b1["Cd_mean"], "對 5.5795 ≤1.5%", e(b1["Cd_mean"], 5.57953523384) <= 0.015),
            ("C1", fin["St"], "0.295–0.305", 0.295 <= fin["St"] <= 0.305),
            ("C2", fin["Cd_max"], "對 3.23 ≤2%", e(fin["Cd_max"], 3.23) <= 0.02),
            ("C3", fin["Cl_max"], "0.95–1.04", 0.95 <= fin["Cl_max"] <= 1.04),
            ("D1", m["St"], "對 0.1644 ≤3%", e(m["St"], 0.1644) <= 0.03),
            ("D2", m["Cd_mean"], "對 1.325 ≤4%", e(m["Cd_mean"], 1.325) <= 0.04),
            ("D3", m["Cl_rms"], "對 0.228 ≤8%", e(m["Cl_rms"], 0.228) <= 0.08)]
    w = lambda re: -3.3265 / re + 0.1816 + 1.6e-4 * re
    s80, s150 = j("cyl_free80_d20")["St"], j("cyl_free150_d20")["St"]
    rows.append(("D4", [s80, s150], "對公式 ≤4%", e(s80, w(80)) <= 0.04 and e(s150, w(150)) <= 0.04))
    ds = [20, 40, 80, 160]
    dif = {k: [e(c[p][k], c[n][k]) for p, n in zip(ds, ds[1:])] for k in ("St", "Cd_max", "Cl_max")}
    ok = all(b < a or b < 0.002 for k in ("St", "Cd_max") for a, b in zip(dif[k], dif[k][1:]))
    rows += [("E1", {k: dif[k] for k in ("St", "Cd_max")}, "變化越來越小（<0.2% 視為雜訊）", ok),
             ("E2", {k: v[-1] for k, v in dif.items()}, "St≤1%、Cd≤1%、Cl≤3%", dif["St"][-1] <= 0.01 and dif["Cd_max"][-1] <= 0.01 and dif["Cl_max"][-1] <= 0.03),
             ("E3", [e(f[20][k], f[40][k]) for k in ("St", "Cd_mean")], "各 ≤2%", all(e(f[20][k], f[40][k]) <= 0.02 for k in ("St", "Cd_mean")))]
    enough = next(d for d in ds if e(c[d]["St"], fin["St"]) <= 0.02 and e(c[d]["Cd_max"], fin["Cd_max"]) <= 0.02 and e(c[d]["Cl_max"], fin["Cl_max"]) <= 0.05)
    sp = [r for r in j("bench")["rows"] if r["cells"] >= 1e6]
    rows.append(("F", {"中位數": [r["speedup_vs_cpu6"] for r in sp], "對 CPU 最快一次": [r["speedup_vs_cpu6_best"] for r in sp]}, "中位數≥10 倍", min(r["speedup_vs_cpu6"] for r in sp) >= 10))
    out = {"rows": [{"id": i, "value": v, "standard": s, "pass": bool(p)} for i, v, s, p in rows], "enough_D": enough}
    (RES / "verdict.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in out["rows"]:
        print("過  " if r["pass"] else "沒過", r["id"], r["value"], r["standard"])
    print("夠用的格子 D =", enough)


if __name__ == "__main__":
    verdict()
    convergence()
    strouhal()
    speed()
