"""圓柱繞流：管道（Schäfer–Turek 標準題）與開放空間兩種。"""
import json
import time
from pathlib import Path

import numpy as np

from .geometry import build_links, circle
from .gpu import Sim
from .guard import GpuGuard

RES = Path(__file__).resolve().parents[2] / "results"
RAW = RES / "raw"


def resample(f, ny, nx, off_y):
    """把粗格子的結果放大當細格子的起點（雙線性）。off_y：第 0 列離牆多遠（管道是 0.5 格）。"""
    ny0, nx0 = f.shape
    yo = (np.arange(ny) + off_y) * (ny0 / ny) - off_y
    xo = (np.arange(nx) + 0.5) * ((nx0 - 1) / (nx - 1)) - 0.5
    j = np.clip(np.floor(yo).astype(int), 0, ny0 - 2)
    xo = np.clip(xo, 0, nx0 - 1)
    i = np.clip(np.floor(xo).astype(int), 0, nx0 - 2)
    ty, tx = np.clip(yo - j, 0, 1)[:, None], np.clip(xo - i, 0, 1)[None]
    a, b = f[j][:, i], f[j][:, i + 1]
    c, d = f[j + 1][:, i], f[j + 1][:, i + 1]
    return (1 - ty) * ((1 - tx) * a + tx * b) + ty * ((1 - tx) * c + tx * d)


def setup(kind, d, re, um, width=40, up=20, down=30, device="cuda:0", block=100, init=None, comp=False):
    """um：平均流速（格子單位）。回傳 Sim 與說明。"""
    nu = um * d / re
    if kind == "channel":
        ny, nx = round(4.1 * d), 22 * d + 1
        cx, cy = 2 * d - 0.5, 2 * d - 0.5
        y = np.arange(ny) + 0.5
        uin = 6 * um * y * (ny - y) / ny**2
    else:
        ny, nx = width * d, (up + down) * d + 1
        cx, cy = up * d - 0.5, ny / 2 - 0.5
        uin = np.full(ny, um)
    lk = build_links(nx, ny, [circle(cx, cy, d / 2)])
    kw = {}
    if init is not None:
        z = np.load(RAW / f"{init}.npz")
        off = 0.5
        s = um / float(z["um"])
        kw = {"rho": resample(z["r"], ny, nx, off) * s * s, "u": resample(z["u"], ny, nx, off) * s,
              "v": resample(z["v"], ny, nx, off) * s}
    else:
        # 小擾動，讓漩渦早點開始（不影響穩定後的結果）
        yy, xx = np.mgrid[0:ny, 0:nx]
        kw["u"] = np.zeros((ny, nx))  # 從靜止開始，入口風速慢慢拉上來（見 run 的 ramp），避免聲波亂彈
        kw["v"] = 0.2 * um * np.exp(-(((xx - cx - 1.5 * d) / d) ** 2) - ((yy - cy) / d) ** 2)
    sim = Sim(nx, ny, nu, lk=lk, wall_y=kind == "channel", open_x=True, uin=uin, center=(cx, cy), device=device,
              block=block, comp=comp, **kw)
    return sim, {"kind": kind, "D": d, "comp": comp, "Re": re, "U": um, "nu": nu, "tau": 3 * nu + 0.5, "Ma": um * 3**0.5,
                 "nx": nx, "ny": ny, "cells": nx * ny, "width_D": ny / d, "uin": uin}


def analyse(t, cd, cl, steady=False, periods=10):
    """最後 periods 個週期的統計。t 的單位是 D/U。"""
    c = cl - cl[len(cl) // 2:].mean()
    up = np.nonzero((c[:-1] < 0) & (c[1:] >= 0))[0]
    if not steady and len(up) < periods + 1:
        raise ValueError(f"只有 {len(up)} 個週期，跑不夠久")
    if steady:
        return {"steady": True, "Cd_mean": float(cd[-len(cd) // 10:].mean()), "Cl_mean": float(cl[-len(cl) // 10:].mean()),
                "Cd_drift": float(np.ptp(cd[-len(cd) // 5:]))}
    tz = t[up] - c[up] * (t[up + 1] - t[up]) / (c[up + 1] - c[up])
    a, b = up[-periods - 1], up[-1]
    h = up[-periods // 2 - 1]
    per = np.diff(tz[-periods - 1:])
    return {"steady": False, "St": float(1 / per.mean()), "St_spread": float(per.std() / per.mean()),
            "Cd_mean": float(cd[a:b].mean()), "Cd_max": float(cd[a:b].max()), "Cd_min": float(cd[a:b].min()),
            "Cl_max": float(cl[a:b].max()), "Cl_min": float(cl[a:b].min()),
            "Cl_rms": float(np.sqrt(((cl[a:b] - cl[a:b].mean()) ** 2).mean())),
            # 前半段與後半段的差：檢查是不是真的穩定了
            "settled_Cd": float(abs(cd[a:h].mean() / cd[h:b].mean() - 1)),
            "settled_Cl": float(abs(np.ptp(cl[a:h]) / np.ptp(cl[h:b]) - 1)), "periods": periods}


def run(name, kind, d, re, um=0.05, tconv=120, init=None, ramp=None, guard=None, save_fields=False, **kw):
    sim, info = setup(kind, d, re, um, init=init, **kw)
    uin = info.pop("uin")
    guard = guard or GpuGuard()
    ramp = 0 if init else (ramp or (20 if kind == "channel" else 30))  # 單位 D/U
    blocks = int(np.ceil(tconv * d / um / sim.block))
    f, t0, slept = [], time.perf_counter(), guard.rests
    for i in range(blocks):
        tt = (i + 0.5) * sim.block * um / d
        if tt < ramp + 1 and ramp:
            sim.uin.assign((uin * 0.5 * (1 - np.cos(np.pi * min(tt / ramp, 1)))).astype("f4"))
        f.append(sim.advance()[:, :2])
        if not np.isfinite(f[-1][-1]).all():
            raise FloatingPointError(f"{name} 發散（第 {sim.t} 步）")
        guard.tick()
    wall = time.perf_counter() - t0
    f = np.concatenate(f) * 2 / (um**2 * d)
    t = (np.arange(len(f)) + 1) * um / d
    out = {"name": name, **info, "steps": sim.t, "tconv": tconv, "init": init, "ramp": ramp, **analyse(t, f[:, 0], f[:, 1], steady=re < 45),
           "wall_s": round(wall, 1), "guard": guard.report()}
    RAW.mkdir(parents=True, exist_ok=True)
    (RES / f"cyl_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    s = max(1, len(t) // 8000)
    np.savez_compressed(RES / f"series_{name}.npz", t=t[::s].astype("f4"), cd=f[::s, 0].astype("f4"), cl=f[::s, 1].astype("f4"))
    if save_fields:
        r, u, v = sim.fields()
        np.savez(RAW / f"{name}.npz", r=r, u=u, v=v, um=um)
    return out
