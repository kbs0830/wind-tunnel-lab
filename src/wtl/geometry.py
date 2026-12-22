"""幾何：用帶號距離函數（SDF，負的在物體裡）描述形狀，算出每條「碰到牆的連線」的位置 q。

座標：格子中心在 (i, j)，i、j 從 0 起算。
"""
from dataclasses import dataclass

import numpy as np

# D2Q9 方向：0 靜止，之後兩兩相反（1↔2、3↔4、5↔6、7↔8）
CX = np.array([0, 1, -1, 0, 0, 1, -1, 1, -1])
CY = np.array([0, 0, 0, 1, -1, 1, -1, -1, 1])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7])


def circle(cx, cy, r):
    return lambda x, y: np.hypot(x - cx, y - cy) - r


def polygon(pts):
    """任意簡單多邊形的 SDF（pts: (n,2)，順逆時針都可以）。"""
    pts = np.asarray(pts, float)
    a, b = pts, np.roll(pts, -1, axis=0)

    def sdf(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        d2 = np.full(x.shape, np.inf)
        inside = np.zeros(x.shape, bool)
        for (ax, ay), (bx, by) in zip(a, b):
            ex, ey = bx - ax, by - ay
            t = np.clip(((x - ax) * ex + (y - ay) * ey) / (ex * ex + ey * ey), 0, 1)
            d2 = np.minimum(d2, (x - ax - t * ex) ** 2 + (y - ay - t * ey) ** 2)
            if ay != by:
                cross = (ay > y) != (by > y)
                inside ^= cross & (x < ex * (y - ay) / ey + ax)
        d = np.sqrt(d2)
        return np.where(inside, -d, d)

    return sdf


@dataclass
class Links:
    solid: np.ndarray  # (ny, nx) bool
    idx: np.ndarray    # (nb,) 貼著物體的流體格子（y*nx+x）
    q: np.ndarray      # (nb, 9) 沿方向 i 到牆的距離比例；沒碰到牆是 -1
    body: np.ndarray   # (nb, 9) 1＝要算力的物體
    wx: np.ndarray     # (nb, 9) 牆面交點座標
    wy: np.ndarray


def build_links(nx, ny, bodies, measured=0) -> Links:
    """bodies：SDF 清單；measured：第幾個物體要量力。邊緣兩圈以外才能放物體。"""
    yy, xx = np.mgrid[0:ny, 0:nx]
    sd = np.stack([b(xx, yy) for b in bodies])
    solid = sd.min(axis=0) <= 0

    near = np.zeros_like(solid)
    hit = []
    for i in range(1, 9):
        nb = np.roll(solid, (-CY[i], -CX[i]), axis=(0, 1)) & ~solid
        hit.append(nb)
        near |= nb
    js, is_ = np.nonzero(near)
    n = len(js)
    q = np.full((n, 9), -1.0)
    body = np.zeros((n, 9), np.int32)
    wx, wy = np.zeros((n, 9)), np.zeros((n, 9))
    for i in range(1, 9):
        m = hit[i - 1][js, is_]
        x0, y0 = is_[m].astype(float), js[m].astype(float)
        lo, hi = np.zeros(m.sum()), np.ones(m.sum())
        for _ in range(40):  # 二分法找牆面
            mid = 0.5 * (lo + hi)
            s = np.min([b(x0 + mid * CX[i], y0 + mid * CY[i]) for b in bodies], axis=0)
            hi = np.where(s <= 0, mid, hi)
            lo = np.where(s <= 0, lo, mid)
        qq = np.clip(hi, 1e-6, 1.0)
        # q<0.5 要用到反方向那格；如果那格也是固體就退回 q=0.5
        back = solid[(js[m] - CY[i]) % ny, (is_[m] - CX[i]) % nx]
        px, py = x0 + qq * CX[i], y0 + qq * CY[i]
        which = np.argmin([b(px, py) for b in bodies], axis=0) if len(bodies) > 1 else np.zeros(len(qq), int)
        q[m, i] = np.where(back & (qq < 0.5), 0.5, qq)
        body[m, i] = which == measured
        wx[m, i], wy[m, i] = px, py
    return Links(solid, (js * nx + is_).astype(np.int32), q, body, wx, wy)
