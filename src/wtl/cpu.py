"""同一套演算法的 CPU 版（Numba，多執行緒＋SIMD，float32）。

兩個用途：跟 GPU 比速度；另外寫一份程式，拿來核對 GPU 版沒寫錯。只支援圓柱題（不可壓、沒有推力與紊流模型）。
"""
import numpy as np
from numba import njit, prange, set_num_threads

from .geometry import CX, CY, OPP, W, Links

F = np.float32
_CX, _CY, _OPP, _W = CX.astype(np.int64), CY.astype(np.int64), OPP.astype(np.int64), W.astype(F)


@njit(inline="always", fastmath=True)
def _collide(f0, f1, f2, f3, f4, f5, f6, f7, f8, op, om):
    dr = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
    ux = f1 - f2 + f5 - f6 + f7 - f8
    uy = f3 - f4 + f5 - f6 - f7 + f8
    uu = F(1.5) * (ux * ux + uy * uy)
    w1, w5, h, c3, c45 = F(1 / 9), F(1 / 36), F(0.5), F(3), F(4.5)
    s, d = ux + uy, ux - uy
    a1 = op * (h * (f1 + f2) - w1 * (dr + c45 * ux * ux - uu))
    b1 = om * (h * (f1 - f2) - w1 * c3 * ux)
    a3 = op * (h * (f3 + f4) - w1 * (dr + c45 * uy * uy - uu))
    b3 = om * (h * (f3 - f4) - w1 * c3 * uy)
    a5 = op * (h * (f5 + f6) - w5 * (dr + c45 * s * s - uu))
    b5 = om * (h * (f5 - f6) - w5 * c3 * s)
    a7 = op * (h * (f7 + f8) - w5 * (dr + c45 * d * d - uu))
    b7 = om * (h * (f7 - f8) - w5 * c3 * d)
    return (f0 - op * (f0 - F(4 / 9) * (dr - uu)), f1 - a1 - b1, f2 - a1 + b1, f3 - a3 - b3, f4 - a3 + b3,
            f5 - a5 - b5, f6 - a5 + b5, f7 - a7 - b7, f8 - a7 + b7)


@njit(parallel=True, fastmath=True)
def _bulk(A, B, op, om, wall, uin):
    _, ny, nx = A.shape
    for y in prange(ny):
        ym, yp = (y - 1) % ny, (y + 1) % ny
        a0, a1, a2, a3, a4 = A[0, y], A[1, y], A[2, y], A[3, ym], A[4, yp]
        a5, a6, a7, a8 = A[5, ym], A[6, yp], A[7, yp], A[8, ym]
        b0, b1, b2, b3, b4, b5, b6, b7, b8 = B[0, y], B[1, y], B[2, y], B[3, y], B[4, y], B[5, y], B[6, y], B[7, y], B[8, y]
        lo, hi = wall and y == 0, wall and y == ny - 1
        if not (lo or hi):
            for x in range(1, nx - 1):  # 主迴圈：沒有分支，編譯器可以向量化
                b0[x], b1[x], b2[x], b3[x], b4[x], b5[x], b6[x], b7[x], b8[x] = _collide(
                    a0[x], a1[x - 1], a2[x + 1], a3[x], a4[x], a5[x - 1], a6[x + 1], a7[x - 1], a8[x + 1], op, om)
            cols = 1
        else:
            cols = nx - 1
        for x in range(cols):
            xm = max(x - 1, 0)
            f1, f2, f3, f4 = a1[xm], a2[x + 1], a3[x], a4[x]
            f5, f6, f7, f8 = a5[xm], a6[x + 1], a7[xm], a8[x + 1]
            if x == 0:
                f1 = A[2, y, 0] + F(2 / 3) * uin[y]
                f5 = A[6, y, 0] + F(1 / 12) * (uin[y] + uin[ym])
                f7 = A[8, y, 0] + F(1 / 12) * (uin[y] + uin[yp])
            if lo:
                f3, f5, f8 = A[4, y, x], A[6, y, x], A[7, y, x]
            if hi:
                f4, f6, f7 = A[3, y, x], A[5, y, x], A[8, y, x]
            b0[x], b1[x], b2[x], b3[x], b4[x], b5[x], b6[x], b7[x], b8[x] = _collide(
                a0[x], f1, f2, f3, f4, f5, f6, f7, f8, op, om)


@njit(fastmath=True)
def _links(A, B, idx, q, op, om):
    _, ny, nx = A.shape
    fx = fy = 0.0
    f = np.empty(9, F)
    for t in range(len(idx)):
        y, x = idx[t] // nx, idx[t] % nx
        f[0] = A[0, y, x]
        for i in range(1, 9):
            o, qi = _OPP[i], q[t, i]
            if qi < 0:
                f[o] = A[o, y + _CY[i], x + _CX[i]]
                continue
            fi = A[i, y, x]
            if qi < 0.5:
                v = F(2) * qi * fi + (F(1) - F(2) * qi) * A[i, y - _CY[i], x - _CX[i]]
            else:
                h = F(0.5) / qi
                v = h * fi + (F(1) - h) * A[o, y, x]
            f[o] = v
            fx += _CX[i] * (fi + v)
            fy += _CY[i] * (fi + v)
        g = _collide(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], op, om)
        for i in range(9):
            B[i, y, x] = g[i]
    return fx, fy


@njit(fastmath=True)
def _outlet(B):
    _, ny, nx = B.shape
    for y in range(ny):
        f = B[:, y, nx - 2].copy()
        dr = f.sum()
        ux, uy = f[1] - f[2] + f[5] - f[6] + f[7] - f[8], f[3] - f[4] + f[5] - f[6] - f[7] + f[8]
        d = f[5] + f[6] + f[7] + f[8]
        pxx = f[1] + f[2] + d - dr / F(3) - ux * ux
        pyy = f[3] + f[4] + d - dr / F(3) - uy * uy
        pxy = f[5] + f[6] - f[7] - f[8] - ux * uy
        for i in range(9):
            cx, cy = F(_CX[i]), F(_CY[i])
            cu = F(3) * (cx * ux + cy * uy)
            B[i, y, nx - 1] = _W[i] * (cu + F(0.5) * cu * cu - F(1.5) * (ux * ux + uy * uy) + F(4.5) * (
                (cx * cx - F(1 / 3)) * pxx + (cy * cy - F(1 / 3)) * pyy + F(2) * cx * cy * pxy))


@njit(fastmath=True)
def _steps(A, B, n, idx, q, op, om, wall, uin):
    out = np.empty((n, 2))
    for s in range(n):
        _bulk(A, B, op, om, wall, uin)
        out[s] = _links(A, B, idx, q, op, om)
        _outlet(B)
        A, B = B, A
    return out


class CpuSim:
    def __init__(self, nx, ny, nu, lk: Links, uin, *, wall_y, u, v, rho=None, threads=6, magic=3 / 16):
        set_num_threads(threads)
        fl = ~lk.solid
        u, v = (np.where(fl, a, 0) for a in (u, v))
        r = np.zeros((ny, nx)) if rho is None else np.where(fl, rho, 0)
        self.A = np.empty((9, ny, nx), F)
        for i in range(9):
            cu = 3 * (CX[i] * u + CY[i] * v)
            self.A[i] = W[i] * (r + cu + 0.5 * cu * cu - 1.5 * (u * u + v * v))
        self.B = self.A.copy()
        tau = 3 * nu + 0.5
        self.args = (lk.idx.astype(np.int64), lk.q.astype(F), F(1 / tau), F(1 / (0.5 + magic / (tau - 0.5))), bool(wall_y),
                     np.asarray(uin, F))
        self.solid = lk.solid

    def advance(self, n):
        assert n % 2 == 0
        return _steps(self.A, self.B, n, *self.args)

    def fields(self):
        f = self.A
        return f.sum(axis=0), f[1] - f[2] + f[5] - f[6] + f[7] - f[8], f[3] - f[4] + f[5] - f[6] - f[7] + f[8]
