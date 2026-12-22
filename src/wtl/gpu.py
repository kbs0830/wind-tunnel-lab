"""D2Q9 格子波茲曼（TRT）核心，NVIDIA Warp 版。float32，存 f - w 以減少捨入誤差。

每步：bulk（拉取＋碰撞）→ links（貼物體的格子，Bouzidi 內插反彈＋量力）→ outlet（出口）；入口在 bulk 裡。
"""
import os
from pathlib import Path

import numpy as np
import warp as wp

from .geometry import CX, CY, OPP, W, Links

wp.config.quiet = True
wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", str(Path(__file__).resolve().parents[2] / ".warp-cache"))

vec9 = wp.types.vector(length=9, dtype=wp.float32)
ivec9 = wp.types.vector(length=9, dtype=wp.int32)
W9 = wp.constant(vec9(*[float(v) for v in W]))
CX9 = wp.constant(ivec9(*[int(v) for v in CX]))
CY9 = wp.constant(ivec9(*[int(v) for v in CY]))
OPP9 = wp.constant(ivec9(*[int(v) for v in OPP]))


@wp.struct
class Params:
    nx: wp.int32
    ny: wp.int32
    wall_y: wp.int32  # 1＝上下是牆（半格反彈），0＝上下週期
    tau: wp.float32   # 對稱部分鬆弛時間
    magic: wp.float32
    gx: wp.float32
    cs2: wp.float32   # Smagorinsky 常數平方；0＝關
    open_x: wp.int32  # 1＝左邊進風、右邊出風
    comp: wp.float32  # 0＝He–Luo 不可壓平衡式（預設）；1＝一般弱可壓版（留著做對照）


@wp.func
def pair(a: wp.float32, b: wp.float32, ep: wp.float32, em: wp.float32, op: wp.float32, om: wp.float32,
         sp: wp.float32, sm: wp.float32) -> wp.vec2:
    dp = op * (0.5 * (a + b) - ep) - sp
    dm = om * (0.5 * (a - b) - em) - sm
    return wp.vec2(a - dp - dm, b - dp + dm)


@wp.func
def collide(f: vec9, p: Params) -> vec9:
    dr = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8]
    r = 1.0 + p.comp * dr
    ux = (f[1] - f[2] + f[5] - f[6] + f[7] - f[8] + 0.5 * p.gx) / r
    uy = (f[3] - f[4] + f[5] - f[6] - f[7] + f[8]) / r
    uu = 1.5 * (ux * ux + uy * uy)
    tau = p.tau
    if p.cs2 > 0.0:
        d = f[5] + f[6] + f[7] + f[8]
        pxx = f[1] + f[2] + d - dr / 3.0 - r * ux * ux
        pyy = f[3] + f[4] + d - dr / 3.0 - r * uy * uy
        pxy = f[5] + f[6] - f[7] - f[8] - r * ux * uy
        pn = wp.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy)
        tau = 0.5 * (tau + wp.sqrt(tau * tau + 25.455844 * p.cs2 * pn / r))
    op = 1.0 / tau
    om = 1.0 / (0.5 + p.magic / (tau - 0.5))
    g = p.gx
    kp = 1.0 - 0.5 * op
    km = 1.0 - 0.5 * om
    w1 = wp.float32(1.0 / 9.0)
    w5 = wp.float32(1.0 / 36.0)
    s = ux + uy
    d2 = ux - uy
    x = pair(f[1], f[2], w1 * (dr + r * (4.5 * ux * ux - uu)), w1 * r * 3.0 * ux, op, om,
             kp * w1 * 6.0 * ux * g, km * w1 * 3.0 * g)
    y = pair(f[3], f[4], w1 * (dr + r * (4.5 * uy * uy - uu)), w1 * r * 3.0 * uy, op, om,
             -kp * w1 * 3.0 * ux * g, 0.0)
    a = pair(f[5], f[6], w5 * (dr + r * (4.5 * s * s - uu)), w5 * r * 3.0 * s, op, om,
             kp * w5 * (9.0 * s - 3.0 * ux) * g, km * w5 * 3.0 * g)
    b = pair(f[7], f[8], w5 * (dr + r * (4.5 * d2 * d2 - uu)), w5 * r * 3.0 * d2, op, om,
             kp * w5 * (9.0 * d2 - 3.0 * ux) * g, km * w5 * 3.0 * g)
    f0 = f[0] - op * (f[0] - (4.0 / 9.0) * (dr - r * uu)) - kp * (4.0 / 3.0) * ux * g
    return vec9(f0, x[0], x[1], y[0], y[1], a[0], a[1], b[0], b[1])


@wp.kernel(enable_backward=False)
def bulk(A: wp.array(dtype=wp.float32), B: wp.array(dtype=wp.float32), skip: wp.array(dtype=wp.uint8), p: Params,
         uin: wp.array(dtype=wp.float32)):
    k = wp.tid()
    if skip[k] != wp.uint8(0):
        return
    nx = p.nx
    n = nx * p.ny
    y = k // nx
    x = k - y * nx
    xm = wp.where(x == 0, nx - 1, x - 1)
    xp = wp.where(x == nx - 1, 0, x + 1)
    ym = wp.where(y == 0, p.ny - 1, y - 1) * nx
    yp = wp.where(y == p.ny - 1, 0, y + 1) * nx
    y0 = y * nx
    f = vec9(A[k], A[n + y0 + xm], A[2 * n + y0 + xp], A[3 * n + ym + x], A[4 * n + yp + x],
             A[5 * n + ym + xm], A[6 * n + yp + xp], A[7 * n + yp + xm], A[8 * n + ym + xp])
    if p.open_x == 1 and x == 0:
        # 入口＝會吹風的牆（速度反彈），牆面在 x=-0.5；6·w·u，斜向取兩格中間的風速
        ua = uin[y]
        f[1] = A[2 * n + k] + (2.0 / 3.0) * ua
        f[5] = A[6 * n + k] + (1.0 / 12.0) * (ua + uin[ym // nx])
        f[7] = A[8 * n + k] + (1.0 / 12.0) * (ua + uin[yp // nx])
    if p.wall_y == 1:
        if y == 0:
            f[3] = A[4 * n + k]
            f[5] = A[6 * n + k]
            f[8] = A[7 * n + k]
        if y == p.ny - 1:
            f[4] = A[3 * n + k]
            f[6] = A[5 * n + k]
            f[7] = A[8 * n + k]
    f = collide(f, p)
    for i in range(9):
        B[i * n + k] = f[i]


@wp.kernel(enable_backward=False)
def links(A: wp.array(dtype=wp.float32), B: wp.array(dtype=wp.float32), p: Params, idx: wp.array(dtype=wp.int32),
          q: wp.array2d(dtype=wp.float32), body: wp.array2d(dtype=wp.int32), uw: wp.array2d(dtype=wp.float32),
          rx: wp.array2d(dtype=wp.float32), ry: wp.array2d(dtype=wp.float32),
          out: wp.array(dtype=wp.vec3), step: wp.int32):
    t = wp.tid()
    k = idx[t]
    nx = p.nx
    n = nx * p.ny
    f = vec9()
    f[0] = A[k]
    tot = wp.vec3(0.0, 0.0, 0.0)
    for i in range(1, 9):
        o = OPP9[i]
        qi = q[t, i]
        back = k - CX9[i] - CY9[i] * nx
        if qi < 0.0:
            # 方向 i 沒牆：對面方向 o 的粒子從 k + c_i 正常流過來
            f[o] = A[o * n + k + CX9[i] + CY9[i] * nx]
        else:
            fi = A[i * n + k]
            m = 6.0 * W9[i] * uw[t, i]
            v = wp.float32(0.0)
            if qi < 0.5:
                v = 2.0 * qi * fi + (1.0 - 2.0 * qi) * A[i * n + back] - m
            else:
                h = 0.5 / qi
                v = h * fi + (1.0 - h) * A[o * n + k] - h * m
            f[o] = v
            if body[t, i] == 1:
                e = fi + v
                fx = float(CX9[i]) * e
                fy = float(CY9[i]) * e
                tot += wp.vec3(fx, fy, rx[t, i] * fy - ry[t, i] * fx)
    f = collide(f, p)
    for i in range(9):
        B[i * n + k] = f[i]
    wp.atomic_add(out, step, tot)


@wp.func
def feq(i: wp.int32, dr: wp.float32, r: wp.float32, ux: wp.float32, uy: wp.float32) -> wp.float32:
    cu = 3.0 * (float(CX9[i]) * ux + float(CY9[i]) * uy)
    return W9[i] * (dr + r * (cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy)))


@wp.kernel(enable_backward=False)
def outlet(B: wp.array(dtype=wp.float32), p: Params):
    """出口：壓力固定、速度照抄左邊一格；非平衡部分只留二階應力（正則化），粗格子才不會炸。"""
    y = wp.tid()
    n = p.nx * p.ny
    b = y * p.nx + p.nx - 1
    k = b - 1
    f = vec9()
    for i in range(9):
        f[i] = B[i * n + k]
    dr = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8]
    r = 1.0 + p.comp * dr
    ux = (f[1] - f[2] + f[5] - f[6] + f[7] - f[8]) / r
    uy = (f[3] - f[4] + f[5] - f[6] - f[7] + f[8]) / r
    d = f[5] + f[6] + f[7] + f[8]
    pxx = f[1] + f[2] + d - dr / 3.0 - r * ux * ux
    pyy = f[3] + f[4] + d - dr / 3.0 - r * uy * uy
    pxy = f[5] + f[6] - f[7] - f[8] - r * ux * uy
    for i in range(9):
        cx = float(CX9[i])
        cy = float(CY9[i])
        neq = 4.5 * W9[i] * ((cx * cx - 1.0 / 3.0) * pxx + (cy * cy - 1.0 / 3.0) * pyy + 2.0 * cx * cy * pxy)
        B[i * n + b] = feq(i, 0.0, 1.0, ux, uy) + neq


@wp.kernel(enable_backward=False)
def init_eq(A: wp.array(dtype=wp.float32), n: wp.int32, comp: wp.float32, r: wp.array(dtype=wp.float32), u: wp.array(dtype=wp.float32),
            v: wp.array(dtype=wp.float32)):
    k = wp.tid()
    for i in range(9):
        A[i * n + k] = feq(i, r[k], 1.0 + comp * r[k], u[k], v[k])


@wp.kernel(enable_backward=False)
def macro(A: wp.array(dtype=wp.float32), p: Params, r: wp.array(dtype=wp.float32), u: wp.array(dtype=wp.float32),
          v: wp.array(dtype=wp.float32)):
    k = wp.tid()
    n = p.nx * p.ny
    f = vec9()
    for i in range(9):
        f[i] = A[i * n + k]
    dr = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8]
    r[k] = dr
    u[k] = (f[1] - f[2] + f[5] - f[6] + f[7] - f[8] - 0.5 * p.gx) / (1.0 + p.comp * dr)
    v[k] = (f[3] - f[4] + f[5] - f[6] - f[7] + f[8]) / (1.0 + p.comp * dr)


class Sim:
    """open_x=True：左邊進風、右邊出風；False：左右週期。"""

    def __init__(self, nx, ny, nu, *, lk: Links | None = None, wall_y=False, open_x=False, uin=None, gx=0.0,
                 cs=0.0, magic=3 / 16, comp=False, uwall=None, center=(0.0, 0.0), rho=None, u=None, v=None,
                 device="cuda:0", block=100):
        assert block % 2 == 0
        self.nx, self.ny, self.n, self.device, self.block, self.open_x = nx, ny, nx * ny, device, block, open_x
        p = Params()
        p.nx, p.ny, p.wall_y = nx, ny, int(wall_y)
        p.tau, p.magic, p.gx, p.cs2, p.comp = 3 * nu + 0.5, magic, gx, cs * cs, float(comp)
        p.open_x = int(open_x)
        self.p = p
        arr = lambda a, t=wp.float32: wp.array(np.ascontiguousarray(a), dtype=t, device=device)
        self.A = wp.zeros(9 * self.n, dtype=wp.float32, device=device)
        self.B = wp.zeros(9 * self.n, dtype=wp.float32, device=device)
        skip = np.zeros((ny, nx), np.uint8)
        self.nb = 0
        self.solid = np.zeros((ny, nx), bool)
        if lk is not None:
            self.solid = lk.solid
            skip[lk.solid] = 1
            skip.reshape(-1)[lk.idx] = 1
            self.nb = len(lk.idx)
            rx, ry = lk.wx - center[0], lk.wy - center[1]
            cw = np.zeros_like(lk.q) if uwall is None else sum(
                c * uu for c, uu in zip((CX[None], CY[None]), uwall(lk.wx, lk.wy)))
            self.l_args = [arr(lk.idx, wp.int32), arr(lk.q), arr(lk.body, wp.int32), arr(cw * (lk.q >= 0)), arr(rx), arr(ry)]
        if open_x:
            assert not skip[:, [0, 1, -2, -1]].any()
            skip[:, -1] = 1
        self.skip = arr(skip.reshape(-1), wp.uint8)
        uin = np.zeros(ny) if uin is None else np.asarray(uin, float)
        self.uin = arr(uin)
        self.frc = wp.zeros(block, dtype=wp.vec3, device=device)
        self.mac = [wp.zeros(self.n, dtype=wp.float32, device=device) for _ in range(3)]
        z = np.zeros((ny, nx))
        u = (np.tile(uin[:, None], (1, nx)) if open_x else z) if u is None else u
        f0 = [np.where(self.solid, 0, a).reshape(-1) for a in (z if rho is None else rho, u, z if v is None else v)]
        wp.launch(init_eq, self.n, [self.A, self.n, p.comp] + [arr(a) for a in f0], device=device)
        wp.copy(self.B, self.A)
        self.t = 0
        self.graph = None
        if wp.get_device(device).is_cuda:
            wp.load_module(device=device)
            with wp.ScopedCapture(device=device) as cap:
                self._block()
            self.graph = cap.graph

    def _block(self):
        self.frc.zero_()
        a, b = self.A, self.B
        for s in range(self.block):
            wp.launch(bulk, self.n, [a, b, self.skip, self.p, self.uin], device=self.device)
            if self.nb:
                i, q, bd, cw, rx, ry = self.l_args
                wp.launch(links, self.nb, [a, b, self.p, i, q, bd, cw, rx, ry, self.frc, s], device=self.device)
            if self.open_x:
                wp.launch(outlet, self.ny, [b, self.p], device=self.device)
            a, b = b, a

    def advance(self) -> np.ndarray:
        """跑一個區塊（block 步），回傳每步的 (Fx, Fy, 扭矩)。"""
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self._block()
        self.t += self.block
        return self.frc.numpy()

    def sync(self):
        wp.synchronize_device(self.device)

    def fields(self):
        """密度差、ux、uy，形狀 (ny, nx)。"""
        wp.launch(macro, self.n, [self.A, self.p] + self.mac, device=self.device)
        return [a.numpy().reshape(self.ny, self.nx) for a in self.mac]
