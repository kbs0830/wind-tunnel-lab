"""有精確解的檢查（docs/criteria.md 的 A 組）。"""
import numpy as np

from .geometry import build_links, circle
from .gpu import Sim


def poiseuille(h=32, nu=0.1, umax=0.05):
    """A1：上下平板、固定推力，穩定後應是拋物線。"""
    g = 8 * nu * umax / h**2
    s = Sim(4, h, nu, wall_y=True, gx=g, block=500)
    for _ in range(int(6 * h * h / nu / 9.87 * 1.5) // 500 + 1):
        s.advance()
    y = np.arange(h) + 0.5
    ex = 4 * umax * y * (h - y) / h**2
    u = s.fields()[1].mean(axis=1)
    return float(np.linalg.norm(u - ex) / np.linalg.norm(ex))


def taylor_green(n, nu=0.02, u32=0.04):
    """A2：週期方盒裡的漩渦，靠黏性衰減到一半，比對解析解。速度隨格子加密縮小（Ma 誤差一起收斂）。"""
    u0 = u32 * 32 / n
    k = 2 * np.pi / n
    y, x = np.mgrid[0:n, 0:n] * k

    def sol(t):
        a = u0 * np.exp(-2 * nu * k * k * t)
        return -a * np.cos(x) * np.sin(y), a * np.sin(x) * np.cos(y), -0.75 * a * a * (np.cos(2 * x) + np.cos(2 * y))

    u, v, r = sol(0)
    s = Sim(n, n, nu, u=u, v=v, rho=r, block=100)
    for _ in range(round(np.log(2) / (2 * nu * k * k) / 100)):
        s.advance()
    eu, ev, _ = sol(s.t)
    _, uu, vv = s.fields()
    return float(np.sqrt(((uu - eu) ** 2 + (vv - ev) ** 2).sum() / (eu**2 + ev**2).sum()))


def couette(r1, nu=0.1, u10=0.08):
    """A3：內圓柱轉、外圓筒不動（外徑＝2 倍內徑）。考曲面邊界與扭矩。"""
    r2 = 2 * r1
    n = 2 * r2 + 9
    c = (n - 1) / 2 + 0.23  # 故意不對齊格子
    uw = u10 * 10 / r1
    om = uw / r1
    outer = circle(c, c, r2)
    lk = build_links(n, n, [circle(c, c, r1), lambda x, y: -outer(x, y)], measured=0)

    def wall(wx, wy):
        inner = np.hypot(wx - c, wy - c) < 1.5 * r1
        return -om * (wy - c) * inner, om * (wx - c) * inner

    s = Sim(n, n, nu, lk=lk, uwall=wall, center=(c, c), block=200)
    for _ in range(int(1.5 * (r2 - r1) ** 2 / nu) // 200 + 1):
        frc = s.advance()
    r, u, v = s.fields()
    y, x = np.mgrid[0:n, 0:n] - c
    rr = np.hypot(x, y)
    fl = ~s.solid
    a, b = -om * r1**2 / (r2**2 - r1**2), om * r1**2 * r2**2 / (r2**2 - r1**2)
    ut = a * rr + b / rr
    ex, ey = -ut * y / rr, ut * x / rr
    err = np.sqrt(((u - ex) ** 2 + (v - ey) ** 2)[fl].sum() / (ut**2)[fl].sum())
    tq = -4 * np.pi * nu * b * (1 + r[fl].mean())
    return float(err), float(abs(frc[:, 2].mean() / tq - 1))


def order(errs, ratio=2.0):
    return [float(np.log(a / b) / np.log(ratio)) for a, b in zip(errs, errs[1:])]
