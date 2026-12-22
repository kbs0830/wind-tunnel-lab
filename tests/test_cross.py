"""GPU 版與另外寫的 CPU 版要算出一樣的東西；資源保護要有作用。"""
import numpy as np
import pytest

from wtl import guard
from wtl.cpu import CpuSim
from wtl.geometry import build_links, circle, polygon
from wtl.gpu import Sim


@pytest.mark.parametrize("wall", [True, False])
def test_gpu_matches_cpu(wall):
    d, nx, ny, nu, um = 20, 200, 82, 0.01, 0.05
    lk = build_links(nx, ny, [circle(50.3, 41.7, d / 2)])
    y = np.arange(ny) + 0.5
    uin = 6 * um * y * (ny - y) / ny**2 if wall else np.full(ny, um)
    u = np.tile(uin[:, None], (1, nx))
    v = np.random.default_rng(0).normal(0, 0.002, (ny, nx))
    g = Sim(nx, ny, nu, lk=lk, wall_y=wall, open_x=True, uin=uin, u=u, v=v, block=100)
    c = CpuSim(nx, ny, nu, lk, uin, wall_y=wall, u=u, v=v)
    for _ in range(5):
        fg, fc = g.advance(), c.advance(100)
    assert np.abs(fg[:, :2] - fc).max() < 2e-3 * np.abs(fc).max()
    for a, b in zip(g.fields(), c.fields()):
        assert np.abs(a - b)[~lk.solid].max() < 2e-5


def test_symmetric_body_has_no_lift():
    d, n = 20, 121
    lk = build_links(161, n, [circle(50, 60, d / 2)])
    s = Sim(161, n, 0.05, lk=lk, open_x=True, uin=np.full(n, 0.05), block=500)
    for _ in range(6):
        f = s.advance()
    assert abs(f[-1, 1]) < 1e-3 * abs(f[-1, 0]) and f[-1, 0] > 0


def test_wall_distance():
    lk = build_links(60, 60, [circle(30.2, 29.6, 10)])
    hit = lk.q > 0
    assert np.allclose(np.hypot(lk.wx - 30.2, lk.wy - 29.6)[hit & (lk.q != 0.5)], 10, atol=1e-6)
    p = polygon([(10, 10), (30, 10), (30, 20), (10, 20)])
    assert np.isclose(p(20.0, 15.0), -5) and np.isclose(p(40.0, 15.0), 10) and np.isclose(p(33.0, 24.0), 5)


def test_too_hot_stops(monkeypatch):
    monkeypatch.setattr(guard, "gpu_status", lambda: {"temp_c": 81.0, "vram_mb": 1, "util": 1})
    g = guard.GpuGuard()
    g.last -= 10
    with pytest.raises(guard.TooHot):
        g.tick()
