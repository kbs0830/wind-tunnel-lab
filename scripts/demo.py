"""展示影片（示意，不是驗證數據）。用法：python scripts/demo.py cylinder|airfoil|train"""
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys as _s

_s.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wtl.geometry import build_links, circle, polygon
from wtl.gpu import Sim
from wtl.guard import GpuGuard, low_priority

NX, NY, FPS = 1280, 720, 30


def lut():
    """深色底的雙向色階：藍（順時針）← 近黑 → 橘（逆時針）。"""
    pos = [0, 0.18, 0.5, 0.82, 1]
    col = np.array([[190, 225, 255], [40, 120, 214], [14, 16, 20], [222, 110, 38], [255, 226, 180]], float)
    x = np.linspace(0, 1, 1024)
    return np.stack([np.interp(x, pos, col[:, c]) for c in range(3)], 1)


def naca4(chord, m, p, t, aoa, x0, y0, n=160):
    b = np.linspace(0, np.pi, n)
    x = (1 - np.cos(b)) / 2
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2)) if m else 0 * x
    dy = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x)) if m else 0 * x
    th = np.arctan(dy)
    up = np.stack([x - yt * np.sin(th), yc + yt * np.cos(th)], 1)
    lo = np.stack([x + yt * np.sin(th), yc - yt * np.cos(th)], 1)
    pts = np.concatenate([up, lo[-2:0:-1]]) * chord
    a = -np.radians(aoa)
    return pts @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [x0, y0]


def train(x0, y0, length, h):
    """自己畫的長鼻子高速列車側面（不是任何真實車型）。"""
    nose = np.array([[0.0, 0.16], [0.06, 0.27], [0.25, 0.38], [0.6, 0.50], [1.1, 0.66], [1.6, 0.82], [2.1, 0.94], [2.6, 1.0]])
    k = np.linspace(0, 1, len(nose))
    kk = np.linspace(0, 1, 40)
    top = np.stack([np.interp(kk, k, nose[:, 0]), np.interp(kk, k, nose[:, 1])], 1)
    low = np.array([[0.02, 0.08], [0.12, 0.0]])
    left = np.concatenate([low[::-1], top]) * h
    right = left[::-1] * [-1, 1] + [length, 0]
    return np.concatenate([left, right]) + [x0, y0]


CASES = {
    "cylinder": dict(title="圓柱後面的漩渦", sub="Re = 100", um=0.05, size=48, re=100, body=circle(290.3, 360.2, 24),
                     warm=90, secs=14, block=100, scale=3.0, cs=0.0),
    "airfoil": dict(title="機翼（NACA 4412，仰角 14°）", sub="Re = 5,000（真飛機是幾百萬以上）", um=0.06, size=360, re=5000,
                    body=polygon(naca4(360, 0.04, 0.4, 0.12, 14, 250, 400)), warm=8, secs=14, block=60, scale=26.0, cs=0.1),
    "train": dict(title="高速列車外形（自己畫的形狀）", sub="Re = 1,000（以車高算；真車約一千萬以上）。上下是風洞的牆", um=0.05, size=130, re=1000,
                  body=polygon(train(170, 14, 880, 130)), warm=25, secs=14, block=60, scale=10.0, cs=0.16, wall=True),
}


def main(name):
    low_priority()
    c = CASES[name]
    nu = c["um"] * c["size"] / c["re"]
    uin = np.full(NY, c["um"])
    yy, xx = np.mgrid[0:NY, 0:NX]
    v = 0.1 * c["um"] * np.exp(-(((xx - 450) / 60) ** 2) - ((yy - 360) / 60) ** 2)
    s = Sim(NX, NY, nu, lk=build_links(NX, NY, [c["body"]]), open_x=True, wall_y=c.get("wall", False), uin=uin,
            # 低黏性時 Λ=3/16 會讓入口長出橫條紋雜訊；展示改成反對稱部分一步鬆弛（驗證題不受影響，仍用 3/16）
            magic=0.5 * 3 * nu if c["cs"] else 3 / 16, u=np.zeros((NY, NX)), v=v, cs=c["cs"], block=c["block"])
    g = GpuGuard()
    n = int(c["warm"] * c["size"] / c["um"] / c["block"])
    ramp = n // 4
    for i in range(n):
        if i <= ramp:
            s.uin.assign((uin * 0.5 * (1 - np.cos(np.pi * i / ramp))).astype("f4"))
        if not np.isfinite(s.advance()).all():
            raise FloatingPointError(f"發散，第 {s.t} 步")
        g.tick()
    cover = np.clip(0.5 - c["body"](xx, yy), 0, 1)[::-1, :, None]
    table = lut()
    big, small = (ImageFont.truetype(f"C:/Windows/Fonts/{f}", z) for f, z in (("msjhbd.ttc", 30), ("msjh.ttc", 19)))
    label = Image.new("L", (NX, NY))
    d = ImageDraw.Draw(label)
    d.text((36, 28), c["title"], font=big, fill=240)
    d.text((36, 72), c["sub"], font=small, fill=170)
    d.text((36, 102 if c.get("wall") else NY - 46), "示意，不能當工程依據　·　藍：順時針轉　橘：逆時針轉", font=small, fill=170)
    alpha = np.asarray(label, float)[..., None] / 255
    out = ROOT / "media" / f"{name}.mp4"
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{NX}x{NY}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                           "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    frames = c["secs"] * FPS
    for i in range(frames):
        s.advance()
        g.tick()
        _, u, w = s.fields()
        if not np.isfinite(u).all():
            raise FloatingPointError(f"發散，第 {s.t} 步")
        u, w = np.where(s.solid, 0, u), np.where(s.solid, 0, w)
        om = (np.gradient(w, axis=1) - np.gradient(u, axis=0)) * c["size"] / c["um"] / c["scale"]
        img = table[((np.tanh(om) * 0.5 + 0.5) * 1023).astype(int)][::-1]
        img = img * (1 - cover) + np.array([150, 156, 166]) * cover
        img = (img * (1 - alpha) + 255 * alpha).clip(0, 255).astype(np.uint8)
        ff.stdin.write(img.tobytes())
        if i == frames - 1:
            Image.fromarray(img).save(ROOT / "media" / f"{name}.png")
    ff.stdin.close()
    assert ff.wait() == 0 and np.isfinite(om).all()
    print(name, "tau", round(3 * nu + 0.5, 4), "steps", s.t, out.stat().st_size // 1024, "KB", g.report())


for a in sys.argv[1:]:
    main(a)
