"""把 results/web 的截圖拼成一張總覽"""
from PIL import Image, ImageDraw
import glob
fs = [f for f in sorted(glob.glob("results/web/*.png")) if "sheet" not in f]
W, H = 480, 270
im = Image.new("RGB", (W * 3, (H + 16) * ((len(fs) + 2) // 3)), "white")
d = ImageDraw.Draw(im)
for i, f in enumerate(fs):
    x, y = i % 3 * W, i // 3 * (H + 16)
    im.paste(Image.open(f).convert("RGB").resize((W, H)), (x, y + 16))
    d.text((x + 4, y + 2), f[12:], fill="black")
im.save("results/web/sheet.png")
