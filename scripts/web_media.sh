#!/bin/sh
# 輸出網站的 6 支影片與 2 張封面。用法：sh scripts/web_media.sh <worktree> <ffmpeg>
set -e
for r in 30 100 150; do timeout 100 node --no-warnings scripts/web_video.mjs "$1" "$2" "$1/public/wind-tunnel" $r & done; wait
for t in light dark; do "$2" -y -loglevel error -i "$1/public/wind-tunnel/re100-$t.mp4" -frames:v 1 "results/web/p-$t.png"; done
python3 -c "
import sys
from PIL import Image
for t in ('light','dark'):
    im=Image.open(f'results/web/p-{t}.png').convert('RGB'); print(t, '%02x%02x%02x'%im.getpixel((5,5)))
    im.save(sys.argv[1]+f'/public/wind-tunnel/poster-{t}.webp',quality=82,method=6)" "$1"
