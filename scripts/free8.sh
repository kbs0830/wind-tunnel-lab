#!/bin/sh
# 可用記憶體 >8 GB 才執行後面的指令，不夠就不跑（總機規定）
f=$(powershell.exe -NoProfile -c "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d '\r')
echo "可用 $f GB" >&2
awk "BEGIN{exit !($f>8)}" || { echo "不到 8 GB，沒跑" >&2; exit 75; }
exec "$@"
