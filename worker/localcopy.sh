#!/bin/bash
# 사용법: localcopy.sh 상대경로... (/runpod-volume/models/X -> /comfyui/models/X 를 8갈래로 동시에 복사, 크기가 맞을 때만 완성)
S=/runpod-volume/models; D=/comfyui/models; ok=1
for r in "$@"; do
  f=$S/$r; o=$D/$r; mkdir -p "$(dirname "$o")"
  [ -f "$o" ] && [ "$(stat -c %s "$o")" = "$(stat -c %s "$f")" ] && continue
  s=$(stat -c %s "$f"); n=8; c=$(( (s / n / 16777216) + 1 ))
  truncate -s "$s" "$o.part"
  for i in $(seq 0 $((n-1))); do dd if="$f" of="$o.part" bs=16M skip=$((i*c)) seek=$((i*c)) count=$c conv=notrunc status=none & done
done
for p in $(jobs -p); do wait $p || ok=0; done
for r in "$@"; do o=$D/$r; [ -f "$o.part" ] || continue
  if [ $ok = 1 ] && [ "$(stat -c %s "$o.part")" = "$(stat -c %s "$S/$r")" ]; then mv "$o.part" "$o"; else rm -f "$o.part"; ok=0; fi
done
[ $ok = 1 ] && echo COPY_DONE || { echo COPY_FAIL; exit 1; }
