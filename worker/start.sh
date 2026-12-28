#!/bin/bash
# Dominion Object 서버리스 워커 시작 (이미지 runpod/worker-comfyui:5.10.0-base, 네트워크 볼륨 dobj-fast(CA-MTL-1)가 /runpod-volume 에 붙음)
V=/runpod-volume/dobj; M=/runpod-volume/models
export LD_PRELOAD="$(ldconfig -p | grep -Po 'libtcmalloc.so.\d' | head -n 1)"
# 빠른 볼륨(NFS, 초당 2~4GB)에서 모델을 바로 읽는다. ComfyUI 가 켜지는 동안 8갈래로 미리 읽어 메모리에 올려 둔다
pre(){ s=$(stat -c %s "$1"); c=$(( s / 8 / 16777216 + 1 )); for i in 0 1 2 3 4 5 6 7; do dd if="$1" of=/dev/null bs=16M skip=$((i*c)) count=$c status=none & done; wait; }
( for r in $(cat $V/models.txt); do pre "$M/$r"; done; echo PREFETCH_DONE ) > /tmp/prefetch.log 2>&1 &
touch /tmp/dobj_ready
# 새 ComfyUI(TRELLIS.2 노드가 있는 판)와 바뀐 파이썬 패키지를 덮어쓴다. 같은 판이 이미 풀려 있으면(FlashBoot) 건너뜀
if [ "$(cat /comfyui/.dobj_v 2>/dev/null)" != "$(cat $V/version)" ]; then
  tar -xf $V/comfy.tar -C / & a=$!
  tar -xf $V/py.tar -C / & b=$!
  wait $a $b && cp $V/version /comfyui/.dobj_v
fi
cd /comfyui && python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --extra-model-paths-config $V/extra_model_paths.yaml > /tmp/comfy.log 2>&1 &
exec python -u $V/handler.py
