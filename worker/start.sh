#!/bin/bash
# Dominion Object 서버리스 워커 시작 (이미지 runpod/worker-comfyui:5.10.0-base 위에서, 볼륨 /runpod-volume/dobj 사용)
V=/runpod-volume/dobj
export LD_PRELOAD="$(ldconfig -p | grep -Po 'libtcmalloc.so.\d' | head -n 1)"
# 모델을 볼륨에서 로컬 디스크로 8갈래 동시 복사 (볼륨에서 바로 읽으면 몇 분 걸림). 이미 있으면 건너뜀
( bash $V/localcopy.sh $(cat $V/models.txt) > /tmp/copy.log 2>&1 && touch /tmp/dobj_ready ) &
# 새 ComfyUI(TRELLIS.2 노드가 있는 판)와 바뀐 파이썬 패키지를 덮어쓴다. 같은 판이 이미 풀려 있으면(FlashBoot) 건너뜀
if [ "$(cat /comfyui/.dobj_v 2>/dev/null)" != "$(cat $V/version)" ]; then
  tar -xf $V/comfy.tar -C / & a=$!
  tar -xf $V/py.tar -C / & b=$!
  wait $a $b && cp $V/version /comfyui/.dobj_v
fi
cd /comfyui && python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --extra-model-paths-config $V/extra_model_paths.yaml > /tmp/comfy.log 2>&1 &
exec python -u $V/handler.py
