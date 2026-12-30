#!/bin/bash
# Dominion Object 서버리스 워커 시작 (이미지 runpod/worker-comfyui:5.10.0-base, 네트워크 볼륨 dobj-fast(CA-MTL-1)가 /runpod-volume 에 붙음)
V=/runpod-volume/dobj; M=/runpod-volume/models; SP=/opt/venv/lib/python3.12/site-packages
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
# 드라이버가 CUDA 13 을 받으면(580 이상) torch 2.11+cu130 으로 바꾼다: 모양 정리·굽기가 GPU 로 돌아 2~3배 빨라짐.
# 못 받거나 풀기에 실패하면 원래 torch(cu128) 그대로 돈다
D=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)
if [ "${D:-0}" -ge 580 ] && [ -f $V/cu130.tar.zst ]; then
  if [ "$(cat $SP/.cu130_v 2>/dev/null)" != "$(cat $V/cu130.v)" ]; then
    set -o pipefail
    rm -rf /opt/c130 && mkdir -p /opt/c130 && $V/bin/zstd -dcq $V/cu130.tar.zst | tar -x -C /opt/c130 && {
      rm -rf $SP/torch-*.dist-info $SP/torchvision-*.dist-info $SP/torchaudio-*.dist-info $SP/triton-*.dist-info
      for t in $(cat $V/cu130.top); do rm -rf "$SP/$t"; mkdir -p "$(dirname "$SP/$t")"; mv "/opt/c130/$t" "$SP/$t"; done
      cp $V/cu130.v $SP/.cu130_v; } > /tmp/cu130.log 2>&1
    set +o pipefail; rm -rf /opt/c130
  fi
  [ "$(cat $SP/.cu130_v 2>/dev/null)" = "$(cat $V/cu130.v)" ] && touch /tmp/dobj_cu130
fi
# UV 펼치기를 4~6배 빠르게 하는 numba. 스레드는 16개까지만: 보이는 224개를 다 쓰면 서로 밀쳐 6분 넘게 걸렸음
if [ -f $V/numba.tar.zst ] && [ "$(cat $SP/.numba_v 2>/dev/null)" != "$(cat $V/numba.v)" ]; then
  rm -rf $SP/numba $SP/llvmlite $SP/numba-*.dist-info $SP/llvmlite-*.dist-info
  $V/bin/zstd -dcq $V/numba.tar.zst | tar -x -C $SP && cp $V/numba.v $SP/.numba_v
fi
# CPU 몫(cgroup)만큼만 스레드를 쓴다. 보이는 224개대로 쓰면 몫을 넘겨 멈칫거려 굽기가 10배 느려짐
Q=$( (cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo "$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null) $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null)") | awk '($1+0)>0 && ($2+0)>0 {q=int($1/$2+0.5); print (q<1?1:q)}')
# 몫이 안 보이는 기계(운영 H100: max)는 16개로 본다. 제한이 없으면 torch 가 100개 넘게 띄워, 옆이 바쁠 때 굽기 2초 -> 14초, 저장 1초 -> 8초로 흔들렸음 (2026-12-30)
[ -z "$Q" ] && { Q=$(nproc); [ "$Q" -gt 16 ] && Q=16; }
export DOBJ_CPUS=$Q OMP_NUM_THREADS=$Q MKL_NUM_THREADS=$Q OPENBLAS_NUM_THREADS=$Q NUMEXPR_NUM_THREADS=$Q
NB=16; [ "$Q" -lt 16 ] && NB=$Q; export NUMBA_NUM_THREADS=$NB
# UV 묶기의 첫 번역(11초)을 볼륨에 저장해 다음 워커가 그대로 씀 (0.9초, CPU 종류마다 한 벌, 0.4MB)
export NUMBA_CACHE_DIR=$V/numba_cache
# 작은 고침 노드 (dobj_fix.py: cu130 글 생성 오류 피하기, CPU 수를 몫으로 알려 주기)
cp $V/custom_nodes/*.py /comfyui/custom_nodes/ 2>/dev/null
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
# 80GB 급(H100)이면 모델을 GPU 에 계속 둔다(단계마다 다시 옮기며 생기던 몇 초씩의 손해를 없앰). 48GB(A40)는 넘칠 수 있어 그대로
[ "${MEM:-0}" -ge 70000 ] && HV=--highvram
cd /comfyui && python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch $HV --extra-model-paths-config $V/extra_model_paths.yaml > /tmp/comfy.log 2>&1 &
exec python -u $V/handler.py
