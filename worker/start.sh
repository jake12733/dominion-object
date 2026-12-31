#!/bin/bash
# Dominion Object 서버리스 워커 시작 (이미지 runpod/worker-comfyui:5.10.0-base, 네트워크 볼륨 dobj-fast(CA-MTL-1)가 /runpod-volume 에 붙음)
V=/runpod-volume/dobj; M=/runpod-volume/models; SP=/opt/venv/lib/python3.12/site-packages; K=$V/pack; X=/opt/dobj
export LD_PRELOAD="$(ldconfig -p | grep -Po 'libtcmalloc.so.\d' | head -n 1)"
nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader,nounits > /tmp/dobj_gpu 2>/dev/null & G=$!
touch /tmp/dobj_ready
# 새 묶음(pack.py 가 만듦): 새 ComfyUI, 바뀐 파이썬 패키지, torch 2.11+cu130, numba 를 파이썬 번역본(pyc)까지 여덟 조각에 나눠 담음. 한꺼번에 풀고(11.6초 -> 3초),
# 패키지는 /opt/dobj/py 에 따로 두고 앞에 세운다: 이미지의 것을 지우거나 옮기지 않으므로 실패하면 아래 old 로 그대로 돌아감. 같은 판이 이미 풀려 있으면(FlashBoot) 건너뜀
if [ -f $K/v ] && [ "$(cat $X/.v 2>/dev/null)" != "$(cat $K/v)" ]; then
  rm -rf $X; mkdir -p $X; I=; ok=1
  for f in $K/*.tar.zst; do ( set -o pipefail; $V/bin/zstd -dcq $f | tar -x --no-same-owner -C / ) & I="$I $!"; done
  for i in $I; do wait $i || ok=; done
  [ -n "$ok" ] && cp $K/v $X/.v
fi
# 빠른 볼륨(NFS, 초당 2~4GB)에서 모델을 바로 읽는다. ComfyUI 가 켜지는 동안 8갈래로 미리 읽어 메모리에 올려 둔다
pre(){ s=$(stat -c %s "$1"); c=$(( s / 8 / 16777216 + 1 )); for i in 0 1 2 3 4 5 6 7; do dd if="$1" of=/dev/null bs=16M skip=$((i*c)) count=$c status=none & done; wait; }
# fa3.so(H100 의 주의 계산, dobj_step.py)부터: 안 읽어 두면 첫 계산이 한 갈래로 읽느라 5초 멈춤
( pre $V/bin/fa3.so; for r in $(cat $V/models.txt); do pre "$M/$r"; done; echo PREFETCH_DONE ) > /tmp/prefetch.log 2>&1 &
wait $G; IFS=', ' read -r D MEM < /tmp/dobj_gpu; D=${D%%.*}
old(){  # 하던 대로: 이미지의 패키지 위에 덮어씀
  if [ "$(cat /comfyui/.dobj_v 2>/dev/null)" != "$(cat $V/version)" ]; then
    tar -xf $V/comfy.tar -C / & a=$!
    tar -xf $V/py.tar -C / & b=$!
    wait $a $b && cp $V/version /comfyui/.dobj_v
  fi
  # 드라이버가 CUDA 13 을 받으면(580 이상) torch 2.11+cu130 으로 바꾼다: 모양 정리·굽기가 GPU 로 돌아 2~3배 빨라짐.
  # 못 받거나 풀기에 실패하면 원래 torch(cu128) 그대로 돈다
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
  # UV 펼치기를 4~6배 빠르게 하는 numba
  if [ -f $V/numba.tar.zst ] && [ "$(cat $SP/.numba_v 2>/dev/null)" != "$(cat $V/numba.v)" ]; then
    rm -rf $SP/numba $SP/llvmlite $SP/numba-*.dist-info $SP/llvmlite-*.dist-info
    $V/bin/zstd -dcq $V/numba.tar.zst | tar -x -C $SP && cp $V/numba.v $SP/.numba_v
  fi
}
if [ "${D:-0}" -ge 580 ] && [ -f $K/v ] && [ "$(cat $X/.v 2>/dev/null)" = "$(cat $K/v)" ]; then export PYTHONPATH=$X/py; touch /tmp/dobj_cu130; else old; fi
# CPU 몫(cgroup)만큼만 스레드를 쓴다. 보이는 224개대로 쓰면 몫을 넘겨 멈칫거려 굽기가 10배 느려짐
Q=$( (cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo "$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null) $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null)") | awk '($1+0)>0 && ($2+0)>0 {q=int($1/$2+0.5); print (q<1?1:q)}')
# 몫이 안 보이는 기계(운영 H100: max)는 16개로 본다. 제한이 없으면 torch 가 100개 넘게 띄워, 옆이 바쁠 때 굽기 2초 -> 14초, 저장 1초 -> 8초로 흔들렸음 (2026-12-30)
[ -z "$Q" ] && { Q=$(nproc); [ "$Q" -gt 16 ] && Q=16; }
export DOBJ_CPUS=$Q OMP_NUM_THREADS=$Q MKL_NUM_THREADS=$Q OPENBLAS_NUM_THREADS=$Q NUMEXPR_NUM_THREADS=$Q
NB=16; [ "$Q" -lt 16 ] && NB=$Q; export NUMBA_NUM_THREADS=$NB  # 보이는 224개를 다 쓰면 서로 밀쳐 6분 넘게 걸렸음
# UV 묶기의 첫 번역(11초)을 볼륨에 저장해 다음 워커가 그대로 씀 (0.9초, CPU 종류마다 한 벌, 0.4MB)
export NUMBA_CACHE_DIR=$V/numba_cache
# numpy 가 큰 배열마다 2MB 쪽(huge page)을 달라고 하면, 메모리가 잘게 나뉜 기계에서는 커널이 빈자리를 만드느라 한 번에 1~2초씩 멈춤(켜진 뒤 첫 작업의 굽기 17초): 끔. 큰 메모리는 돌려주지 말고 다시 씀
export NUMPY_MADVISE_HUGEPAGE=0 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736 MALLOC_TOP_PAD_=268435456
# 우리 노드들 (dobj_fix.py: 고침, dobj_fast.py: 겹쳐 돌리기, dobj_step.py: 가벼운 한 걸음)
rm -f /comfyui/custom_nodes/dobj_*.py; cp $V/custom_nodes/*.py /comfyui/custom_nodes/ 2>/dev/null
# 80GB 급(H100)이면 모델을 GPU 에 계속 둔다(단계마다 다시 옮기며 생기던 몇 초씩의 손해를 없앰). 48GB(A40)는 넘칠 수 있어 그대로
[ "${MEM:-0}" -ge 70000 ] && HV="--highvram --disable-cuda-malloc"  # 메모리를 층마다 드라이버에 빌렸다 돌려주면 한 걸음에 2천 번 불러 느림: 한 번 빌린 것을 돌려씀
# partner-nodes: 안 쓰는 외부 유료 노드 (읽는 데 3~4초)
run(){ cd /comfyui && python $1 --listen 127.0.0.1 --port 8188 --disable-auto-launch --disable-partner-nodes $HV --extra-model-paths-config $V/extra_model_paths.yaml; }
# boot.py: main.py 와 같되 안 쓰는 부분을 건너뛰고 모델을 미리 올림(새 ComfyUI 에서만). 멈추면 main.py 로, 그래도 안 되면 옛 묶음으로
( { [ -n "$PYTHONPATH" ] && run $V/boot.py; } || run main.py || { [ -n "$PYTHONPATH" ] && { echo "dobj: 새 묶음으로 돌다 멈춤, 하던 대로 다시 켬"; unset PYTHONPATH; rm -f /tmp/dobj_cu130; old; run main.py; }; } ) > /tmp/comfy.log 2>&1 &
# 작업을 받기 전 RunPod 의 검사 가운데 GPU 메모리 시험만 남김: 나머지는 torch 를 따로 읽고 행렬을 곱해 보느라 3초, 같은 것을 ComfyUI 가 켜지면서 함
export RUNPOD_SKIP_AUTO_SYSTEM_CHECKS=true
exec python -u $V/handler.py
