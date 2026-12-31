# 시작 묶음 만들기 (2026-12-31): 볼륨의 comfy.tar · py.tar · cu130.tar.zst · numba.tar.zst 를 여덟 조각으로 다시 묶어 dobj/pack.new 에 둔다. start.sh 가 dobj/pack 을 한꺼번에 푼다.
# 어디서: 운영과 같은 이미지(runpod/worker-comfyui:5.10.0-base)로 갓 켠 서버에 볼륨을 붙여서. GPU 없이 CPU 반 개 · 메모리 512MB 여도 됨(10분쯤).
#   DOBJ_DIR=<볼륨의 dobj> python pack.py <판 이름>   ->  "다른 파일 0" 을 확인하고 pack.new 를 pack 으로
# 파이썬 번역본(pyc)까지 넣는다: 이미지에 4분의 1만 들어 있어, 없으면 켤 때마다 수천 개를 다시 번역함. pack_mods.txt 는 켜질 때와 만들 때 읽히는 파일 목록(S: site-packages, L: 표준 라이브러리)
# 이 서버가 쓰지 않는 화면 파일 · 설명서 · triton · 개발용 헤더 · 시험 코드는 뺌
import os, py_compile, subprocess, sys, time

V, X = os.environ.get("DOBJ_DIR", "/runpod-volume/dobj"), "/opt/dobj"; P, OUT, T0, HERE = X + "/py", V + "/pack.new", time.time(), os.path.dirname(os.path.abspath(__file__))
NOT = ("torch/include", "torch/share", "numba/tests", "nvidia/*/include", "triton", "triton-*", "comfyui_embedded_docs/docs", "comfyui_frontend_package/static")


def sh(c):
    r = subprocess.run(["bash", "-c", "set -e -o pipefail; " + c], capture_output=True, text=True); assert r.returncode == 0, f"{c[:300]}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    print(f"{time.time() - T0:6.1f}s {c[:100]!r}", flush=True); return r.stdout


def main(name):
    cut = " ".join(f"--exclude='{x}'" for x in NOT); zst = V + "/bin/zstd"
    sh(f"rm -rf {X} {OUT}; mkdir -p {P} {OUT}; tar -xf {V}/py.tar -C {P} --strip-components=5 " + cut.replace("--exclude='", "--exclude='opt/venv/lib/python3.12/site-packages/"))
    for f in ("cu130", "numba"):
        sh(f"{zst} -dcq {V}/{f}.tar.zst | tar -x -C {P} {cut}")
    for d in ("comfyui_embedded_docs/docs", "comfyui_frontend_package/static"):  # 켜질 때 폴더가 있는지만 봄
        os.makedirs(f"{P}/{d}", exist_ok=True); open(f"{P}/{d}/index.html", "w").write("ok")
    sh(f"tar -xf {V}/comfy.tar -C /"); files = [f for f in sh(f"tar -tf {V}/comfy.tar").split("\n") if f and not f.endswith("/") and not f.startswith(("comfyui/tests", "comfyui/.", "comfyui/user/")) and "/dobj_" not in f]
    files += sh(f"cd /; find opt/dobj/py -type f -o -type l").split("\n")[:-1]; want = ["/" + f for f in files if f.endswith(".py")]
    for l in open(HERE + "/pack_mods.txt", encoding="utf-8").read().split("\n"):
        k, _, f = l.partition(":"); f = {"S": "/opt/venv/lib/python3.12/site-packages/", "L": "/usr/lib/python3.12/"}.get(k, "?") + f
        if os.path.isfile(f) and not os.path.exists(P + "/" + l[2:]): want.append(f)
    ours, made, bad = set(files), 0, 0
    for f in want:
        c = f"{os.path.dirname(f)}/__pycache__/{os.path.basename(f)[:-3]}.cpython-312.pyc"
        if not os.path.exists(c):
            try:
                py_compile.compile(f, c, doraise=True); made += 1
            except Exception:  # 일부러 틀리게 쓴 시험 파일
                bad += 1; continue
        elif f[1:] not in ours:  # 이미지에 원래 있는 번역본
            continue
        files.append(c[1:])
    print(f"{time.time() - T0:6.1f}s 번역 {made} (못 한 것 {bad})", flush=True)
    files = sorted(set(files)); size = {f: os.lstat("/" + f).st_size for f in files}; bins = [[0, []] for _ in range(8)]
    for f in sorted(files, key=lambda f: -size[f]):  # 큰 것부터 가장 빈 조각에. 작은 파일 하나를 만드는 데 드는 시간도 셈 (0.05MB 어치)
        b = min(bins, key=lambda b: b[0]); b[0] += size[f] + 50_000; b[1].append(f)
    for i, (n, fs) in enumerate(bins):
        open(f"/tmp/pack_{i}", "w").write("\n".join(sorted(fs)) + "\n")
        sh(f"tar -c --owner=0 --group=0 --no-recursion --verbatim-files-from -C / -T /tmp/pack_{i} | {zst} -q -9 -f -o {OUT}/{i}.tar.zst")
    open(OUT + "/v", "w").write(name + "\n"); print("파일", len(files), "합", round(sum(size.values()) / 1e9, 2), "GB, 조각 (MB, 개수, 누른 MB)", [(round(sum(size[f] for f in b[1]) / 1e6), len(b[1]), round(os.path.getsize(f"{OUT}/{i}.tar.zst") / 1e6)) for i, b in enumerate(bins)])
    diff = sum((subprocess.run(["bash", "-c", f"{zst} -dcq {OUT}/{i}.tar.zst | tar -d -C / 2>&1"], capture_output=True, text=True).stdout.split("\n") for i in range(8)), []); diff = [l for l in diff if l and "Uid differs" not in l and "Gid differs" not in l]
    n = sum(int(sh(f"{zst} -dcq {OUT}/{i}.tar.zst | tar -t | wc -l")) for i in range(8)); print("들어간 파일", n, "/", len(files), "| 다른 파일", len(diff), diff[:5])


if __name__ == "__main__":
    main(sys.argv[1])
