# Dominion Object 서버리스 워커 (RunPod). 글 -> 그림 후보 -> (고른 그림/사진) -> 텍스처 입힌 3D GLB, 그리고 글 -> 배경 장면
# 입력 {"mode":"warm","heat":["images","model","views"]} | {"mode":"images","prompt":"...","count":4} | {"mode":"model","image":"<base64>","quality":"fast|high","pack":"meshopt"}
#      | {"mode":"scene","prompt":"...","quality":"fast|high"}
# 결과는 /stream 으로 조각조각 보낸다(한 조각 1MB 제한, /run 결과 10MB 제한 때문)
import math, runpod, json, time, os, io, re, sys, copy, base64, random, struct, uuid, shutil, subprocess, threading, urllib.request
import websocket
from PIL import Image

C = "127.0.0.1:8188"
V = os.environ.get("DOBJ_DIR", "/runpod-volume/dobj")
WF = json.load(open(f"{V}/workflows.json", encoding="utf-8"))
READY = "/tmp/dobj_ready"
CU130 = "/tmp/dobj_cu130"  # start.sh 가 torch cu130 으로 바꿨을 때만 생김 (GPU 로 모양 정리가 빨라 고해상도 요철 굽기를 켠다)
GLTFPACK = f"{V}/bin/gltfpack"  # zeux/meshoptimizer gltfpack 1.3 (MIT)
MD = "/runpod-volume/models"
PIXAL = f"{MD}/diffusion_models/pixal3d_int8_convrot.safetensors"  # TencentARC Pixal3D (MIT): 사진 픽셀을 3D 로 되쏘아 앞모습이 사진과 맞음. TRELLIS.2 와 뼈대·VAE 가 같아 모델과 조건 노드만 바꿈
DA3 = f"{MD}/geometry_estimation/depth_anything_3_small.safetensors"  # Depth Anything 3 Small (Apache-2.0): 사진의 화각 (custom_nodes/dobj_fix.py)
ENGINE = f"{V}/engine"  # 배경 엔진: compose.py, library.json, spec_prompt.md


def _gpu():
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        g = ""
    cg = ""
    for f in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            cg = open(f).read().strip(); break
        except Exception:
            pass
    return {"gpu": g, "cpus": len(os.sched_getaffinity(0)), "quota": os.environ.get("DOBJ_CPUS", ""), "cg": cg}


HOST = _gpu()


def strip_previews(wf):
    """미리보기 노드는 입력을 그대로 넘기므로 연결을 이어 붙이고 지운다. 결과에 안 쓰는 UV 그림(RenderUVAtlas)도 지운다 (한 번에 2~3초 절약)"""
    pass_ = {i: n["inputs"].get("images", n["inputs"].get("mask")) for i, n in wf.items() if n["class_type"] in ("PreviewImage", "MaskPreview")}
    for n in wf.values():
        for k, v in n["inputs"].items():
            while isinstance(v, list) and v and v[0] in pass_:
                v = pass_[v[0]]
            n["inputs"][k] = v
    return {i: n for i, n in wf.items() if i not in pass_ and n["class_type"] != "RenderUVAtlas"}


WF["model"] = strip_previews(WF["model"])
EXPAND = """You write prompts for an image generator. The image will be converted into a 3D model, so it must show exactly ONE complete object.
Rules: the whole object fully visible and centered, three-quarter view from slightly above, plain light grey seamless background, soft even studio lighting, no cast shadows, no text, no people unless asked, no ground plane or scenery, sharp details, realistic materials (say which), game asset style.
Translate the user's request (it may be Korean) into English faithfully: keep the main subject and every part the user names, and when a Korean word has several meanings pick the one that fits a physical object (e.g. 사자 is a lion). Then add concrete visual details about shape, parts, materials and colors. Write English words only. Output ONLY the final prompt, one paragraph, under 90 words.
User request: """
TR = """Translate the Korean request below into short, literal English (one line, under 25 words). It describes ONE physical object to be made as a 3D model.
Rules: keep every noun and modifier. When a Korean word has several meanings, choose the one that makes sense for a physical object or its shape (e.g. 말 조각상 = horse statue, 차 주전자 = teapot, 밤 모양 = chestnut-shaped, 다리 = legs of furniture). For Korean cultural items, write the romanized Korean name and a few English words saying what it is (e.g. 해태 = Haetae, a mythical Korean lion-like guardian). Use English letters only. Output ONLY the English line.
Korean: """
STAGES = {"192": "배경 지우는 중", "56": "모양 파악 중", "3": "뼈대 만드는 중", "18": "형태 만드는 중", "23": "세밀하게 다듬는 중",
          "12": "색 입히는 중", "241": "면 정리 중", "196": "펼치는 중", "147": "텍스처 굽는 중", "224": "요철 굽는 중", "322": "저장 중"}
# fill: 틈 메우기 (20 이면 털 인형에 바늘구멍이 수십 개, 3 이하면 컵 입구까지 막음). ao: 사진 색에 이미 명암이 있어 그늘 맵을 겹치지 않음. padding: 조각 사이 여백
_Q = dict(tex=2048, sign="solid", smooth=20, fill=5, ao=False, padding=8)
# 세밀화·색 걸음 수와 요철용 모양(hi)을 줄여도 정답 스캔과 견준 모양 오차가 같음 (2026-12-30, A40: 사진 1장 57 -> 41초, 3장 92 -> 57초, 오차 0.92 -> 0.94%)
_FAST = dict(_Q, res=1024, remesh=512, hi=512, faces=150000, steps=(12, 12, 5, 6))
QUALITY = {"fast": _FAST, "high": dict(_Q, res=1536, remesh=768, faces=300000, steps=(12, 20, 12, 12)),
           "pro": dict(_FAST, faces=65000)}  # 장난감용 (펫스타웨이 본섭 한도: 삼각형 10만, 모양 4MB)
TUNE = {"res": int, "remesh": int, "faces": int, "tex": int, "padding": int, "segmenter": str, "ao": bool, "ao_samples": int, "ao_bias": float,
        "metal": bool, "normal": bool, "smooth": int, "steps": list, "jpeg": int, "sign": str, "fill": float, "tex_cfg": float, "engine": str, "paint": bool, "hard": float, "blur": float, "flat": float, "fov": float, "hi": int}
# 사진 1장(Pixal3D)에서만 (2026-12-30, 물건 8개로 정함). hard: 윤곽을 딱 자름(흐린 테두리가 귀 뒤 검은 얼룩이 됨), blur: 모양 만들 때만 사진을 뭉갬(털·천 무늬가 울퉁불퉁 새겨지지 않게)
PX = dict(hard=0.9, blur=3)


def api(path, body=None):
    req = urllib.request.Request(f"http://{C}/api{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def ready(limit=900):
    t = time.time()
    while time.time() - t < limit:
        if os.path.exists(READY):
            try:
                api("/system_stats"); return
            except Exception:
                pass
        time.sleep(1)
    raise RuntimeError("워커 준비 시간 초과")


def run(wf, limit=1200):
    """ComfyUI 에 넣고, 진행 상황을 ('stage', 이름, 비율) 로 내보내다가 끝나면 ('done', outputs)"""
    cid = uuid.uuid4().hex
    ws = websocket.create_connection(f"ws://{C}/ws?clientId={cid}", timeout=limit)
    pid = json.loads(api("/prompt", {"prompt": wf, "client_id": cid}))["prompt_id"]
    t = time.time(); cur, tn, took = None, t, {}
    try:
        while time.time() - t < limit:
            m = ws.recv()
            if not isinstance(m, str):
                continue
            m = json.loads(m); d = m.get("data", {})
            if d.get("prompt_id") not in (None, pid):
                continue
            if m["type"] == "executing":  # 단계별 걸린 시간 (느린 곳 찾기용)
                now = time.time()
                if cur:
                    took[cur] = round(took.get(cur, 0) + now - tn, 1)
                cur, tn = d.get("node"), now
            if m["type"] == "executing" and d.get("node") in STAGES:
                yield ("stage", STAGES[d["node"]], None)
            elif m["type"] == "progress" and d.get("node") in STAGES and d.get("max"):
                yield ("stage", STAGES[d["node"]], round(d["value"] / d["max"], 2))
            elif m["type"] == "execution_error":
                raise RuntimeError(f"{d.get('node_type')}: {str(d.get('exception_message', ''))[:300]}")
            elif m["type"] == "executing" and d.get("node") is None or m["type"] == "execution_success":
                break
    finally:
        ws.close()
    h = json.loads(api(f"/history/{pid}"))[pid]
    if h["status"].get("status_str") == "error":
        e = next((x[1] for x in h["status"]["messages"] if x[0] == "execution_error"), {})
        raise RuntimeError(f"{e.get('node_type')}: {str(e.get('exception_message', ''))[:300]}")
    slow = sorted(took.items(), key=lambda x: -x[1])[:8]
    yield ("done", h["outputs"], [[k, wf.get(k, {}).get("class_type", ""), s] for k, s in slow])


def view(f):
    q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
    with urllib.request.urlopen(f"http://{C}/api/view?{q}", timeout=120) as r:
        return r.read()


def jpeg(raw, q=90):
    b = io.BytesIO(); Image.open(io.BytesIO(raw)).convert("RGB").save(b, "JPEG", quality=q, optimize=True)
    return b.getvalue()


def glb_jpeg(b, q=88):
    """GLB 안의 PNG 텍스처를 JPEG 로 바꿔 크기를 줄인다 (모양은 그대로)"""
    jl = struct.unpack_from("<I", b, 12)[0]; j = json.loads(b[20:20 + jl]); o = 20 + jl
    bl = struct.unpack_from("<I", b, o)[0]; binc = b[o + 8:o + 8 + bl]
    imgs = {im["bufferView"] for im in j.get("images", [])}
    out = bytearray(); views = []
    for i, v in enumerate(j["bufferViews"]):
        s = v.get("byteOffset", 0); data = binc[s:s + v["byteLength"]]
        if i in imgs:
            data = jpeg(data, q)
        out += b"\0" * (-len(out) % 4)
        nv = dict(v); nv["byteOffset"] = len(out); nv["byteLength"] = len(data); views.append(nv); out += data
    out += b"\0" * (-len(out) % 4)
    j["bufferViews"] = views; j["buffers"][0]["byteLength"] = len(out)
    for im in j.get("images", []):
        im["mimeType"] = "image/jpeg"
    js = json.dumps(j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(out)) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(out), 0x004E4942) + bytes(out))


def meshopt(glb):
    """gltfpack 으로 모양 데이터를 압축(EXT_meshopt_compression): 16.8MB -> 5.9MB, 0.2초. 실패하면 원본 그대로"""
    if not os.path.exists(GLTFPACK):
        return glb, False
    a, b = f"/tmp/{uuid.uuid4().hex}.glb", f"/tmp/{uuid.uuid4().hex}.glb"
    try:
        open(a, "wb").write(glb)
        subprocess.run([GLTFPACK, "-i", a, "-o", b, "-cc", "-vp", "16", "-vt", "14", "-vn", "10"], check=True, capture_output=True, timeout=60)
        return open(b, "rb").read(), True
    except Exception:
        return glb, False
    finally:
        for f in (a, b):
            if os.path.exists(f):
                os.remove(f)


def parts(kind, data, **extra):
    """큰 파일을 950KB(base64) 조각으로 나눠 보낸다 (RunPod 한 조각 1MB 제한 안쪽)"""
    b = base64.b64encode(data).decode(); step = 950_000; n = max(1, (len(b) + step - 1) // step)
    for i in range(n):
        yield {"type": kind, "i": i, "n": n, "data": b[i * step:(i + 1) * step], **extra}


def english(text, seed):
    """한글이 있으면 먼저 짧게 직역한다. 4B 모델이 한 번에 늘려 쓰면 '말 조각상'을 사자로, '밤 모양'을 밤하늘로 읽는다
    (시험 20개: 바로 늘리기 10개 맞음 -> 먼저 직역 16개 맞음, +1초)"""
    if not re.search("[\uac00-\ud7a3]", text):
        return text
    out = llm(TR + text, seed, 80) or ""
    en = re.sub("[\u3000-\u9fff\uac00-\ud7a3]+", "", next((l for l in out.splitlines() if l.strip()), "")).strip(" ,.")
    return en or text


def draw(text, n, seed):
    """글 -> 그림 n 장. (늘린 영어 글, [그림 bytes])"""
    wf = copy.deepcopy(WF["images"])
    wf["90"]["inputs"]["prompt"] = EXPAND + english(text, seed)
    wf["90"]["inputs"]["sampling_mode.seed"] = seed
    wf["57:3"]["inputs"]["seed"] = seed
    wf["57:13"]["inputs"]["batch_size"] = n
    for kind, v, _ in run(wf, 600):
        if kind == "done":
            return v["91"]["text"][0], [view(f) for f in v["9"]["images"]]


def images(inp):
    text = str(inp.get("prompt", "")).strip()[:500]
    if not text:
        raise ValueError("prompt 가 비었습니다")
    n = max(1, min(4, int(inp.get("count", 4)))); seed = int(inp.get("seed") or random.randrange(1, 2 ** 31))
    yield {"type": "stage", "name": "그림 그리는 중"}
    text2, pics = draw(text, n, seed)
    yield {"type": "prompt", "text": text2, "seed": seed}
    for i, raw in enumerate(pics):
        yield {"type": "image", "i": i, "jpg": base64.b64encode(jpeg(raw)).decode()}


# ---- 앞면 자동 맞추기 (2026-12-30) ----------------------------------------------------------
# TRELLIS 는 물체를 자기 기준 방향으로 만들어 사진이 본 쪽이 모델마다 다름(-X, +X, 비스듬히 …).
# 완성 GLB 를 36 방향 x 내려다본 각도 4가지에서 점으로 그려(바탕색 텍스처) 배경 지운 앞 사진과 견줌:
#   겉모양 겹침(IoU) + '주된 색과 다른 곳'(눈·코·부리·무늬) 위치의 상관 + 색 상관. 앞/뒤가 같은 모양이어도 무늬로 가림.
# 고른 각도만큼 Y축으로 돌린 뿌리 노드를 씌워 사진이 본 쪽이 +Z 를 보게 함(모양 · 텍스처는 그대로).
# 정답 아는 결과 31개(사진 기울기 8~42도)에서 앞을 30도 넘게 틀린 것: 똑바로 본 그림만 견줄 때 9개 -> 0개, 평균 4.8도, 한 번 1초 안팎.

def _og_glb(b):
    jl = struct.unpack_from("<I", b, 12)[0]; j = json.loads(b[20:20 + jl]); o = 20 + jl
    bl = struct.unpack_from("<I", b, o)[0]; return j, b[o + 8:o + 8 + bl]


def _og_acc(j, binc, i):
    import numpy as np
    a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]; dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
    s = v.get("byteOffset", 0) + a.get("byteOffset", 0); st = v.get("byteStride"); sz = np.dtype(dt).itemsize
    if st and st != n * sz:
        raw = np.frombuffer(binc, np.uint8, a["count"] * st, s).reshape(-1, st)[:, :n * sz]
        return np.ascontiguousarray(raw).view(dt).reshape(-1, n)
    return np.frombuffer(binc, dt, a["count"] * n, s).reshape(-1, n)


def _og_qmat(q):
    import numpy as np
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _og_points(j, binc, n=150000, seed=0):
    """면 위에 면적 비례로 뿌린 점(세계 좌표)과 바탕색"""
    import numpy as np
    texc, prims = {}, []

    def tex(ti):
        if ti not in texc:
            im = j["images"][j["textures"][ti]["source"]]; v = j["bufferViews"][im["bufferView"]]; s = v.get("byteOffset", 0)
            texc[ti] = np.asarray(Image.open(io.BytesIO(binc[s:s + v["byteLength"]])).convert("RGB"), np.float32)
        return texc[ti]

    def visit(ni, M):
        nd = j["nodes"][ni]
        if "matrix" in nd:
            Lm = np.array(nd["matrix"], np.float64).reshape(4, 4).T
        else:
            Lm = np.eye(4); Lm[:3, :3] = _og_qmat(nd.get("rotation", [0, 0, 0, 1])) * np.array(nd.get("scale", [1, 1, 1])); Lm[:3, 3] = nd.get("translation", [0, 0, 0])
        W = M @ Lm
        if "mesh" in nd:
            for pr in j["meshes"][nd["mesh"]]["primitives"]:
                p = _og_acc(j, binc, pr["attributes"]["POSITION"]).astype(np.float64) @ W[:3, :3].T + W[:3, 3]
                f = _og_acc(j, binc, pr["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in pr else np.arange(len(p)).reshape(-1, 3)
                pbr = (j.get("materials") or [{}])[pr.get("material", 0)].get("pbrMetallicRoughness", {}); bt = pbr.get("baseColorTexture")
                uv = _og_acc(j, binc, pr["attributes"]["TEXCOORD_0"]).astype(np.float64) if bt is not None and "TEXCOORD_0" in pr["attributes"] else None
                prims.append((p, f, uv, tex(bt["index"]) if uv is not None else None, np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])))
        for ch in nd.get("children", []):
            visit(ch, W)

    for ni in j["scenes"][j.get("scene", 0)]["nodes"]:
        visit(ni, np.eye(4))
    area = [np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1) for p, f, *_ in prims]
    tot = sum(a.sum() for a in area); rng = np.random.default_rng(seed); P, C = [], []
    for (p, f, uv, t, fac), a in zip(prims, area):
        k = max(1, int(n * a.sum() / tot)); fi = rng.choice(len(f), k, p=a / a.sum())
        r1, r2 = rng.random(k), rng.random(k); s = np.sqrt(r1); w0, w1, w2 = 1 - s, s * (1 - r2), s * r2; tri = f[fi]
        P.append(p[tri[:, 0]] * w0[:, None] + p[tri[:, 1]] * w1[:, None] + p[tri[:, 2]] * w2[:, None])
        if t is not None:
            u = (uv[tri[:, 0]] * w0[:, None] + uv[tri[:, 1]] * w1[:, None] + uv[tri[:, 2]] * w2[:, None]) % 1.0; h, w = t.shape[:2]
            C.append(t[np.clip((u[:, 1] * h).astype(int), 0, h - 1), np.clip((u[:, 0] * w).astype(int), 0, w - 1)] * fac)
        else:
            C.append(np.tile(fac * 255, (k, 1)))
    return np.concatenate(P), np.concatenate(C)


def _og_fit(img, mask, N):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None, None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; s = 0.9 * N / max(y1 - y0, x1 - x0)
    cw, ch = max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s)); ox, oy = (N - cw) // 2, (N - ch) // 2
    I = np.zeros((N, N, 3), np.float32); Mk = np.zeros((N, N), bool)
    I[oy:oy + ch, ox:ox + cw] = np.asarray(Image.fromarray(img[y0:y1, x0:x1].clip(0, 255).astype(np.uint8)).resize((cw, ch), Image.BILINEAR), np.float32)
    Mk[oy:oy + ch, ox:ox + cw] = np.asarray(Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((cw, ch), Image.BILINEAR)) > 127
    return I, Mk


def _og_render(P, C, yaw, pitch, N):
    """P: 가운데 0, 가장 긴 변 1. 보통 사진 거리(화각 40도쯤)에서 pitch 만큼 내려다본 그림"""
    import numpy as np
    c, s = math.cos(yaw), math.sin(yaw); x = P[:, 0] * c + P[:, 2] * s; z = -P[:, 0] * s + P[:, 2] * c
    c, s = math.cos(pitch), math.sin(pitch); y, z = P[:, 1] * c - z * s, P[:, 1] * s + z * c; k = 2 / (2 - z); x, y = x * k, y * k
    sc = (N - 1) / max(np.ptp(x), np.ptp(y)); cell = ((y.max() - y) * sc).astype(int) * N + ((x - x.min()) * sc).astype(int)
    o = np.argsort(z); top = np.full(N * N, -1); top[cell[o]] = o; m = top >= 0; img = np.zeros((N * N, 3), np.float32); img[m] = C[top[m]]  # 가까운 점이 마지막에 덮어씀
    return _og_fit(img.reshape(N, N, 3), m.reshape(N, N), N)


def _og_sal(I, M):
    import numpy as np
    a = I[M]; med = np.median(a, 0); ch = I / (I.sum(2, keepdims=True) + 1); cm = med / (med.sum() + 1)
    d = np.abs(ch - cm).sum(2) * 3 + np.abs(I - med).mean(2) / 255 * 0.5; d[~M] = 0
    from numpy.lib.stride_tricks import sliding_window_view as sw
    return sw(np.pad(d, 2, mode="edge"), (5, 5)).mean(axis=(2, 3))


def _og_crop_mask(png):
    """ImageCropToMask 결과(배경 검정)에서 물체 자리: 테두리와 이어진 검은 곳만 배경 (눈 같은 검은 부분은 물체로 남김)"""
    import numpy as np
    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32)
    dark = im.max(2) < 12; bg = np.zeros_like(dark); bg[0, :] = dark[0, :]; bg[-1, :] = dark[-1, :]; bg[:, 0] = dark[:, 0]; bg[:, -1] = dark[:, -1]
    for _ in range(400):
        g = bg.copy(); g[1:] |= bg[:-1]; g[:-1] |= bg[1:]; g[:, 1:] |= bg[:, :-1]; g[:, :-1] |= bg[:, 1:]; g &= dark
        if (g == bg).all():
            break
        bg = g
    return im, ~bg


def orient_yaw(glb, crop_png, steps=36, N=32):
    """사진이 본 쪽을 +Z 로 돌릴 Y축 각도(라디안), 확신(1등과 반대쪽 1등의 점수 차), 사진만큼 밝히려면 곱할 값(1~2.5)"""
    import numpy as np
    j, binc = _og_glb(glb); P, C = _og_points(j, binc, 60000); P = P - (P.min(0) + P.max(0)) / 2; P /= np.ptp(P, 0).max(); im, m = _og_crop_mask(crop_png)
    I0, M0 = _og_fit(im, m, N)
    if I0 is None:
        raise RuntimeError("앞 사진 물체를 못 찾음")
    S0 = _og_sal(I0, M0); res = []

    def corr(a, b):
        a, b = a - a.mean(0), b - b.mean(0); return (a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6)
    for k in range(steps):
        yaw = 2 * math.pi * k / steps
        for pitch in (0, 15, 30, 45):
            I1, M1 = _og_render(P, C, yaw, math.radians(pitch), N); U = M0 | M1
            res.append((-2 * (M0 & M1).sum() / U.sum() - 0.5 * corr(S0[U], _og_sal(I1, M1)[U]) - 0.5 * corr(I0[U], I1[U]), yaw, pitch))
    res.sort(); best = res[0]
    opp = min(s for s, y, _ in res if abs(((y - best[1] + math.pi) % (2 * math.pi)) - math.pi) > math.pi / 2)
    I1, M1 = _og_render(P, C, best[1], math.radians(best[2]), N); B = M0 & M1; a, b = (float(I[B].mean(0) @ [.2126, .7152, .0722]) + 24 for I in (I0, I1))
    return best[1], opp - best[0], min(2.5, max(1.0, a / b))


def brighten(glb, k):
    """기본 색 그림만 k 배 밝힘 (photo_paint 와 같은 식). TRELLIS.2 여러 장 결과는 사진보다 어두울 때가 많음(심하면 40%).
    사진보다 밝은 것은 그대로 둠: 사진에는 그늘이 섞여 있어 맞춰 어둡게 하면 원래 색에서 멀어짐 (정답 스캔 12개로 잼)"""
    import numpy as np
    j, binc = _og_glb(glb); pr = j["meshes"][0]["primitives"][0]; i = j["textures"][j["materials"][pr.get("material", 0)]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]; v = j["bufferViews"][j["images"][i]["bufferView"]]; o = v.get("byteOffset", 0)
    return glb_set_images(glb, {i: (np.asarray(Image.open(io.BytesIO(binc[o:o + v["byteLength"]])).convert("RGB"), np.float32) + 24) * k - 24})


def rotate_glb(b, q):
    """GLB 뿌리에 회전 노드(쿼터니언 x y z w)를 씌움 (바이너리 덩어리는 그대로)"""
    jl = struct.unpack_from("<I", b, 12)[0]; j = json.loads(b[20:20 + jl]); rest = b[20 + jl:]
    sc = j["scenes"][j.get("scene", 0)]; j["nodes"].append({"name": "dobj-face-front", "rotation": q, "children": sc["nodes"]})
    sc["nodes"] = [len(j["nodes"]) - 1]
    js = json.dumps(j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    return struct.pack("<III", 0x46546C67, 2, 20 + len(js) + len(rest)) + struct.pack("<II", len(js), 0x4E4F534A) + js + rest


def _pp_threads(work, items):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(12, int(os.environ.get("DOBJ_CPUS") or 8)))) as ex:
        return list(ex.map(work, items))


def _pp_raster(xy, F, W, H, work, size=700_000):
    """삼각형들을 W x H 칸에 찍고 묶음마다 work(삼각형 번호, x, y, 무게중심 좌표 3개)를 부름 (여러 갈래로)"""
    import numpy as np
    a, b, c = xy[F[:, 0]], xy[F[:, 1]], xy[F[:, 2]]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo = np.maximum(np.floor(np.minimum(np.minimum(a, b), c) - 0.5), 0).astype(np.int32); hi = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c) - 0.5), [W - 1, H - 1]).astype(np.int32)
    w, h = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1; T = np.nonzero((np.abs(det) > 1e-9) & (w > 0) & (h > 0))[0]; n = (w * h)[T]; end = np.cumsum(n, dtype=np.int64)
    cut = np.unique(np.concatenate([[0], np.searchsorted(end, np.arange(size, end[-1], size)) + 1, [len(T)]])) if len(T) else [0]

    def one(se):
        t, m = T[se[0]:se[1]], n[se[0]:se[1]]; i = np.repeat(t, m); k = np.arange(len(i), dtype=np.int32) - np.repeat((np.cumsum(m) - m).astype(np.int32), m); wi = w[i]; dy = k // wi
        x, y = lo[i, 0] + k - dy * wi, lo[i, 1] + dy; px, py = x + np.float32(0.5) - a[i, 0], y + np.float32(0.5) - a[i, 1]; d = 1 / det[i]; ab, ac = b[i] - a[i], c[i] - a[i]
        w1 = (px * ac[:, 1] - py * ac[:, 0]) * d; w2 = (ab[:, 0] * py - ab[:, 1] * px) * d; w0 = 1 - w1 - w2; q = np.nonzero((w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4))[0]
        return work(i[q], x[q], y[q], w0[q, None], w1[q, None], w2[q, None])
    return _pp_threads(one, list(zip(cut[:-1], cut[1:])))


def _pp_sample(I, u, v):
    """그림 I 를 칸 번호 (u, v) 에서 부드럽게 읽음 (칸 가운데가 정수)"""
    import numpy as np
    h, w = I.shape[:2]; u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001); x, y = u.astype(np.int32), v.astype(np.int32); fx, fy = (u - x).astype(np.float32), (v - y).astype(np.float32)
    if I.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    return (I[y, x] * (1 - fx) + I[y, x + 1] * fx) * (1 - fy) + (I[y + 1, x] * (1 - fx) + I[y + 1, x + 1] * fx) * fy


def _pp_smooth(x, a, b):
    import numpy as np
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def _pp_spread(F, n, known, val):
    """그물 위에서 아는 점의 값을 모르는 점으로 부드럽게 퍼뜨림 (라플라스 방정식, 켤레기울기). 멀리 갈수록 아는 값의 가운데로"""
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1; deg = np.asarray(A.sum(1)).ravel()
    out = np.zeros((n, val.shape[1])); out[known] = val[known]; mid = np.median(val[known], 0); u, k = np.nonzero(~known)[0], np.nonzero(known)[0]
    L = A[u]; M = (diags(deg[u] * 1.0001 + 1e-9) - L[:, u]).tocsr(); B = L[:, k] @ val[k] + (deg[u] * 0.0001 + 1e-9)[:, None] * mid; D = diags(1 / M.diagonal())
    out[u] = np.stack(_pp_threads(lambda c: cg(M, B[:, c], x0=np.full(len(u), mid[c]), rtol=3e-3, maxiter=400, M=D)[0], range(val.shape[1])), 1) if len(u) else out[u]
    return out


def photo_paint(glb, crop, mask, fov, q=90, flat=0.6):
    """Pixal3D 결과는 자른 사진과 픽셀이 맞는다(카메라: +Z 쪽, 거리 0.5/tan(fov/2)). 사진에 보이는 면에는 사진 색을 그대로 입히고,
    안 보이는 면은 만들어진 색을 경계의 색 차이만큼 부드럽게 맞춘다(그물 위 라플라스). 사진에는 이미 명암이 있으니 그 면의 요철은 flat 만큼 눕힌다.
    crop: 자른 사진(0~255, 윤곽의 정수배 크기), mask: 자른 윤곽 0~1, fov: 도"""
    import numpy as np
    from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter, minimum_filter
    f32 = np.float32; j, binc = _og_glb(glb); pr = j["meshes"][0]["primitives"][0]; at = pr["attributes"]; mat = j["materials"][pr.get("material", 0)]
    P, N, UV = (_og_acc(j, binc, at[k]).astype(f32) for k in ("POSITION", "NORMAL", "TEXCOORD_0")); F = _og_acc(j, binc, pr["indices"]).reshape(-1, 3).astype(np.int32)

    def pic(ti):
        k = j["textures"][ti]["source"]; bv = j["bufferViews"][j["images"][k]["bufferView"]]; o = bv.get("byteOffset", 0)
        return k, np.asarray(Image.open(io.BytesIO(binc[o:o + bv["byteLength"]])).convert("RGB"), f32)
    kb, tex = pic(mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]); H, W = tex.shape[:2]; kn, nm = pic(mat["normalTexture"]["index"]) if flat and "normalTexture" in mat else (None, None)
    if nm is not None and nm.shape != tex.shape:
        nm = None
    R = mask.shape[0]; up = crop.shape[0] // R; tn = math.tan(math.radians(fov) / 2); d = f32(0.5 / tn); fpx = f32(R / (2 * tn)); half = f32(R / 2 - 0.5); crop = crop.astype(f32)

    def proj(p):  # 칸 가운데가 정수
        z = d - p[:, 2]; k = fpx / z; return p[:, 0] * k + half, half - p[:, 1] * k, z
    # 1) 카메라에서 본 깊이 그림과, 만들어진 색을 같은 카메라로 그린 그림
    u, v, z = proj(P); got = _pp_raster(np.stack([u + f32(0.5), v + f32(0.5)], 1), F, R, R, lambda t, x, y, a, b, c: (t, y * R + x, a, b, c, z[F[t, 0]] * a[:, 0] + z[F[t, 1]] * b[:, 0] + z[F[t, 2]] * c[:, 0]))
    t, cell, a, b, c, zz = (np.concatenate(g) for g in zip(*got)); o = np.argsort(-zz, kind="stable"); Z = np.full(R * R, np.inf, f32); top = np.zeros(R * R, np.int64); Z[cell[o]] = zz[o]; top[cell[o]] = o  # 가까운 것이 마지막에 덮어씀
    sil = np.isfinite(Z); s = top[sil]; f = F[t[s]]; uv = UV[f[:, 0]] * a[s] + UV[f[:, 1]] * b[s] + UV[f[:, 2]] * c[s]; G = np.zeros((R * R, 3), f32); G[sil] = _pp_sample(tex, uv[:, 0] * W - f32(0.5), uv[:, 1] * H - f32(0.5))
    Z, sil, G = Z.reshape(R, R), sil.reshape(R, R), G.reshape(R, R, 3); iou = (sil & (mask > 0.5)).sum() / max(1, (sil | (mask > 0.5)).sum())
    # 앞에 튀어나온 것(코·팔) 바로 뒤는 사진이 조금만 어긋나도 앞 색이 묻으니 넓게 빼고, 윤곽 가까이도 뺀다
    Zf = np.where(sil, Z, f32(9)); jump = np.maximum(Zf - minimum_filter(Zf, max(5, R // 60) | 1), 0.6 * (maximum_filter(np.where(sil, Z, 0), 5) - Zf)); edge = distance_transform_edt(mask > 0.9)
    trust = (_pp_smooth(edge, 2, 9) * (1 - _pp_smooth(jump, 0.03, 0.06))).astype(f32)

    def weight(p, n):
        u, v, z = proj(p); e = -p; e[:, 2] += d; cos = (n * e).sum(1) / (np.sqrt((n * n).sum(1) * (e * e).sum(1)) + f32(1e-9)); i = np.clip(np.rint(v), 0, R - 1).astype(np.int32) * R + np.clip(np.rint(u), 0, R - 1).astype(np.int32)
        return u, v, (z <= Zf.ravel()[i] + f32(0.012)) * _pp_smooth(cos, f32(0.2), f32(0.5)) * trust.ravel()[i]
    # 2) 사진과 만들어진 색의 차이(뭉갠 비율)를 재서 안 보이는 면까지 그물을 따라 퍼뜨림. 뭉갠 그림이라 4분의 1 크기로 충분
    E = f32(24); small = lambda I, k: I.reshape(I.shape[0] // k, k, I.shape[1] // k, k, -1).mean((1, 3)); M = (sil & (edge > 6) & (jump < 0.05)).astype(f32)[..., None]
    blur = lambda I: gaussian_filter(I, (R / 400, R / 400, 0), mode="constant", truncate=2.5); C = crop if up == 1 else small(crop, up); m = blur(small(M, 4)) + f32(1e-4); ratio = np.log((blur(small(C * M, 4)) / m + E) / (blur(small(G * M, 4)) / m + E)).clip(-0.9, 0.9)
    K = np.round((P - P.min(0)) / np.ptp(P, 0).max() * 50000).astype(np.int64); _, first, inv = np.unique(K[:, 0] << 40 | K[:, 1] << 20 | K[:, 2], return_index=True, return_inverse=True); Pw, FW = P[first], inv[F]
    Nw = np.stack([np.bincount(inv, N[:, i], len(Pw)) for i in range(3)], 1).astype(f32); uw, vw, ww = weight(Pw, Nw); known = ww > 0.5
    X = (_pp_spread(FW, len(Pw), known, _pp_sample(ratio, (uw - 1.5) / 4, (vw - 1.5) / 4).astype(np.float64)) if known.sum() > 200 else np.zeros_like(Pw)).astype(f32)[inv]
    # 3) 텍스처 칸마다: 만들어진 색을 맞춘 뒤, 보이는 면은 사진 색으로
    out = tex.copy(); ok = np.zeros((H, W), bool); wm = np.zeros((H, W), f32); flatN = np.array([128, 128, 255], f32)

    def texel(t, x, y, a, b, c):
        f = F[t]; mix = lambda A: A[f[:, 0]] * a + A[f[:, 1]] * b + A[f[:, 2]] * c; col = (tex[y, x] + E) * np.exp(mix(X)) - E; u, v, w = weight(mix(P), mix(N)); s = np.nonzero(w > 0.003)[0]; g = w[s, None]
        col[s] = col[s] * (1 - g) + _pp_sample(crop, (u[s] + f32(0.5)) * up - f32(0.5), (v[s] + f32(0.5)) * up - f32(0.5)) * g; out[y, x] = col; ok[y, x] = True; wm[y, x] = w; return int((w > 0.5).sum()), len(w)
    n = np.sum(_pp_raster(UV * np.array([W, H], f32), F, W, H, texel), 0)
    # 4) 조각 바깥 여백을 가장 가까운 칸 색으로 채움 (작게 볼 때 이음매에 옛 색이 비치지 않게)
    iy, ix = distance_transform_edt(~ok, return_distances=False, return_indices=True); near = np.abs(iy - np.arange(H)[:, None]) + np.abs(ix - np.arange(W)[None]); fy, fx = np.nonzero((near > 0) & (near < 24)); sy, sx = iy[fy, fx], ix[fy, fx]; out[fy, fx] = out[sy, sx]; new = {kb: out}
    if nm is not None:
        wm[fy, fx] = wm[sy, sx]; g = wm[..., None] * f32(flat); new[kn] = nm * (1 - g) + flatN * g
    info = {"iou": round(float(iou), 3), "covered": round(float(n[0] / max(1, n[1])), 3), "tone": [round(float(k), 2) for k in np.exp(np.median(X, 0))], "fov": round(float(fov), 1)}
    return glb_set_images(glb, new, q), info


def glb_set_images(b, imgs, q=90):
    """GLB 안의 그림 몇 장만 바꿔 끼움 {그림 번호: 배열} (모양·다른 맵은 그대로)"""
    import numpy as np
    jl = struct.unpack_from("<I", b, 12)[0]; j = json.loads(b[20:20 + jl]); o = 20 + jl; bl = struct.unpack_from("<I", b, o)[0]; binc = b[o + 8:o + 8 + bl]

    def enc(a):
        f = io.BytesIO(); Image.fromarray(np.rint(a.clip(0, 255)).astype(np.uint8)).save(f, "JPEG", quality=q, subsampling=0); return f.getvalue()
    new = {j["images"][k]["bufferView"]: d for k, d in zip(imgs, _pp_threads(enc, imgs.values()))}; out = bytearray(); views = []
    for k in imgs:
        j["images"][k]["mimeType"] = "image/jpeg"
    for i, v in enumerate(j["bufferViews"]):
        s = v.get("byteOffset", 0); data = new.get(i) or binc[s:s + v["byteLength"]]
        out += b"\0" * (-len(out) % 4); nv = dict(v); nv["byteOffset"] = len(out); nv["byteLength"] = len(data); views.append(nv); out += data
    out += b"\0" * (-len(out) % 4); j["bufferViews"] = views; j["buffers"][0]["byteLength"] = len(out)
    js = json.dumps(j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(out)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(out), 0x004E4942) + bytes(out)


def stand_quat(glb):
    """위에서 내려다본 사진이면 Pixal3D 모델도 그만큼 기울어져 나온다. 바닥에 놓았을 때 서는 자세를 찾아 (세우는 쿼터니언, 각도)를 돌려줌.
    볼록 껍질에서 아래를 보는 면들을 방향별로 묶어, 넓고(잘 서고) 사진 각도로 있을 법한(덜 기울어진) 바닥을 고른다. 마땅치 않으면 (None, 0)"""
    import numpy as np
    from scipy.spatial import ConvexHull
    j, binc = _og_glb(glb); pr = j["meshes"][0]["primitives"][0]; P = _og_acc(j, binc, pr["attributes"]["POSITION"]).astype(np.float64); F = _og_acc(j, binc, pr["indices"]).reshape(-1, 3).astype(np.int64)
    H = ConvexHull(P); N = H.equations[:, :3]; T = P[H.simplices]; A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; h = P[H.vertices]; size = np.ptp(P, 0)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; vol = np.einsum("ij,ij->i", a, np.cross(b, c)); com = ((a + b + c) / 4 * vol[:, None]).sum(0) / (vol.sum() + 1e-12); best = (0, None, 0)
    down = np.nonzero(N[:, 1] < -math.cos(math.radians(55)))[0]
    for i in down[np.argsort(-A[down])[:40]]:
        near = N @ N[i] > math.cos(math.radians(6)); area = A[near].sum(); n = (N[near] * A[near, None]).sum(0); n /= np.linalg.norm(n)
        pitch, roll = math.degrees(math.atan2(-n[2], -n[1])), math.degrees(math.asin(max(-1, min(1, n[0]))))  # pitch > 0: 위에서 내려다본 사진
        if abs(roll) > 15 or not -20 < pitch < 55:
            continue
        hold = h[h @ n > (h @ n).max() - 0.02 * size.max()] - com; u = np.cross(n, [1, 0, 0]); u /= np.linalg.norm(u); g = np.sort(np.arctan2(hold @ np.cross(n, u), hold @ u))  # 무게중심이 받침 안에 있어야 안 넘어짐
        s = area * math.exp(-(pitch / 32) ** 2 - (roll / 10) ** 2) * (1 if len(g) > 2 and np.diff(np.append(g, g[0] + 2 * np.pi)).max() < np.pi else 0.15)
        if s > best[0]:
            best = (s, n, area)
    s, n, area = best
    if n is None or area < 0.04 * size[0] * size[2]:
        return None, 0
    q = np.append(np.cross(n, [0, -1, 0]), 1 - n[1]); q /= np.linalg.norm(q); return [float(v) for v in q], math.degrees(2 * math.acos(min(1, q[3])))


def settle(glb, turn):
    """Pixal3D 결과는 사진과 같은 자세(+Z 가 앞, 내려다본 만큼 기욺)라 바닥에 세운다. turn: 앞이 -X 라고 알고 스스로 90도 돌리는 화면(미리보기·본섭·오브젝트 앱·배경)에 맞춤. 돌려줌: GLB, 앞면 정보"""
    o = {"yaw": -90 if turn else 0, "by": "pixal"}
    try:
        quat, deg = stand_quat(glb); glb = rotate_glb(glb, quat) if quat else glb; o["stand"] = round(deg, 1)
    except Exception as e:
        o["error"] = str(e)[:200]
    return (rotate_glb(glb, [0, -math.sqrt(0.5), 0, math.sqrt(0.5)]) if turn else glb), o


def engine_of(quality, tune, views):
    """어느 3D 모델로 만들지: 사진 1장은 pixal, 여러 장은 trellis (tune engine=trellis 면 1장도 trellis).
    Pixal3D 여러 장용은 사진마다 카메라를 알아야 하는데, 사진만 보고 찾은 카메라가 조금만 틀려도 물건이 휘었다 (2026-12-30: 실제 사진 4묶음 중 3묶음, 정답 있는 새 스캔 10개 중 7개에서 trellis 모양이 더 맞음, 평균 오차 1.05% 대 1.25%)"""
    return "pixal" if not views and (tune or {}).get("engine") != "trellis" and os.path.exists(PIXAL) else "trellis"


def build(name, quality, seed, views=(), faces=None, front=2.0, tune=None, extra=None, f35=0.0):
    """/comfyui/input/<name> 그림 -> GLB. ('stage', 이름, 비율) 을 내보내다가 끝에 ('glb', bytes, 느린 단계)
    views: 같은 물체를 다른 쪽(뒤·옆)에서 찍은 사진 파일 이름들. faces: 면 수 (게임용으로 줄이거나 늘림, 요철은 노멀맵에 남음)
    f35: 앞 사진 파일에 적힌 렌즈(35mm 환산 mm, 모르면 0)"""
    q = dict(QUALITY.get(quality, QUALITY["fast"])); px = engine_of(quality, tune, views) == "pixal"
    if px:
        q.update(PX)
    for k, v in (tune or {}).items():  # 시험용 손잡이 (정해진 이름 · 형식만)
        if k in TUNE:
            try:
                q[k] = tuple(int(x) for x in v)[:4] if k == "steps" else TUNE[k](v)
            except Exception:
                pass
    wf = copy.deepcopy(WF["model"])
    wf["122"]["inputs"]["image"] = name
    wf["94"]["inputs"]["target_resolution"] = q["res"]
    wf["241"]["inputs"]["resolution"] = q["remesh"]
    wf["186"]["inputs"]["target_face_count"] = max(2000, min(int(faces or q["faces"]), 1_000_000))
    if q.get("sign") in ("sdf", "solid"):  # udf 는 안팎 두 겹 껍질이 남아 얼룩이 짐: solid 는 한 겹으로 닫음 (ComfyUI 공식 TRELLIS.2 틀과 같음)
        i = wf["241"]["inputs"]; [i.pop(k) for k in [k for k in i if k.startswith("sign_mode.")]]; i["sign_mode"] = q["sign"]
        i.update({"sign_mode.qef": False, "sign_mode.fill": max(0.0, min(1000.0, q.get("fill", 20.0)))} if q["sign"] == "solid" else {"sign_mode.qef": True, "sign_mode.manifold": False})
    if px:  # ComfyUI 공식 Pixal3D 틀과 같은 연결. 화각은 공식 틀의 MoGe(가중치가 비상업 전용) 대신 DA3 로 잼. 화각이 틀리면 안 보이는 옆이 망가짐(23도 로봇을 35도로 넣으면 바퀴가 무너짐)
        wf["40"]["inputs"]["unet_name"] = os.path.basename(PIXAL)
        fov = max(15.0, min(75.0, q["fov"])) if q.get("fov") else 32.0; mask = wf["312"]["inputs"]["masks"]
        if not q.get("fov") and os.path.exists(DA3):
            wf["55"] = {"class_type": "LoadDA3Model", "inputs": {"model_name": os.path.basename(DA3), "weight_dtype": "fp32"}}
            wf["242"] = {"class_type": "DobjFov", "inputs": {"da3_model": ["55", 0], "image": ["122", 0], "mask": mask, "pad_factor": wf["312"]["inputs"]["pad_factor"], "f35": f35}}
            fov = ["242", 0]
        if q["hard"]:
            wf["706"] = {"class_type": "ThresholdMask", "inputs": {"mask": mask, "value": min(0.99, q["hard"])}}; wf["312"]["inputs"]["masks"] = ["706", 0]
        pic = ["312", 0]
        wf["707"] = {"class_type": "ImageBlur", "inputs": {"image": pic, "blur_radius": min(31, math.ceil(q["blur"] * 2)), "sigma": q["blur"]}} if q["blur"] else None
        # 색 단계는 또렷한 사진으로 (뭉갠 사진을 쓰면 안 보이는 뒤쪽이 분홍·노랑으로 물듦)
        wf["299"] = {"class_type": "DobjPixalCond", "inputs": {"clip_vision_model": wf["299"]["inputs"]["clip_vision_model"], "shape_image": ["707", 0] if q["blur"] else pic, "tex_image": pic, "fov": fov}}
        wf["98"]["inputs"].update(positive=["299", 2], negative=["299", 3])
        if not q["blur"]:
            wf.pop("707")
    pos = ["299", 0]
    if views:  # 앞 사진을 더 믿는다 (평균에서 front 배)
        wf["298"] = {"class_type": "ConditioningSetAreaStrength", "inputs": {"conditioning": pos, "strength": front}}
        pos = ["298", 0]
    for i, v in enumerate(views[:3]):  # 사진마다 배경 지우고 조건을 만들어 한 목록으로 묶으면, 매 걸음 모든 사진의 예측을 평균한다 (TRELLIS 다중 사진 multidiffusion)
        a, b, c, d = (f"6{i}{j}" for j in range(4))
        wf[a] = {"class_type": "LoadImage", "inputs": {"image": v}}
        wf[b] = {"class_type": "RemoveBackground", "inputs": dict(wf["192"]["inputs"], image=[a, 0])}
        wf[c] = {"class_type": "ImageCropToMask", "inputs": dict(wf["312"]["inputs"], images=[a, 0], masks=[b, 0])}
        wf[d] = {"class_type": "Trellis2Conditioning", "inputs": dict(wf["299"]["inputs"], image=[c, 0])}
        wf[f"6{i}4"] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos, "conditioning_2": [d, 0]}}
        pos = [f"6{i}4", 0]
    wf["3"]["inputs"]["positive"] = wf["91"]["inputs"]["positive"] = pos
    wf["288"]["inputs"]["value"] = q["tex"]; wf["224"]["inputs"]["resolution"] = q["tex"]
    if os.path.exists(CU130):  # 요철(노멀맵)을 덜 뭉갠 고해상도 모양에서 굽는다: 자판 틈·이음새가 또렷해짐 (+1~4초)
        wf["500"] = {"class_type": "RemeshMesh", "inputs": dict(wf["241"]["inputs"], resolution=q.get("hi", q["res"]), smooth_iters=2)}
        wf["224"]["inputs"]["high_poly"] = wf["233"]["inputs"]["high_poly"] = ["500", 0]
    if "padding" in q:
        wf["196"]["inputs"]["padding"] = max(0, min(16, q["padding"]))
    if q.get("segmenter") in ("pec", "adaptive"):
        wf["196"]["inputs"]["segmenter"] = q["segmenter"]
    if "smooth" in q:
        wf["241"]["inputs"]["smooth_iters"] = max(0, min(20, q["smooth"]))
    if q.get("ao") is False:  # 그늘 맵 빼기 (굽는 시간도 줄어듦)
        wf["210"]["inputs"].pop("occlusion", None); wf.pop("233", None)
    elif "ao_samples" in q or "ao_bias" in q:
        wf["233"]["inputs"]["samples"] = max(4, min(256, q.get("ao_samples", 16))); wf["233"]["inputs"]["bias"] = max(0.0001, min(0.2, q.get("ao_bias", 0.01)))
    if q.get("metal") is False:
        wf["210"]["inputs"].pop("metallic", None)
    if q.get("normal") is False:
        wf["210"]["inputs"].pop("normal_map", None); wf.pop("224", None)
    if extra is not None:  # 앞면 맞추기용: 배경 지운 앞 사진
        wf["700"] = {"class_type": "SaveImage", "inputs": {"images": ["312", 0], "filename_prefix": "dobj/crop"}}
        if px and q.get("paint", True):  # 사진 색 입히기용: 윤곽
            c = wf["312"]["inputs"]  # ComfyUI 0.50 의 자르기 노드는 윤곽을 안 내보내서, 윤곽 그림을 같은 자리로 한 번 더 자름(값은 제곱이 됨)
            wf["701"] = {"class_type": "MaskToImage", "inputs": {"mask": c["masks"]}}
            wf["704"] = {"class_type": "ImageCropToMask", "inputs": dict(c, images=["701", 0])}
            wf["702"] = {"class_type": "SaveImage", "inputs": {"images": ["704", 0], "filename_prefix": "dobj/mask"}}
            wf["705"] = {"class_type": "ImageCropToMask", "inputs": dict(c, width=2048, height=2048)}  # 입힐 사진은 두 배로 또렷하게
            wf["700"]["inputs"]["images"] = ["705", 0]
            if isinstance(fov, list):
                wf["703"] = {"class_type": "PreviewAny", "inputs": {"source": fov}}
    for k, s in zip(("3", "18", "23", "12"), q["steps"]):
        wf[k]["inputs"]["steps"] = s; wf[k]["inputs"]["seed"] = seed + int(k)
    wf["322"]["inputs"]["filename_prefix"] = f"dobj/{name[:-4]}"
    for kind, v, p in run(wf, 1500):
        if kind == "stage":
            yield kind, v, p
        else:
            if extra is not None and v.get("700", {}).get("images"):
                extra["crop"] = view(v["700"]["images"][0])
                if v.get("702", {}).get("images"):
                    extra["mask"] = view(v["702"]["images"][0]); extra["fov"] = float(v["703"]["text"][0]) if isinstance(fov, list) else fov
            yield "glb", glb_jpeg(view(v["322"]["3d"][0]), q.get("jpeg", 88)), p


def model(inp):
    raw = base64.b64decode(inp["image"].split(",")[-1])
    name = f"dobj_{uuid.uuid4().hex[:10]}.png"
    Image.open(io.BytesIO(raw)).convert("RGB").save(f"/comfyui/input/{name}")
    views = []
    for i, v in enumerate((inp.get("views") or [])[:3]):
        views.append(f"{name[:-4]}_v{i}.png")
        Image.open(io.BytesIO(base64.b64decode(v.split(",")[-1]))).convert("RGB").save(f"/comfyui/input/{views[-1]}")
    f35 = inp.get("f35"); f35 = float(f35) if isinstance(f35, (int, float)) and 8 <= f35 <= 600 else 0.0
    seed = int(inp.get("seed") or random.randrange(1, 2 ** 31)); t = time.time()
    tune = inp.get("tune") if isinstance(inp.get("tune"), dict) else None
    want = bool(inp.get("orient")) or inp.get("quality") == "pro"; px = engine_of(inp.get("quality"), tune, views) == "pixal"; extra = {} if want or px or views else None
    for kind, v, p in build(name, inp.get("quality"), seed, views, inp.get("faces"), float(inp.get("front", 2.0)), tune, extra, f35):
        if kind == "stage":
            yield {"type": "stage", "name": v, "p": p}
        else:
            glb, slow = v, p
    orient = paint = None
    if px:
        if extra.get("mask"):
            yield {"type": "stage", "name": "사진 색 입히는 중"}
            try:
                import numpy as np
                t2 = time.time(); arr = lambda b, m: np.asarray(Image.open(io.BytesIO(b)).convert(m), np.float32)
                glb, paint = photo_paint(glb, arr(extra["crop"], "RGB"), np.sqrt(arr(extra["mask"], "L") / 255), extra["fov"], flat=float((tune or {}).get("flat", 0.6))); paint["secs"] = round(time.time() - t2, 2)
            except Exception as e:  # 입히기가 실패해도 원래 결과는 보낸다
                paint = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        glb, orient = settle(glb, not want)
    elif extra and extra.get("crop"):
        yield {"type": "stage", "name": "앞면 맞추는 중"}
        try:
            t2 = time.time(); yaw, conf, gain = orient_yaw(glb, extra["crop"]); yaw -= 0 if want else math.pi / 2; glb = rotate_glb(glb, [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)])
            orient = {"yaw": round(math.degrees(yaw)) % 360, "conf": round(float(conf), 3), "gain": round(gain, 2)}; glb = brighten(glb, gain) if gain > 1.02 else glb; orient["secs"] = round(time.time() - t2, 2)
        except Exception as e:
            orient = {"error": str(e)[:200]}
    packed = False
    if inp.get("pack") == "meshopt":  # 새 앱만 요청함 (옛 앱은 풀기 도구가 없어 원본을 받음)
        glb, packed = meshopt(glb)
    n = (len(base64.b64encode(glb)) + 949_999) // 950_000
    yield {"type": "info", "bytes": len(glb), "secs": round(time.time() - t, 1), "parts": n, "pack": "meshopt" if packed else "",
           "slow": slow, "cu130": os.path.exists(CU130), "orient": orient, "quality": inp.get("quality") or "fast", "engine": "pixal" if px else "trellis", "paint": paint, **HOST}
    yield from parts("glb", glb)


def llm(prompt, seed, n=900):
    """Qwen3-4B 로 글만 만든다 (그림 워크플로의 글 노드만 떼어 씀)"""
    i = WF["images"]
    wf = {"57:30": copy.deepcopy(i["57:30"]),
          "90": {"class_type": "TextGenerate", "inputs": dict(i["90"]["inputs"], prompt=prompt, max_length=n,
                                                         **{"sampling_mode.temperature": 0.2, "sampling_mode.seed": seed})},
          "91": {"class_type": "PreviewAny", "inputs": {"source": ["90", 0]}}}
    for kind, v, _ in run(wf, 300):
        if kind == "done":
            return v["91"]["text"][0]


def scene(inp):
    """글 -> 장면 설계(JSON) -> 지형·배치(compose.py) -> 목록에 없는 물체는 같은 물체 엔진으로 GLB -> 파일들을 조각으로 보냄"""
    text = str(inp.get("prompt", "")).strip()[:500]
    if not text:
        raise ValueError("prompt 가 비었습니다")
    if not os.path.exists(f"{ENGINE}/compose.py"):
        raise RuntimeError("배경 엔진이 아직 서버에 없습니다")
    if ENGINE not in sys.path:
        sys.path.insert(0, ENGINE)
    import importlib, compose
    m = max(os.path.getmtime(f"{ENGINE}/{f}") for f in ("compose.py", "library.json"))
    if getattr(compose, "_m", 0) != m:  # 볼륨의 장면 엔진·자산 목록이 바뀌면 다시 읽는다 (켜져 있던 워커도 새 것을 씀)
        compose = importlib.reload(compose); compose._m = m
    seed = int(inp.get("seed") or random.randrange(1, 2 ** 31)); t = time.time()
    yield {"type": "stage", "name": "장면 설계 중"}
    sp = open(f"{ENGINE}/spec_prompt.md", encoding="utf-8").read().split("## 시스템 지시문", 1)[-1].strip()
    en = english(text, seed); hint = f" (영어로: {en})" if en != text else ""  # 한글 낱말을 다른 뜻으로 읽는 일을 줄임
    spec = None
    for k in range(2):  # JSON 이 깨지면 한 번 더
        out = llm(f"{sp}\n\n입력: {text}{hint}\n출력:", seed + k)
        try:
            spec = json.loads(out[out.find("{"):out.rfind("}") + 1]); break
        except Exception:
            pass
    if not isinstance(spec, dict):
        raise RuntimeError("장면 설계(JSON)를 못 만들었습니다")
    spec.setdefault("title", text[:40])
    yield {"type": "spec", "spec": spec}
    yield {"type": "stage", "name": "지형 만드는 중"}
    d = f"/tmp/scene_{uuid.uuid4().hex[:8]}"; os.makedirs(f"{d}/objects")
    makes = compose.compose(spec, d, seed).get("make", [])[:4 if inp.get("quality") == "high" else 1]  # 새 물체 하나에 30초 안팎
    for k, it in enumerate(makes, 1):
        label = f"물체 만드는 중 {k}/{len(makes)}"
        yield {"type": "stage", "name": label}
        try:
            _, pics = draw(it["prompt"], 1, seed + k)
            name = f"dobj_{uuid.uuid4().hex[:10]}.png"
            Image.open(io.BytesIO(pics[0])).convert("RGB").save(f"/comfyui/input/{name}")
            for kind, v, p in build(name, "fast", seed + k):
                if kind == "stage":
                    yield {"type": "stage", "name": f"{label}: {v}", "p": p}
                else:
                    glb = settle(v, True)[0] if engine_of("fast", None, ()) == "pixal" else v
            open(f"{d}/objects/{it['id']}.glb", "wb").write(meshopt(glb)[0])
        except Exception as e:  # 물체 하나가 실패해도 장면은 보낸다 (앱은 없는 파일을 건너뜀)
            yield {"type": "warn", "message": f"{it.get('prompt', '')}: {str(e)[:200]}"}
    files = sorted(os.path.relpath(os.path.join(r, f), d).replace(os.sep, "/") for r, _, fs in os.walk(d) for f in fs)
    yield {"type": "info", "secs": round(time.time() - t, 1), "files": files, **HOST}
    for rel in files:
        yield from parts("file", open(f"{d}/{rel}", "rb").read(), name=rel)
    shutil.rmtree(d, ignore_errors=True)


# ---- 미리 데우기 (2026-12-30) ---------------------------------------------------------------
# 새로 켜진 워커의 첫 3D 는 계산(H100 10초 남짓)보다 모델 올리기 · 첫 계산 준비가 길다. 앱을 열거나 사진을 고를 때 오는 warm 요청에 답한 뒤,
# 뒤에서 막대 하나를 실제로 만들어 본다. 진짜 일이 오면 바로 비켜 준다(올려 둔 모델은 남음).
HEAT = {"done": set(), "stop": False, "t": None}


def preheat(kinds):
    """kinds: images(글 -> 그림), model(사진 1장 -> 3D), views(여러 장 -> 3D). 한 워커에서 종류마다 한 번"""
    try:
        from PIL import ImageDraw
        im = Image.new("RGB", (512, 512), (205, 205, 205)); d = ImageDraw.Draw(im)  # 가느다란 막대: 표면이 좁아 계산이 짧음 (공은 2배 넘게 걸림)
        for r in range(26, 0, -1):
            o = (26 - r) // 3; c = (150 + 3 * (26 - r), 30 + 3 * (26 - r), 30 + 3 * (26 - r)); d.line((150 - o, 362 - o, 362 - o, 150 - o), c, 2 * r)
            for x, y in ((150 - o, 362 - o), (362 - o, 150 - o)):
                d.ellipse((x - r, y - r, x + r, y + r), c)
        im.save("/comfyui/input/dobj_heat.png")
        for k in kinds:
            if HEAT["stop"]:
                break
            if k in HEAT["done"]:
                continue
            for _ in [draw("a red toy ball", 1, 1)] if k == "images" else build("dobj_heat.png", "fast", 1, ["dobj_heat.png"] if k == "views" else ()):
                pass
            HEAT["done"].add(k)
    except Exception as e:  # 비켜 준 것(중단)도 여기로 온다
        print("preheat", str(e)[:200], flush=True)


_T0, _NEW = os.path.getmtime(__file__), {}


def handler(job):
    """볼륨의 handler.py 가 바뀌었으면 새 코드로 처리한다 (FlashBoot 로 되살아난 워커는 옛 코드를 메모리에 들고 있어서)"""
    m = os.path.getmtime(__file__)
    if m != _T0:
        if _NEW.get("m") != m:
            ns = {"__name__": "dobj_new", "__file__": __file__}
            exec(compile(open(__file__, encoding="utf-8").read(), __file__, "exec"), ns)
            _NEW.update(m=m, h=ns["_run"])
        yield from _NEW["h"](job)
    else:
        yield from _run(job)


def _run(job):
    inp = job.get("input") or {}
    mode = inp.get("mode", "warm")
    try:
        try:
            api("/system_stats")
        except Exception:
            yield {"type": "stage", "name": "서버 켜는 중 (처음 한 번, 1분 안팎)"}
        ready()
        if mode != "warm" and HEAT["t"] and HEAT["t"].is_alive():
            HEAT["stop"] = True; api("/interrupt", {})
        if mode == "warm":
            yield {"type": "ready", "cu130": os.path.exists(CU130), "rev": int(os.path.getmtime(__file__)), "heated": sorted(HEAT["done"]), **HOST}
            if not (HEAT["t"] and HEAT["t"].is_alive()):
                want = inp.get("heat") if isinstance(inp.get("heat"), list) else ["model", "views"]
                HEAT.update(stop=False, t=threading.Thread(target=preheat, args=([k for k in want if k in ("images", "model", "views")],), daemon=True)); HEAT["t"].start()
        elif mode == "images":
            yield from images(inp)
        elif mode == "model":
            yield from model(inp)
        elif mode == "scene":
            yield from scene(inp)
        else:
            raise ValueError(f"모르는 mode: {mode}")
        yield {"type": "end"}
    except Exception as e:
        yield {"type": "error", "message": str(e)[:500]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
