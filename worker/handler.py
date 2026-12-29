# Dominion Object 서버리스 워커 (RunPod). 글 -> 그림 후보 -> (고른 그림/사진) -> 텍스처 입힌 3D GLB, 그리고 글 -> 배경 장면
# 입력 {"mode":"warm"} | {"mode":"images","prompt":"...","count":4} | {"mode":"model","image":"<base64>","quality":"fast|high","pack":"meshopt"}
#      | {"mode":"scene","prompt":"...","quality":"fast|high"}
# 결과는 /stream 으로 조각조각 보낸다(한 조각 1MB 제한, /run 결과 10MB 제한 때문)
import runpod, json, time, os, io, re, sys, copy, base64, random, struct, uuid, shutil, subprocess, urllib.request
import websocket
from PIL import Image

C = "127.0.0.1:8188"
V = os.environ.get("DOBJ_DIR", "/runpod-volume/dobj")
WF = json.load(open(f"{V}/workflows.json", encoding="utf-8"))
READY = "/tmp/dobj_ready"
CU130 = "/tmp/dobj_cu130"  # start.sh 가 torch cu130 으로 바꿨을 때만 생김 (GPU 로 모양 정리가 빨라 고해상도 요철 굽기를 켠다)
GLTFPACK = f"{V}/bin/gltfpack"  # zeux/meshoptimizer gltfpack 1.3 (MIT)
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
QUALITY = {"fast": dict(res=1024, remesh=512, faces=150000, tex=2048, steps=(12, 12, 8, 8)),
           "high": dict(res=1536, remesh=768, faces=300000, tex=2048, steps=(12, 20, 12, 12))}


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


def build(name, quality, seed, views=(), faces=None, front=2.0):
    """/comfyui/input/<name> 그림 -> GLB. ('stage', 이름, 비율) 을 내보내다가 끝에 ('glb', bytes, 느린 단계)
    views: 같은 물체를 다른 쪽(뒤·옆)에서 찍은 사진 파일 이름들. faces: 면 수 (게임용으로 줄이거나 늘림, 요철은 노멀맵에 남음)"""
    q = QUALITY.get(quality, QUALITY["fast"])
    wf = copy.deepcopy(WF["model"])
    wf["122"]["inputs"]["image"] = name
    wf["94"]["inputs"]["target_resolution"] = q["res"]
    wf["241"]["inputs"]["resolution"] = q["remesh"]
    wf["186"]["inputs"]["target_face_count"] = max(2000, min(int(faces or q["faces"]), 1_000_000))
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
        wf["500"] = {"class_type": "RemeshMesh", "inputs": dict(wf["241"]["inputs"], resolution=q["res"], smooth_iters=2)}
        wf["224"]["inputs"]["high_poly"] = wf["233"]["inputs"]["high_poly"] = ["500", 0]
    for k, s in zip(("3", "18", "23", "12"), q["steps"]):
        wf[k]["inputs"]["steps"] = s; wf[k]["inputs"]["seed"] = seed + int(k)
    wf["322"]["inputs"]["filename_prefix"] = f"dobj/{name[:-4]}"
    for kind, v, p in run(wf, 1500):
        if kind == "stage":
            yield kind, v, p
        else:
            yield "glb", glb_jpeg(view(v["322"]["3d"][0])), p


def model(inp):
    raw = base64.b64decode(inp["image"].split(",")[-1])
    name = f"dobj_{uuid.uuid4().hex[:10]}.png"
    Image.open(io.BytesIO(raw)).convert("RGB").save(f"/comfyui/input/{name}")
    views = []
    for i, v in enumerate((inp.get("views") or [])[:3]):
        views.append(f"{name[:-4]}_v{i}.png")
        Image.open(io.BytesIO(base64.b64decode(v.split(",")[-1]))).convert("RGB").save(f"/comfyui/input/{views[-1]}")
    seed = int(inp.get("seed") or random.randrange(1, 2 ** 31)); t = time.time()
    for kind, v, p in build(name, inp.get("quality"), seed, views, inp.get("faces"), float(inp.get("front", 2.0))):
        if kind == "stage":
            yield {"type": "stage", "name": v, "p": p}
        else:
            glb, slow = v, p
    packed = False
    if inp.get("pack") == "meshopt":  # 새 앱만 요청함 (옛 앱은 풀기 도구가 없어 원본을 받음)
        glb, packed = meshopt(glb)
    n = (len(base64.b64encode(glb)) + 949_999) // 950_000
    yield {"type": "info", "bytes": len(glb), "secs": round(time.time() - t, 1), "parts": n, "pack": "meshopt" if packed else "",
           "slow": slow, "cu130": os.path.exists(CU130), **HOST}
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
                    glb = v
            open(f"{d}/objects/{it['id']}.glb", "wb").write(meshopt(glb)[0])
        except Exception as e:  # 물체 하나가 실패해도 장면은 보낸다 (앱은 없는 파일을 건너뜀)
            yield {"type": "warn", "message": f"{it.get('prompt', '')}: {str(e)[:200]}"}
    files = sorted(os.path.relpath(os.path.join(r, f), d).replace(os.sep, "/") for r, _, fs in os.walk(d) for f in fs)
    yield {"type": "info", "secs": round(time.time() - t, 1), "files": files, **HOST}
    for rel in files:
        yield from parts("file", open(f"{d}/{rel}", "rb").read(), name=rel)
    shutil.rmtree(d, ignore_errors=True)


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
        if mode == "warm":
            yield {"type": "ready", "cu130": os.path.exists(CU130), "rev": int(os.path.getmtime(__file__)), **HOST}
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
