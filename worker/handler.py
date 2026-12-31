# Dominion Object 서버리스 워커 (RunPod). 글 -> 그림 후보 -> (고른 그림/사진) -> 텍스처 입힌 3D GLB, 그리고 글 -> 배경 장면
# 입력 {"mode":"warm","heat":["images","model","views"]} | {"mode":"images","prompt":"...","count":4} | {"mode":"model","image":"<base64>","quality":"fast|high","pack":"meshopt"}
#      | {"mode":"scene","prompt":"...","quality":"fast|high"}
#      | model/fill 에 "fill":{"bottom":0.6,...},"fill_pet":"dog" 을 주면 잘린 사진의 모자란 쪽을 먼저 그려 채움
# 결과는 /stream 으로 조각조각 보낸다(한 조각 1MB 제한, /run 결과 10MB 제한 때문)
import math, runpod, json, time, os, io, re, sys, copy, glob, base64, random, struct, uuid, shutil, ctypes, queue, secrets, tempfile, subprocess, threading, http.server, urllib.request
from concurrent.futures import ThreadPoolExecutor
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
          "12": "색 입히는 중", "241": "면 정리 중", "196": "펼치는 중", "147": "텍스처 굽는 중", "801": "텍스처 굽는 중", "224": "요철 굽는 중", "322": "저장 중",
          "601": "배경 지우는 중", "611": "배경 지우는 중", "621": "배경 지우는 중"}  # 6x1: 옆·뒤 사진 (앞 사진보다 먼저 돌아서, 없으면 4초쯤 아무 표시가 없음)
# fill: 틈 메우기 (20 이면 털 인형에 바늘구멍이 수십 개, 3 이하면 컵 입구까지 막음). ao: 사진 색에 이미 명암이 있어 그늘 맵을 겹치지 않음. padding: 조각 사이 여백
_Q = dict(tex=2048, sign="solid", smooth=20, fill=5, ao=False, padding=8)
# 세밀화·색 걸음 수와 요철용 모양(hi)을 줄여도 정답 스캔과 견준 모양 오차가 같음 (2026-12-30, A40: 사진 1장 57 -> 41초, 3장 92 -> 57초, 오차 0.92 -> 0.94%)
_FAST = dict(_Q, res=1024, remesh=512, hi=512, faces=150000, steps=(12, 12, 5, 6))
# 고품질도 모양은 1024 로: 1536 은 정답 스캔 9개에서 모양 오차가 같은데(1.07%) 시간만 3~5배이고(통통한 물건은 A40 에서 5분) 색이 틀어지기도 함. 대신 사진을 4096 텍스처에 입혀(up) 글씨·무늬가 또렷함
QUALITY = {"fast": _FAST, "high": dict(_Q, res=1024, remesh=768, hi=1024, faces=300000, steps=(12, 12, 8, 8), up=2),
           "pro": dict(_FAST, faces=65000)}  # 장난감용 (펫스타웨이 본섭 한도: 삼각형 10만, 모양 4MB)
TUNE = {"res": int, "remesh": int, "faces": int, "tex": int, "padding": int, "segmenter": str, "ao": bool, "ao_samples": int, "ao_bias": float,
        "metal": bool, "normal": bool, "smooth": int, "steps": list, "jpeg": int, "sign": str, "fill": float, "tex_cfg": float, "engine": str, "paint": bool, "hard": float, "blur": float, "flat": float, "fov": float, "hi": int, "pick": int, "full": int, "up": int}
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
        time.sleep(0.1)
    raise RuntimeError("워커 준비 시간 초과")


def run(wf, limit=1200):
    """ComfyUI 에 넣고, 진행 상황을 ('stage', 이름, 비율) 로 내보내다가 끝나면 ('done', outputs)"""
    cid = uuid.uuid4().hex
    ws = websocket.create_connection(f"ws://{C}/ws?clientId={cid}", timeout=limit)
    pid = json.loads(api("/prompt", {"prompt": wf, "client_id": cid}))["prompt_id"]
    t = time.time(); cur, tn, took, said = None, t, {}, 0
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
                if time.time() - said > 0.8:  # 알림 하나 올리는 데 0.1초 넘게 걸림: 다 보내면 밀려서 끝난 것을 늦게 안다
                    said = time.time(); yield ("stage", STAGES[d["node"]], round(d["value"] / d["max"], 2))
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
        if i in imgs and data[:2] != b"\xff\xd8":  # 보통은 dobj_fix.py 가 이미 JPEG 로 넣어 둠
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
    a, b = (f"{tempfile.gettempdir()}/{uuid.uuid4().hex}.glb" for _ in range(2))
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
    """큰 파일을 300KB(base64) 조각으로 나눠 보낸다 (RunPod 한 조각 제한은 1MB). 먼 길은 처음 몇 번 왕복하는 동안 느려서, 잘게 나눠 여러 손이 받는 쪽이 0.6초 빠름"""
    b = base64.b64encode(data).decode(); step = 300_000; n = max(1, (len(b) + step - 1) // step)
    for i in range(n):
        yield {"type": kind, "i": i, "n": n, "data": b[i * step:(i + 1) * step], **extra}


def ahead(out):
    """만드는 일(out)은 뒤에서 쉬지 않고 하고, 여기서는 알림만 내보냄: 알림 하나를 올리는 0.1~0.3초 동안 다음 일이 멈춰 있지 않게. 밀린 진행 알림은 마지막 것만"""
    q = queue.Queue()

    def work():
        try:
            for x in out:
                q.put(x)
            q.put(None)
        except BaseException as e:
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not None:
        while isinstance(x, dict) and x.get("type") == "stage" and not q.empty():
            x = q.get()
        if x is None:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


NEAR = sys.__dict__.setdefault("_dobj_near", {})  # 열쇠 -> 그 작업이 내보낸 것(_Line), 0 -> 켜 둔 문. 볼륨의 새 코드를 읽어도(_NEW) 같은 문을 씀


class _Line(threading.Condition):
    """한 작업이 앱에 내보낼 것들. 앱이 여러 줄로 이으면 줄마다 다음 것을 하나씩 집어 감"""
    def __init__(self):
        super().__init__(); self.out, self.next, self.end = [], 0, False

    def put(self, x=None):  # None: 끝
        with self:
            self.end = x is None; self.out += [] if self.end else [json.dumps(x).encode() + b"\n"]; self.notify_all()

    def take(self):
        with self:
            self.wait_for(lambda: self.next < len(self.out) or self.end); self.next += 1; return self.next - 1


class _Near(http.server.BaseHTTPRequestHandler):
    """앱이 결과를 워커에서 바로 받는 문 (템플릿에 열어 둔 8189/http). 주소에 작업마다 새로 만드는 열쇠가 있어야 함. 한 줄에 하나(JSON)씩 되는 대로 흘려보냄.
    열에 한 번쯤 연결 하나가 몇 초씩 막혀서 앱이 세 줄로 받는다: 제 몫을 다 보낸 줄은 다른 줄의 몫도 한 번 더 보냄 (다 받은 앱은 그 전에 끊음)"""
    protocol_version, timeout, disable_nagle_algorithm = "HTTP/1.1", 60, True

    def do_GET(self):
        key, _, no = self.path.strip("/").partition("?"); q = NEAR.get(key); self.send_response(200 if q else 404)
        for h in (("Access-Control-Allow-Origin", "*"), ("Cache-Control", "no-store, no-transform"), ("Content-Type", "application/octet-stream"), ("Transfer-Encoding", "chunked")):
            self.send_header(*h)
        self.end_headers(); mine = set(); put = lambda x: self.wfile.write(b"%x\r\n%b\r\n" % (len(x), x))
        while q and (i := q.take()) < len(q.out):
            mine.add(i); put(q.out[i])
        for i in sorted(set(range(len(q.out) if q else 0)) - mine, reverse=no == "1"):
            put(q.out[i])
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, *a):
        pass


def near():
    """-> (열쇠, 내보낼 줄). 문을 못 열면 (None, None): RunPod 을 거치는 길로만 감"""
    try:
        if 0 not in NEAR:
            s = http.server.ThreadingHTTPServer(("0.0.0.0", 8189), _Near); s.handle_error = lambda *a: None; threading.Thread(target=s.serve_forever, daemon=True).start(); NEAR[0] = s
        k = secrets.token_urlsafe(24); NEAR[k] = _Line(); return k, NEAR[k]
    except Exception as e:
        print("near", str(e)[:200], flush=True); return None, None


def at_once(job, make):
    """파일 조각(glb · file)과 그림(image)은 나오는 대로 뒤에서 여러 개를 동시에 올린다: SDK 는 하나를 다 올린 뒤에야 다음 것을 받아서 조각(1MB)마다 0.7초씩 걸림.
    make(send): 만드는 일. 만드는 도중에 다 된 파일은 다른 줄에서 send(조각) 으로 먼저 보낼 수 있음. 못 올린 조각은 하던 대로 하나씩 내보낸다. 받는 쪽은 조각 번호(i)로 맞추므로 순서가 섞이거나 겹쳐도 됨.
    앱이 부탁하면(near) 워커에서 바로도 받게 문 주소를 알려 줌: RunPod 에 맡겼다 찾아가는 1~3초가 없어짐. 가끔 막히는 길이라 두 길로 다 보내고 앱이 먼저 온 것을 씀"""
    big, ex = [], ThreadPoolExecutor(16); key, line = near() if job["input"].get("near") else (None, None)

    def up(x):  # SDK 의 stream_result 와 같은 요청
        try:
            from runpod.http_client import get_auth_header
            from runpod.serverless.modules.rp_http import JOB_STREAM_URL
            url = JOB_STREAM_URL.replace("$ID", job["id"]) + "&isStream=false"; head = {**get_auth_header(), "charset": "utf-8", "Content-Type": "application/x-www-form-urlencoded", "X-Request-ID": job["id"]}
            with urllib.request.urlopen(urllib.request.Request(url, json.dumps({"output": x}, ensure_ascii=False).encode(), head), timeout=60) as r:
                return r.status == 200
        except Exception as e:
            print("at_once", str(e)[:200], flush=True); return False
    def send(x, put=True):
        if put:
            big.append((x, ex.submit(up, x)))
        if line:
            line.put(x)
    if line:
        yield {"type": "near", "url": f"https://{os.environ.get('RUNPOD_POD_ID')}-8189.proxy.runpod.net/{key}"}
    try:
        for x in make(send):
            if x.get("type") in ("glb", "file", "image"):
                send(x)
            else:
                if x.get("type") == "info":
                    send(x, False)
                yield x
        yield from [x for x, ok in big if not ok.result()]
    finally:
        ex.shutdown(wait=False); NEAR.pop(key, None)
        if line:
            line.put()


def english(text, seed):
    """한글이 있으면 먼저 짧게 직역한다. 4B 모델이 한 번에 늘려 쓰면 '말 조각상'을 사자로, '밤 모양'을 밤하늘로 읽는다
    (시험 20개: 바로 늘리기 10개 맞음 -> 먼저 직역 16개 맞음, +1초)"""
    if not re.search("[\uac00-\ud7a3]", text):
        return text
    out = llm(TR + text, seed, 80) or ""
    en = re.sub("[\u3000-\u9fff\uac00-\ud7a3]+", "", next((l for l in out.splitlines() if l.strip()), "")).strip(" ,.")
    return en or text


def draw(text, n, seed):
    """글 -> 그림 n 장. (늘린 영어 글, [그림 bytes], 느린 단계)"""
    wf = copy.deepcopy(WF["images"])
    wf["90"]["inputs"]["prompt"] = EXPAND + english(text, seed)
    wf["90"]["inputs"]["sampling_mode.seed"] = seed
    wf["57:3"]["inputs"]["seed"] = seed
    wf["57:13"]["inputs"]["batch_size"] = n
    for kind, v, slow in run(wf, 600):
        if kind == "done":
            return v["91"]["text"][0], [view(f) for f in v["9"]["images"]], slow


def images(inp):
    text = str(inp.get("prompt", "")).strip()[:500]
    if not text:
        raise ValueError("prompt 가 비었습니다")
    n = max(1, min(4, int(inp.get("count", 4)))); seed = int(inp.get("seed") or random.randrange(1, 2 ** 31))
    yield {"type": "stage", "name": "그림 그리는 중"}
    t = time.time(); text2, pics, slow = draw(text, n, seed)
    yield {"type": "prompt", "text": text2, "seed": seed, "secs": round(time.time() - t, 1), "slow": slow}
    yield from _pp_threads(lambda x: {"type": "image", "i": x[0], "n": len(pics), "jpg": base64.b64encode(jpeg(x[1])).decode()}, enumerate(pics))


# ---- 잘린 사진 채우기 (2026-12-31 펫스타웨이 노을 언덕) --------------------------------------------
# 반려동물 사진이 가슴·다리에서 잘려 있으면 3D 가 반신(바닥이 납작하게 잘린 모양)으로 나온다. 모자란 쪽만 늘려 그림 모델(Z-Image-Turbo, 글→그림과 같은 것)로
# 그 부분만 그리고(SetLatentNoiseMask, 원 사진 쪽은 걸음마다 원래 것으로 되돌림), 원 사진 픽셀은 다시 그대로 덮는다(경계 24px 만 섞음). 새 모델 없음

def fill(b, sides, text, seed):
    """사진(base64) + 늘릴 비율 {top,bottom,left,right}(원 크기 대비 0~1) -> (채운 JPEG bytes, 늘린 배율)"""
    from PIL import ImageFilter, ImageChops
    im = Image.open(io.BytesIO(base64.b64decode(b.split(",")[-1]))).convert("RGB"); w, h = im.size
    p = {k: max(0., min(1., float((sides or {}).get(k) or 0))) for k in ("top", "bottom", "left", "right")}
    W0, H0 = w * (1 + p["left"] + p["right"]), h * (1 + p["top"] + p["bottom"]); k = math.sqrt(1048576 / (W0 * H0))  # 그림 모델이 잘 그리는 1M 화소
    W, H = max(256, round(W0 * k / 16) * 16), max(256, round(H0 * k / 16) * 16); iw, ih = round(w * k), round(h * k)
    x0, y0 = round(p["left"] * w * k), round(p["top"] * h * k); x0, y0 = min(x0, W - iw), min(y0, H - ih)
    src = Image.new("RGB", (W, H), (128, 128, 128)); src.paste(im.resize((iw, ih), Image.LANCZOS), (x0, y0))
    def keep(d):  # 원 사진을 쓸 곳: 늘린 쪽 가장자리는 d px 안쪽부터 (그 띠는 새로 그려 경계를 잇음)
        m = Image.new("L", (W, H), 0); m.paste(255, (x0 + d * (p["left"] > 0), y0 + d * (p["top"] > 0), x0 + iw - d * (p["right"] > 0), y0 + ih - d * (p["bottom"] > 0))); return m
    B = max(32, round(min(iw, ih) * .08))  # 경계 띠: 이 폭만큼 원 사진 안쪽까지 다시 그려 이어 그리게 하고, 그 띠 안에서 천천히 원 사진으로 넘어감
    stem = f"dobj_{uuid.uuid4().hex[:10]}_fill"; rgba = src.copy(); rgba.putalpha(keep(B)); rgba.save(f"/comfyui/input/{stem}.png", compress_level=1)
    wf = copy.deepcopy(WF["images"])
    for i in ("90", "91", "57:13"):
        wf.pop(i, None)
    wf["57:27"]["inputs"]["text"] = text
    wf["f1"] = {"class_type": "LoadImage", "inputs": {"image": stem + ".png"}}             # 투명한 곳이 MASK(1)
    wf["f2"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["f1", 0], "vae": ["57:29", 0]}}
    wf["f3"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["f2", 0], "mask": ["f1", 1]}}
    wf["57:3"]["inputs"].update(latent_image=["f3", 0], seed=seed)
    for kind, v, *_ in run(wf, 600):
        if kind == "done":
            gen = Image.open(io.BytesIO(view(v["9"]["images"][0]))).convert("RGB").resize((W, H), Image.LANCZOS)
    # 색 잇기: 경계 띠에서 원 사진과 새 그림의 밝기·색 차이(뚭갠 것)를 재서 새 그림에 더하되, 원 사진에서 멀어질수록 없앤다.
    # 그러면 털 색·조명이 경계에서 끊기지 않고 이어짐. 넘어가는 것도 띠 폭 전체에 걸쳐 고르게(매끄러운 계단)
    import numpy as np
    from scipy.ndimage import gaussian_filter, distance_transform_edt
    f32 = np.float32; S, G = np.asarray(src, f32), np.asarray(gen, f32); inside = np.asarray(keep(0)) > 0
    band = inside & ~(np.asarray(keep(B)) > 0); s = B * .75
    g = lambda x: gaussian_filter(x[::4, ::4], s / 4, truncate=12)  # 넓게 퍼져 늘린 쪽 깊이까지 닿게. 느린 변화라 1/4 로 재고 키움(6초 -> 0.3초)
    d = np.stack([g((S[..., c] - G[..., c]) * band) for c in range(3)], -1) / (g(band.astype(f32))[..., None] + 1e-6)
    D = np.asarray(Image.fromarray(np.clip(d + 128, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), f32) - 128
    out_d = distance_transform_edt(~inside).astype(f32); fade = np.exp(-out_d / (B * 2.5))[..., None]
    G = G + D * np.where(inside[..., None], 1, fade)
    t = np.clip(distance_transform_edt(inside).astype(f32) / B, 0, 1); a = (t * t * (3 - 2 * t))[..., None]   # 띠 안에서 0 -> 1 부드럽게
    a = np.where(inside[..., None], a, 0); mixed = S * a + G * (1 - a)
    out = io.BytesIO(); Image.fromarray(np.clip(mixed + .5, 0, 255).astype(np.uint8)).save(out, "JPEG", quality=94)
    return out.getvalue(), math.hypot(W, H) / math.hypot(iw, ih)


FILL_TEXT = ("A realistic photo of the same {pet}, the whole body fully visible from head to tail, all legs and paws complete, "
             "standing naturally on the ground, same fur colors and markings, the same background and lighting continuing, nothing cropped")


def fill_in(inp):
    """inp.fill 이 있으면 사진을 채워 바꿔 둔다(model 모드 앞에서). 화각(f35)도 늘린 만큼 넓힘"""
    f = inp.get("fill")
    if not isinstance(f, dict) or not any(f.get(k) for k in ("top", "bottom", "left", "right")):
        return None
    pet = re.sub(r"[^A-Za-z ,'-]", "", str(inp.get("fill_pet") or "pet"))[:60] or "pet"
    t = time.time(); jpg, s = fill(inp["image"], f, FILL_TEXT.format(pet=pet), int(inp.get("seed") or random.randrange(1, 2 ** 31)))
    inp["image"] = base64.b64encode(jpg).decode()
    if isinstance(inp.get("f35"), (int, float)) and inp["f35"]:
        inp["f35"] = inp["f35"] / s
    return {"type": "filled", "secs": round(time.time() - t, 1), "jpg": base64.b64encode(jpeg(jpg, 80)).decode()}


# ---- 사진 맞춰 입히기 (2026-12-30) ---------------------------------------------------------
# 사진 1장(Pixal3D)은 모양이 앞 사진과 픽셀까지 맞지만, 여러 장(TRELLIS)은 모양이 더 정확한 대신 눈·글씨 같은 잔무늬가 뭉개지고 사진마다 어디서 찍었는지도 모른다.
# 그래서 사진마다 1) 어느 쪽인지 찾고(_pv_find) 2) 카메라를 맞추고(_pv_camera) 3) 남은 어긋남만큼 사진을 부드럽게 휘어(_pv_bend) 보이는 면에 사진 색을 그대로 입힌다(photo_paint).
# 정답 3D 스캔 22개(사진 66장)로 잰 값: 카메라 오차 앞 사진 평균 3.0도 · 다른 사진 5.7도, 앞뒤를 뒤집은 것 0장, 일부러 넣은 다른 물건 사진 44장은 모두 걸러짐. 확실하지 않은 사진(ok 아님)은 안 입히고 만들어진 색을 둔다.
# 칸마다 도는 무거운 부분은 native/paint.c (볼륨의 bin/paint.so) 가 맡는다: numpy 로 6초 걸리던 것이 2초 안쪽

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


def _og_sal(I, M):
    import numpy as np
    a = I[M]; med = np.median(a, 0); ch = I / (I.sum(2, keepdims=True) + 1); cm = med / (med.sum() + 1)
    d = np.abs(ch - cm).sum(2) * 3 + np.abs(I - med).mean(2) / 255 * 0.5; d[~M] = 0
    from numpy.lib.stride_tricks import sliding_window_view as sw
    return sw(np.pad(d, 2, mode="edge"), (5, 5)).mean(axis=(2, 3))


def rotate_glb(b, q):
    """GLB 뿌리에 회전 노드(쿼터니언 x y z w)를 씌움 (바이너리 덩어리는 그대로)"""
    jl = struct.unpack_from("<I", b, 12)[0]; j = json.loads(b[20:20 + jl]); rest = b[20 + jl:]
    sc = j["scenes"][j.get("scene", 0)]; j["nodes"].append({"name": "dobj-face-front", "rotation": q, "children": sc["nodes"]})
    sc["nodes"] = [len(j["nodes"]) - 1]
    js = json.dumps(j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    return struct.pack("<III", 0x46546C67, 2, 20 + len(js) + len(rest)) + struct.pack("<II", len(js), 0x4E4F534A) + js + rest


def _pp_threads(work, items):
    with ThreadPoolExecutor(max(1, min(12, int(os.environ.get("DOBJ_CPUS") or 8)))) as ex:
        return list(ex.map(work, items))


def _pp_smooth(x, a, b):
    import numpy as np
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


class _PvView(ctypes.Structure):  # native/paint.c 의 View 와 같은 순서
    _fields_ = [(k, ctypes.c_void_p) for k in ("Z", "trust", "pic", "warp", "face")] + [(k, ctypes.c_int32) for k in ("R", "S", "W")] + [("A", ctypes.c_float * 9)] + [(k, ctypes.c_float) for k in ("d", "f", "cx", "cy", "prio")] + [("gain", ctypes.c_float * 3)]


def _pv_c(name, *a, rows=0):
    """native/paint.c 의 함수를 부름 (배열은 float32 · int32 이어진 것만). rows 가 있으면 그만큼의 줄을 나눠 동시에: 인자 "rows" 자리에 시작·끝 줄이 들어감"""
    import numpy as np
    if not hasattr(_pv_c, "lib"):
        assert os.name == "nt" or " avx2 " in open("/proc/cpuinfo").read(), "CPU 에 AVX2 가 없음"  # 없는 기계에서 부르면 서버가 통째로 죽음: 색 입히기만 건너뛰게
        h, p = tempfile.mkstemp("-paint.so"); os.close(h); shutil.copyfile(f"{V}/bin/paint.{'dll' if os.name == 'nt' else 'so'}", p); c = ctypes.CDLL(p); c.bake.restype = ctypes.c_int64; _pv_c.lib = c  # 배포하며 볼륨의 파일을 바꿔도 돌던 워커가 죽지 않게 복사본을 염
    assert all(x.flags.c_contiguous for x in a if isinstance(x, np.ndarray)), name
    f = getattr(_pv_c.lib, name); q = [ctypes.c_void_p(x.ctypes.data) if isinstance(x, np.ndarray) else ctypes.c_float(x) if isinstance(x, (float, np.floating)) else x for x in a]  # a 를 그대로 쥐고 있어야 함: 그 자리에서 만들어 넘긴 배열이 계산 도중에 풀림
    if not rows:
        return f(*q)
    i = q.index("rows"); cut = np.linspace(0, rows, 25).astype(int).tolist(); return _pp_threads(lambda k: f(*q[:i], *cut[k:k + 2], *q[i + 1:]), range(24))


def _pp_sample(I, u, v):
    """그림 I (float32) 를 칸 번호 (u, v) 에서 부드럽게 읽음 (칸 가운데가 정수)"""
    import numpy as np
    c = I.shape[2] if I.ndim == 3 else 1; I, u, v = (np.ascontiguousarray(x, np.float32) for x in (I, u, v)); o = np.empty((len(u), c), np.float32); _pv_c("sample", I, *I.shape[:2], c, u, v, ctypes.c_int64(len(u)), o); return o if I.ndim == 3 else o[:, 0]


def _pv_mesh(glb):
    """우리가 만든 GLB(그물 하나) -> 자리 P (Q: 가운데 0, 긴 변 1 로 옮긴 것), 법선 N, 펼친 자리 UV, 면 F, 바탕색 tex, 요철 nm (그림 번호도)"""
    import numpy as np
    j, b = _og_glb(glb); pr = j["meshes"][0]["primitives"][0]; mat = j["materials"][pr.get("material", 0)]; P, N, UV = (_og_acc(j, b, pr["attributes"][k]).astype(np.float32) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))

    def pic(t):
        k = j["textures"][t["index"]]["source"]; v = j["bufferViews"][j["images"][k]["bufferView"]]; o = v.get("byteOffset", 0); return k, np.asarray(Image.open(io.BytesIO(b[o:o + v["byteLength"]])).convert("RGB"), np.float32)
    (kt, tex), (kn, nm) = _pp_threads(lambda t: pic(t) if t else (None, None), [mat["pbrMetallicRoughness"]["baseColorTexture"], mat.get("normalTexture")])
    return dict(P=P, N=N, UV=UV, F=_og_acc(j, b, pr["indices"]).reshape(-1, 3).astype(np.int32), tex=tex, kt=kt, nm=nm if nm is not None and nm.shape == tex.shape else None, kn=kn, km=glb_pics(glb)[2], Q=(P - (P.min(0) + P.max(0)) / 2) / np.ptp(P, 0).max())


def _pv_points(m, n=60000):
    """면적에 고르게 뿌린 점 (가운데 0, 가장 긴 변 1) 과 바탕색"""
    import numpy as np
    P, F, r = m["Q"], m["F"], np.random.default_rng(0); a = np.cumsum(np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1), dtype=np.float64); f = F[np.minimum(np.searchsorted(a, (np.arange(n) + r.random(n)) / n * a[-1]), len(F) - 1)]
    s, v = np.sqrt(r.random(n)), r.random(n); w = np.stack([1 - s, s * (1 - v), s * v], 1).astype(np.float32); mix = lambda A: (A[f] * w[..., None]).sum(1); u = mix(m["UV"]); H, W = m["tex"].shape[:2]
    return mix(P), m["tex"][np.clip((u[:, 1] * H).astype(int), 0, H - 1), np.clip((u[:, 0] * W).astype(int), 0, W - 1)]


def _pv_small(I, n):
    """정사각형 그림을 n 칸으로 줄임 (칸 평균)"""
    import numpy as np
    S = I.shape[0]
    if S == n:
        return I
    I = np.ascontiguousarray(I, np.float32); o = np.empty((n, n) + I.shape[2:], np.float32); _pv_c("shrink", I, S, S // n, I.shape[2] if I.ndim == 3 else 1, "rows", o, rows=n); return o


def _pv_blur(I, s, cut=4.):
    """흐리기 (scipy gaussian_filter 와 같은 값, 정사각형 그림만)"""
    import numpy as np
    I = np.ascontiguousarray(I, np.float32); o = np.empty_like(I); _pv_c("blur", I, len(I), I.shape[2] if I.ndim == 3 else 1, float(s), float(cut), o); return o


def _pv_axes(yaw, pitch):
    import numpy as np
    c, s, a, b = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch); return np.array([[1, 0, 0], [0, a, -b], [0, b, a]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _pv_find(P, C, pics, N=32, steps=36):
    """사진마다 어느 쪽에서 찍었나: 36 방향 x 기울기 4가지 그림과 견줌(겹침 + 눈에 띄는 무늬 자리 + 색).
    돌려줌: 사진마다 [(점수, 방향, 기울기, 밝힐 배율) 1등, 40도 넘게 떨어진 것 중 1등]"""
    import numpy as np
    A = np.array([(2 * math.pi * k / steps, math.radians(p)) for k in range(steps) for p in (0, 15, 30, 45)], np.float32); V = np.empty((len(A), N, N, 4), np.float32); _pv_c("turns", P, C, len(P), A, N, "rows", V, rows=len(A))
    I1, M1 = V[..., :3], V[..., 3] > 0; S1 = np.stack([_og_sal(i, m) for i, m in zip(I1, M1)])[..., None]; add = lambda x: x.sum((1, 2)); lum = lambda I, B: add(I @ np.array([.2126, .7152, .0722], np.float32) * B) / np.maximum(add(B), 1) + 24; out = []

    def corr(a, b, u):  # u 칸 안에서 채널마다 평균을 뺀 상관
        n = add(u); a, b = ((x - (add(x * u) / n)[:, None, None]) * u for x in (a[None], b)); return add(a * b).sum(1) / (np.sqrt(add(a * a).sum(1) * add(b * b).sum(1)) + 1e-6)
    for c, m in pics:
        I0, M0 = _og_fit(c, m > .5, N); U, B = M0 | M1, M0 & M1; u = U[..., None].astype(np.float32); e = -2 * add(B) / add(U) - .5 * corr(_og_sal(I0, M0)[..., None], S1, u) - .5 * corr(I0, I1, u)
        r = sorted(zip(e.tolist(), *A.T.tolist(), (lum(I0, B) / lum(I1, B)).tolist())); out.append([r[0], next(x for x in r if abs((x[1] - r[0][1] + math.pi) % (2 * math.pi) - math.pi) > .7)])
    return out


def _pv_move(c, w):
    """카메라를 조금 움직임: 회전 3, 크기, 자리 2, 거리"""
    import numpy as np
    R, D, f, cx, cy = c; r = np.asarray(w[:3]) * .04; a = float(np.linalg.norm(r)); x, y, z = r / max(a, 1e-12); K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); D2 = D * math.exp(w[6] * .25)
    return (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ R, D2, f * math.exp(w[3] * .02) * D2 / D, cx + w[4] * .01, cy + w[5] * .01


def _pv_camera(P, C, pic, mask, starts, N=64, hold=False):
    """사진과 가장 잘 겹치는 카메라 (축 R, 거리 D, 초점 f, 가운데 cx cy; 사진 한 변이 1). 흐린 윤곽과 흐린 색을 함께 맞추는 가우스-뉴턴. starts: 시작할 축들. hold: 축은 그대로 두고 나머지만 맞춤
    돌려줌: (남은 차이, 카메라, 세로축으로 40도 돌렸을 때 나빠지는 정도: 0 에 가까우면 어느 쪽인지 알 수 없는 물건)"""
    import numpy as np
    M0 = _pv_small(mask, N); C0 = _pv_small(pic * mask[..., None], N); ys, xs = np.nonzero(M0 > .5); mid = ((xs.min() + xs.max() + 1) / 2 / N, (ys.min() + ys.max() + 1) / 2 / N); size = max(np.ptp(xs), np.ptp(ys)) / N; T0 = np.dstack([C0, M0]); E = np.vstack([np.eye(7), -np.eye(7)])

    def look(R, D=2.2):  # 이 방향에서 사진의 물건 네모에 꽉 차게
        q = P @ R.T; w = 1 / (D - q[:, 2]); x, y = q[:, 0] * w, -q[:, 1] * w; f = size / max(np.ptp(x), np.ptp(y)); return R, D, f, mid[0] - f * (x.min() + x.max()) / 2, mid[1] - f * (y.min() + y.max()) / 2

    def gap(cs, s):  # 카메라마다: s 만큼 흐린 그림끼리의 차이 (윤곽 N*N, 색 N*N*3)
        o = np.empty((len(cs), N * N * 4), np.float32); _pv_c("gaps", P, C, len(P), np.array([[*c[0].ravel(), *c[1:]] for c in cs], np.float32), len(cs), N, float(s), _pv_blur(T0, s, 2.5), o); return o
    best = None; turn = 1e9 if hold else .1
    for R in starts:
        c = look(R); lam = .1
        for s, n, h in ((2., 3, 1.), (1.2, 3, .5)) if hold else ((3.5, 5, 1.), (2., 5, 1.), (1.2, 4, .5)):
            r = gap([c], s)[0]; e = float((r * r).sum())
            for _ in range(n):
                J = gap([_pv_move(c, v * h) for v in E], s); J = (J[:7] - J[7:]) / (2 * h); A = np.einsum("ik,jk->ij", J, J); b = np.einsum("ik,k->i", J, r); e0 = e
                for _ in range(4):
                    w = np.linalg.solve(A + np.diag([turn, turn, turn, .05, .05, .05, 1.5]) + lam * np.diag(np.diag(A)), -b).clip(-3, 3); c2 = _pv_move(c, w); r2 = gap([c2], s)[0]; e2 = float((r2 * r2).sum())
                    if e2 < e:
                        c, r, e, lam = c2, r2, e2, max(lam / 4, 1e-3); break
                    lam *= 4
                if e > e0 * .998:
                    break
        if best is None or e < best[0]:
            best = (e, c)
    e, c = best; g = (gap([c] + [look(c[0] @ _pv_axes(math.radians(a), 0), c[1]) for a in (-40, 40)], 1.5) ** 2).sum(1) / M0.sum(); return e, c, float(g[1:].min() - g[0])


def _pv_same(G, Z, c, k):
    """휘지 않고 겹쳤을 때 잔무늬가 맞는 정도 (넓은 밝기 차이를 뺀 상관, 128 칸 + 64 칸)"""
    import numpy as np
    s = (np.isfinite(Z) & (k > .5)).astype(np.float32); L = np.array([.2126, .7152, .0722], np.float32); o = 0
    for n in (128, 64):
        q = _pv_small(s, n) > .9; w = _pv_blur(q.astype(np.float32), 6 * n / 64); hi = lambda I: (lambda a: _pv_blur(a - _pv_blur(a * q, 6 * n / 64) / np.maximum(w, .05), 1)[q])(np.log(_pv_small(I @ L, n) + 24)); o += float(np.nan_to_num(np.corrcoef(hi(G), hi(c))[0, 1]))
    return o


def _pv_bend(G, Mg, C, Mc, lam=3., levels=(4, 2)):
    """모델 그림 G 의 칸 x 가 사진 C 의 x + w(x) 와 같은 곳이 되게 하는 부드러운 어긋남 w (칸). 안쪽은 색, 가장자리는 윤곽까지 거리로 맞춤. 돌려줌: w, 무늬가 맞는 정도(상관), 겹침"""
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    W = None; blur = _pv_blur; near = lambda m: tuple(distance_transform_edt(m, return_distances=False, return_indices=True))
    for lv in levels:
        n = G.shape[0] // lv; mg, mc = _pv_small(Mg, n), _pv_small(Mc, n); on = blur((mg > .5).astype(np.float32), 1) > .02; o1 = on[..., None].astype(np.float32); g, c = (blur((_pv_small(I * M[..., None], n) / np.maximum(m, .05)[..., None])[near(m <= .5)], 1) for I, M, m in ((G, Mg, mg), (C, Mc, mc)))  # 바깥은 가장 가까운 물체 색으로
        zg, zc = (np.clip(distance_transform_edt(m > .5) - distance_transform_edt(m <= .5), -6, 6) for m in (mg, mc)); W = np.zeros((n, n, 2), np.float32) if W is None else blur(np.repeat(np.repeat(W, last // lv, 0), last // lv, 1) * (last / lv), 1); last = lv
        yy, xx = np.mgrid[:n, :n].astype(np.float32); rim = np.exp(-(zg / 3) ** 2); D = np.dstack([c, np.gradient(c, axis=1), np.gradient(c, axis=0), zc, np.gradient(zc, axis=1), np.gradient(zc, axis=0)])

        def lap(f):  # 물체 안 이웃끼리의 차이
            o = np.zeros_like(f); d = (f[:, 1:] - f[:, :-1]) * (on[:, :-1] & on[:, 1:])[..., None]; o[:, :-1] -= d; o[:, 1:] += d; d = (f[1:] - f[:-1]) * (on[:-1] & on[1:])[..., None]; o[:-1] -= d; o[1:] += d; return o
        for _ in range(5):
            q = _pp_sample(D, (xx + W[..., 0]).ravel(), (yy + W[..., 1]).ravel()).reshape(n, n, 12); cw, dx, dy, z, zx, zy = q[..., :3], q[..., 3:6] / 40, q[..., 6:9] / 40, q[..., 9], q[..., 10] / 2, q[..., 11] / 2
            t = blur(np.dstack([(np.log(cw + 24) - np.log(g + 24)) * o1, o1]), n / 14); r = (cw + 24 - (g + 24) * np.exp(t[..., :3] / np.maximum(t[..., 3:], .05))) / 40; rz = (z - zg) / 2; w = o1 * .4 / np.sqrt(r * r + .0225); wz = on * rim / np.sqrt(rz * rz + .09)  # 넓은 밝기 차이는 빼고 견줌
            a = (w * dx * dx).sum(2) + wz * zx * zx; b = (w * dy * dy).sum(2) + wz * zy * zy; m = (w * dx * dy).sum(2) + wz * zx * zy; k = -np.stack([(w * dx * r).sum(2) + wz * zx * rz, (w * dy * r).sum(2) + wz * zy * rz], -1) - lam * lap(W); x = np.empty((n, n, 2), np.float32); a, b, m, k = (np.ascontiguousarray(g, np.float32) for g in (a, b, m, k)); _pv_c("relax", a, b, m, on, float(lam), n, 60, k, x)
            W = (W + x.clip(-3, 3)) * o1; W *= np.minimum(1, .06 * n / np.maximum(np.linalg.norm(W, axis=2, keepdims=True), 1e-6))
    at = lambda I: _pv_small(_pp_sample(I, (xx + W[..., 0]).ravel(), (yy + W[..., 1]).ravel()).reshape(n, n), 64); L = np.array([.2126, .7152, .0722], np.float32); mw, mg = at(mc), _pv_small(mg, 64); s = mg > .5  # 점수는 늘 64 칸에서
    hi = lambda l: blur(l - blur(l * s, 6) / np.maximum(blur(s.astype(np.float32), 6), .05), 1)[s]
    return W[near(~on)], float(np.nan_to_num(np.corrcoef(hi(np.log(_pv_small(g @ L, 64) + 24)), hi(np.log(at(c @ L) + 24)))[0, 1])), float(np.minimum(mw, mg).sum() / np.maximum(mw, mg).sum())


def _pv_refit(cam, Z, w):
    """어긋남 w 가 가리키는 곳에 모델이 오도록 카메라를 다시 맞춤: 물건 전체가 같이 움직이는 몫은 카메라가, 나머지만 휘기가 맡게 (각도 오차 앞 3.5 -> 2.9도, 다른 사진 6.4 -> 5.4도)"""
    import numpy as np
    A, D, f, cx, cy = cam; n = len(Z); v, u = np.nonzero(np.isfinite(Z)); k = (u + v * 2) % 5 == 0; u, v = u[k], v[k]; z = Z[v, u]; X = np.stack([((u + .5) / n - cx) * z / f, (cy - (v + .5) / n) * z / f, D - z], 1) @ A; q = n / len(w); t = (np.stack([u, v], 1) + .5 + _pp_sample(w, (u + .5) / q - .5, (v + .5) / q - .5) * q) / n; done = np.zeros(7); P = np.diag([1e-6] * 6 + [.3])

    def at(c):
        p = X @ c[0].T; k = c[2] / (c[1] - p[:, 2]); return np.stack([c[3] + p[:, 0] * k, c[4] - p[:, 1] * k], 1)
    for _ in range(6):
        r = (at(cam) - t) * 100; g = 1 / (1 + (r * r).sum(1) / .64); J = np.stack([(at(_pv_move(cam, np.eye(7)[i] * .5)) - at(_pv_move(cam, np.eye(7)[i] * -.5))) * 100 for i in range(7)], 2); S = P * g.sum() + 1e-9 * np.eye(7)
        d = np.linalg.solve(np.einsum("nki,nkj,n->ij", J, J, g) + S, -np.einsum("nki,nk,n->i", J, r, g) - S @ done).clip(-3, 3); done += d; cam = _pv_move(cam, d)
        if np.abs(d).max() < .02:
            break
    return cam


def _pv_draw(m, cam, R):
    """그물을 카메라로 그림: 바탕색, 깊이(빈 곳은 inf)"""
    import numpy as np
    f32 = np.float32; A, D, f, cx, cy = cam; q = m["Q"] @ A.T.astype(f32); z = f32(D) - q[:, 2]; k = f32(f * R) / z; tex = m["tex"]
    xy = np.stack([f32(cx * R) + q[:, 0] * k, f32(cy * R) - q[:, 1] * k], 1); G, Z, T = np.empty((R, R, 3), f32), np.full((R, R), np.inf, f32), np.full((R, R), -1, np.int32); _pv_c("draw", xy, z, m["UV"], m["F"], len(m["F"]), tex, *tex.shape[:2], R, "rows", G, Z, T, rows=R); return G, Z


def _pv_carry(a, done):
    """사진 a 쪽에서 본 모델 그림에, 이미 맞춘 사진들이 본 자리를 그 사진 색으로 바꿔 넣음 (입·무늬 선이 사진끼리 이어지게)"""
    import numpy as np
    A, D, f, cx, cy = a["cam"]; G, Z = a["G"].copy(), a["Z"]; N = len(Z); on = np.isfinite(Z); v, u = np.nonzero(on); z = Z[on]; f32 = np.float32
    p = np.full((N, N, 3), np.nan, f32); p[on] = np.stack([((u + .5) / N - cx) * z / f, (cy - (v + .5) / N) * z / f, D - z], 1) @ A; n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))[on]; p = p[on]; n = np.nan_to_num(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)); n *= np.sign((n * (A[2] * D - p)).sum(1, keepdims=True))
    for b in done[::-1]:  # 앞 사진이 마지막에 덮음
        B, D, f, cx, cy = b["cam"]; q = p @ B.T; w = f / (D - q[:, 2]); x, y = (cx + q[:, 0] * w) * N - .5, (cy - q[:, 1] * w) * N - .5; e = B[2] * D - p; cos = (n * e).sum(1) / np.linalg.norm(e, axis=1); xi, yi = (np.rint(t).astype(int).clip(0, N - 1) for t in (x, y))
        o = _pp_sample(b["warp"], x.astype(f32), y.astype(f32)); at = lambda I: _pp_sample(I, (x + o[:, 0]).astype(f32), (y + o[:, 1]).astype(f32)); t = (D - q[:, 2] < b["Z"][yi, xi] + .015) * _pp_smooth(cos, .3, .6) * _pp_smooth(at(b["k"][..., None])[:, 0], .9, .99); k = t > .5
        if k.sum() > 50:
            g = G[on]; c = at(b["c"]); g = (g + 24) * np.exp(np.median(np.log(c[k] + 24) - np.log(g[k] + 24), 0)) - 24; G[on] = g + (c - g) * t[:, None]
    return G


def fit_photos(m, shots, steps=((3., (4,)), (8., (4, 2))), cams=None):
    """shots: [(자른 사진 0~255 (배경 검정), 윤곽 0~1)] 앞 사진이 첫째. 사진마다 카메라와 어긋남을 찾음. ok 가 아니면 그 사진은 안 입힘"""
    import numpy as np

    def camera(i):
        c, k = lo[i]; v = V[i]; _, cam, sure = _pv_camera(P, C, c, k, [_pv_axes(*x[1:3]) for x in v if x[0] < v[0][0] + .35]); G, Z = _pv_draw(m, cam, 256)

        def turn(a):
            t = _pv_camera(P, C, c, k, [cam[0] @ _pv_axes(math.radians(a), 0)], hold=True)[1]; g = _pv_draw(m, t, 256); return _pv_same(*g, c, k), t, g
        if i == 0 and sure < .3:  # 납작한 물건(누운 인형)은 모델이 사진보다 조금만 넓게 나와도 옆으로 25도 돌려 윤곽을 맞추고, 그러면 얼굴이 겹쳐 입혀졌음. 8도씩 돌려 고정해 보고 잔무늬가 가장 맞는 쪽(양옆 점수로 어림한 꼭대기)을 씀 (곰 인형 4번 평균 20도 -> 7도, 다른 물건은 그대로)
            r = _pp_threads(turn, range(-40, 41, 8)); j = max(range(11), key=lambda j: r[j][0]); a, b, e = (r[max(0, min(10, j + d))][0] for d in (-1, 0, 1))
            _, cam, (G, Z) = max(r[j], turn(8 * j - 40 + 4 * (a - e) / min(a - 2 * b + e, -1e-6)) if 0 < j < 10 else r[j], key=lambda x: x[0])
        return dict(cam=cam, sure=round(sure, 2), gain=v[0][3], G=G, Z=Z, c=c, k=k)
    if cams is None:
        P, C = _pv_points(m); lo = [(_pv_small(c, 256), _pv_small(k, 256)) for c, k in shots]; lo = [(c / np.maximum(k, .05)[..., None], k) for c, k in lo]; V = _pv_find(P, C, [(c * k[..., None], k) for c, k in lo]); cams = _pp_threads(camera, range(len(shots)))
    cams = [dict(s) for s in cams]; done = []
    for i, s in enumerate(cams):  # 앞 사진부터 차례로: 다음 사진은 모델의 흐린 색 대신 이미 맞춘 사진의 색에 맞춤
        for j, (lam, levels) in enumerate(steps):
            s["warp"], same, iou = _pv_bend(_pv_carry(s, done) if done else s["G"], np.isfinite(s["Z"]).astype(np.float32), s["c"], s["k"], lam, levels)
            if j < len(steps) - 1:
                s["cam"] = _pv_refit(s["cam"], s["Z"], s["warp"]); s["G"], s["Z"] = _pv_draw(m, s["cam"], 256)
        b = s["cam"][0][2]; s.update(yaw=math.atan2(b[0], b[2]), same=round(same, 2), iou=round(iou, 3), ok=same + iou > 1.3 and (i == 0 or s["sure"] > .1))
        if s["ok"]:
            done.append(s)
    return cams


def _pv_table(col, val):
    """만들어진 색 -> 사진 색 로그 비율. 비슷한 색끼리 평균하고, 사진에 없던 색은 밝기만 맞춤(색조 그대로: 안 그러면 나무 바퀴가 보라색이 됨)"""
    import numpy as np
    from scipy.ndimage import gaussian_filter, map_coordinates
    n = 24; at = lambda c: np.asarray(c, np.float64) / 255 * (n - 1); i = np.rint(at(col)).clip(0, n - 1).astype(np.int64) @ [n * n, n, 1]; B = np.stack([np.bincount(i, w, n ** 3) for w in (np.ones(len(i)), *val.T)], -1).reshape(n, n, n, 4); T = np.full(3, float(val.mean(0) @ [.2126, .7152, .0722]))
    for s, k in ((3., .01), (1., .003)):  # 넓게 본 값에서 좁게 본 값으로
        g = gaussian_filter(B, (s, s, s, 0)); a = k * len(i) * g[..., 0].max() / B[..., 0].max(); T = (g[..., 1:] + a * T) / (g[..., :1] + a)
    return lambda c: np.stack([map_coordinates(T[..., a], at(c).clip(0, n - 1).T, order=1) for a in range(3)], 1).astype(np.float32)


def _pv_spread(F, n, known, val, k=.001):
    """그물 위에서 아는 점의 값을 모르는 점으로 퍼뜨림 (라플라스, 켤레기울기). 멀어지면 0"""
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    out = val.astype(np.float64); u, v = np.nonzero(~known)[0], np.nonzero(known)[0]
    if not len(u) or not len(v):
        return out
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1; deg = np.asarray(A.sum(1)).ravel()[u]; L = A[u]; M = (diags(deg * (1 + k) + 1e-9) - L[:, u]).tocsr(); B = L[:, v] @ out[v]; D = diags(1 / M.diagonal())
    out[u] = np.stack(_pp_threads(lambda c: cg(M, B[:, c], rtol=3e-3, maxiter=300, M=D)[0], range(3)), 1); return out


def _pv_weld(m):
    """이음매에서 갈라진 꼭짓점을 하나로 본 그물: 대표 꼭짓점, 꼭짓점 -> 대표 번호, 면, 자리, 법선"""
    import numpy as np
    if "weld" not in m:
        P, N = m["Q"], m["N"]; _, first, inv = np.unique(np.round((P - P.min(0)) * 50000).astype(np.int64) @ [1 << 40, 1 << 20, 1], return_index=True, return_inverse=True); m["weld"] = first, inv, inv[m["F"]], P[first], np.stack([np.bincount(inv, N[:, i], len(first)) for i in range(3)], 1).astype(np.float32)
    return m["weld"]


def _pv_see(m, s, R=1024):
    """사진 한 장이 모델의 어디를 얼마나 믿을 만하게 보나 (만들어진 색과 상관없음). s 에 적어 둠"""
    import numpy as np
    from scipy.ndimage import maximum_filter, minimum_filter
    if "view" in s:
        return s
    f32 = np.float32; _, _, FW, Pw, Nw = _pv_weld(m); n = len(Pw); A, d, f, cx, cy = s["cam"]; w = s.get("warp"); w = None if w is None else np.ascontiguousarray(w, f32); mask, pic = _pv_small(s["mask"].astype(f32), R), np.ascontiguousarray(s["pic"], f32)

    def fit(I):  # 사진을 모델 그림 자리에 맞춰 놓음
        if w is None:
            return I
        I = I if I.ndim == 3 else I[..., None]; o = np.empty((R, R, I.shape[2]), f32); _pv_c("unbend", I, R, I.shape[2], w, len(w), R, "rows", o, rows=R); return o
    G, Z = _pv_draw(m, s["cam"], R); on = np.isfinite(Z); mk = fit(mask).reshape(R, R)
    # 앞에 튀어나온 것(코·팔) 바로 뒤는 사진이 조금만 어긋나도 앞 색이 묻으니 넓게 빼고, 윤곽 가까이도 뺀다
    Zf = np.where(on, Z, f32(9)); jump = np.maximum(Zf - minimum_filter(Zf, max(5, R // 60) | 1), .6 * (maximum_filter(np.where(on, Z, 0), 5) - Zf)); edge = np.empty((R, R), f32); _pv_c("inside", mk, R, .9, edge); edge *= f32(1024 / R)
    keep = dict(Z=Zf, trust=(_pp_smooth(edge, 2, 9) * (1 - _pp_smooth(jump, .03, .06))).astype(f32), pic=pic, warp=w, face=np.zeros(len(m["F"]), np.uint8)); v = _PvView(R=R, S=len(pic), W=0 if w is None else len(w), A=(ctypes.c_float * 9)(*A.T.ravel()), d=d, f=f * R, cx=cx * R - .5, cy=cy * R - .5, prio=s["prio"], gain=(1, 1, 1), **{k: x if x is None else x.ctypes.data for k, x in keep.items()})
    at, g, sc = np.empty((n, 2), f32), np.empty(n, f32), np.empty(n, f32); _pv_c("weigh", ctypes.byref(v), Pw, Nw, n, at, g, sc); keep["face"][:] = (g[FW] > 0).any(1)
    s.update(view=v, keep=keep, w=g, sc=sc, at=at, fit=fit, small=_pv_small(pic, R), G=G, drawn=m["tex"], M=(on & (edge > 6) & (jump < .05)).astype(f32)[..., None], iou=round(float((on & (mk > .5)).sum() / max(1, (on | (mk > .5)).sum())), 3)); return s


def _pv_bake(m, L, X, tex, up):
    """펼친 그림을 채움 -> 그림, 사진이 덮은 정도, 반 넘게 덮은 칸 수, 그물이 있는 칸 수"""
    import numpy as np
    H, W = tex.shape[:2]; out = tex.copy(); wm = np.full((H, W), -1, np.float32); good = sum(_pv_c("bake", m["UV"], m["F"], len(m["F"]), m["Q"], m["N"], np.ascontiguousarray(X, np.float32), tex, H, W, (_PvView * len(L))(*[v["view"] for v in L]), len(L), "rows", out, wm, rows=H)); all_ = int((wm >= 0).sum())
    _pv_c("bleed", out, wm, H, W, 23 * up); return out, wm, good, all_  # 조각 바깥 여백 (작게 볼 때 이음매에 옛 색이 비치지 않게)


def _pv_flat(nm, wm, flat):
    """사진에는 이미 명암이 있으니 사진이 덮은 면의 요철은 flat 만큼 눕힘"""
    import numpy as np
    f32 = np.float32; g = _pv_small(wm.clip(0), len(nm))[..., None] * f32(flat); c = np.linspace(0, len(g), 13).astype(int); return np.concatenate(_pp_threads(lambda k: nm[c[k]:c[k + 1]] * (1 - g[c[k]:c[k + 1]]) + np.array([128, 128, 255], f32) * g[c[k]:c[k + 1]], range(12)))


def photo_paint(m, shots, flat=.6, R=1024, up=1):
    """보이는 면에 사진 색을 그대로 입힘 -> {그림 번호: 배열}. shots: [dict(pic 0~255, mask 0~1, cam, warp)] 첫째가 앞 사진(가장 믿음).
    안 보이는 면은 만들어진 색을 '비슷한 색이 사진에서 어떻게 보였나'로 맞추고, 경계의 남은 차이는 그물을 따라 옅게 퍼뜨림.
    뒤·옆 사진은 조명이 달라서 앞 사진에 맞게 밝기·색조를 한 값으로 고침. up: 바탕색 텍스처를 몇 배로 키워 입히나 (사진이 텍스처보다 또렷함)"""
    import numpy as np
    from scipy.ndimage import gaussian_filter
    f32 = np.float32; E = f32(24); tex = m["tex"]; H, W = tex.shape[:2]; tb = _pv_small(tex, W // 8) if H == W else tex; first, inv, FW, Pw, _ = _pv_weld(m); n = len(Pw)

    def ready(s):
        a = _pv_see(m, s, R); at = a["at"]; G = a["G"] if a["drawn"] is tex else _pv_draw(m, s["cam"], R)[0]
        # 만들어진 색과 사진 색의 차이(뭉갠 로그 비율). 뭉갠 그림이라 작게 재도 충분
        M = a["M"]; r = R // 256; o = f32((r - 1) / 2); q = lambda I: gaussian_filter(_pv_small(I, 256), (2.5, 2.5, 0), mode="constant", truncate=2.5); k1 = q(M) + f32(1e-4); Gb = q(G * M) / k1; ratio = np.log((q(a["fit"](a["small"]) * M) / k1 + E) / (Gb + E)).clip(-.9, .9)
        look = lambda I: _pp_sample(I, (at[:, 0] - o) / r, (at[:, 1] - o) / r); return dict(a, ratio=look(ratio), col=look(Gb), gain=np.zeros(3, f32))
    for i, s in enumerate(shots):
        s.setdefault("prio", .75 if i else 1.)
    L = _pp_threads(ready, shots); k = L[0]["w"] > .5; T = _pv_table(L[0]["col"][k], L[0]["ratio"][k]) if k.sum() > 200 else None
    for v in L[1:]:
        k = v["w"] > .5
        if T and k.sum() > 200:
            v["gain"] = np.median(T(v["col"][k]) - v["ratio"][k], 0).astype(f32).clip(-.8, .8); v["view"].gain[:] = np.exp(v["gain"]).tolist()
    win = np.stack([v["sc"] for v in L]).argmax(0); known = np.stack([v["w"] for v in L]).max(0) > .5; uv = m["UV"][first]; col = _pp_sample(tb, uv[:, 0] * tb.shape[1] - f32(.5), uv[:, 1] * tb.shape[0] - f32(.5)); X = np.zeros((n, 3), f32)
    for i, v in enumerate(L):
        k = known & (win == i); X[k] = v["ratio"][k] + v["gain"]; col[k] = v["col"][k]
    if known.sum() > 200:
        base = _pv_table(col[known], X[known])(col); X = base + _pv_spread(FW, n, known, np.where(known[:, None], X - base, 0))
    if up > 1:
        tex = np.asarray(Image.fromarray(tex.astype(np.uint8)).resize((W * up, H * up), Image.BICUBIC), f32)
    X = X[inv]; out, wm, good, all_ = _pv_bake(m, L, X, tex, up); new = {m["kt"]: out}
    if m["nm"] is not None and flat:
        new[m["kn"]] = _pv_flat(m["nm"], wm, flat)
    return new, dict(iou=[v["iou"] for v in L], covered=round(good / max(1, all_), 3), tone=[round(float(k), 2) for k in np.exp(np.median(X, 0))])


def _pv_jpeg(a, **k):
    f = io.BytesIO(); Image.fromarray(a).save(f, "JPEG", **(k or dict(quality=90, subsampling=0))); return f.getvalue()


def _pv_u8(a):
    import numpy as np
    return np.rint(a.clip(0, 255)).astype(np.uint8)


def glb_put(b, new):
    """GLB 안의 그림 몇 장만 바꿔 끼움 {그림 번호: JPEG} (모양·다른 맵은 그대로). gltfpack 으로 누른 것도 됨"""
    jl = struct.unpack_from("<I", b, 12)[0]; j = json.loads(b[20:20 + jl]); o = 20 + jl; bl = struct.unpack_from("<I", b, o)[0]; binc = b[o + 8:o + 8 + bl]
    for k in new:
        j["images"][k]["mimeType"] = "image/jpeg"
    new = {j["images"][k]["bufferView"]: d for k, d in new.items()}; out = bytearray(); views = []
    for i, v in enumerate(j["bufferViews"]):
        x = (v.get("extensions") or {}).get("EXT_meshopt_compression"); z = x or v; s = z.get("byteOffset", 0); data = new.get(i) or binc[s:s + z["byteLength"]]
        out += b"\0" * (-len(out) % 4); z = dict(z, byteOffset=len(out), byteLength=len(data)); views.append(dict(v, extensions={"EXT_meshopt_compression": z}) if x else z); out += data
    out += b"\0" * (-len(out) % 4); j["bufferViews"] = views; j["buffers"][0]["byteLength"] = len(out)
    js = json.dumps(j, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(out)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(out), 0x004E4942) + bytes(out)


def glb_pics(b):
    """GLB 안에서 바탕색 · 요철 · 금속/거칠기 그림의 번호"""
    j = json.loads(b[20:20 + struct.unpack_from("<I", b, 12)[0]]); m = j["materials"][0]; r = m["pbrMetallicRoughness"]; return [j["textures"][t["index"]]["source"] if t else None for t in (r.get("baseColorTexture"), m.get("normalTexture"), r.get("metallicRoughnessTexture"))]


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


def has(node, _seen={}):
    """ComfyUI 에 그 노드가 있나: 되살아난 워커(FlashBoot)의 ComfyUI 는 예전 노드 파일만 읽은 채일 수 있음"""
    if node not in _seen:
        _seen[node] = node.encode() in api(f"/object_info/{node}")
    return _seen[node]


def overlap(wf, out):
    """모양 정리와 색 계산을 겹쳐 돌리고, 모양과 그림들을 GLB 하나로 묶는 대신 되는 대로 out 이름의 파일로 받게 순서표를 바꿔 이음 (custom_nodes/dobj_fast.py). 값은 그대로 옮기므로 결과는 하던 것과 같고 시간만 줄어듦"""
    size = wf["288"]["inputs"]["value"]; take = lambda i: [wf[i]["class_type"], {k: size if v == ["288", 0] else v for k, v in wf[i]["inputs"].items() if v == ["288", 0] or not isinstance(v, list)}]
    plan = dict(remesh=take("241"), remesh_hi=take("500"), decimate=take("186"), unwrap=take("196"), normal=take("224"), normals=take("260"), file=take("285"), apply=["ApplyTextureToMesh", {}], size=size, out=out,
                maps={k: v for k, v in dict(base_color=1.0, metallic=0.0, roughness=1.0, normal_map=0.5).items() if k in wf["210"]["inputs"]})
    wf["800"] = {"class_type": "DobjMeshStart", "inputs": {"mesh": ["92", 0], "latent": wf["98"]["inputs"]["shape_latent"], "plan": json.dumps(plan)}}; wf["98"]["inputs"]["shape_latent"] = ["800", 1]
    wf["801"] = {"class_type": "DobjColor", "inputs": {"job": ["800", 0], "voxel": wf["147"]["inputs"]["voxel_colors"]}}
    if wf["299"]["class_type"] == "DobjPixalCond":  # 색 단계에만 쓰는 사진 특징은 모양 정리가 도는 사이에
        wf["802"] = {"class_type": "DobjPixalCond", "inputs": dict(wf["299"]["inputs"], part="tex", after=["800", 1])}; wf["299"]["inputs"]["part"] = "shape"; wf["98"]["inputs"].update(positive=["802", 2], negative=["802", 3])
    for n, i in enumerate([i for i in wf if wf[i]["class_type"] == "DobjPics"]):  # 7n4: 입힐 사진을 2048 로 자르는 것은 뒤에서
        c = wf[wf[i]["inputs"]["pic"][0]]["inputs"]; wf[i] = {"class_type": "DobjPicsStart", "inputs": {"image": c["images"], "mask": c["masks"], "path": wf[i]["inputs"]["path"], **({"fov": wf["299"]["inputs"]["fov"]} if "fov" in wf["299"]["inputs"] else {}), "crop": json.dumps({k: v for k, v in c.items() if not isinstance(v, list)})}}
        wf["801"]["inputs"][f"pics{n}"] = [i, 0]; [wf.pop(i[:-1] + k) for k in "123"]
    for i in ("202", "241", "500", "186", "238", "196", "224", "147", "210", "260", "285", "322"):
        wf.pop(i, None)


def files(out):
    """overlap 이 내놓은 파일들 -> 모양만 든 GLB, {그림 번호: 그림}"""
    import numpy as np
    raw = open(out + ".glb", "rb").read(); return raw, {k: np.load(out + s) for k, s in zip(glb_pics(raw), ("_b.npy", "_n.npy", "_m.npy")) if k is not None}


def build(name, quality, seed, views=(), faces=None, tune=None, extra=None, f35=0.0, out=None):
    """/comfyui/input/<name> 그림 -> GLB. ('stage', 이름, 비율) 을 내보내다가 끝에 ('glb', bytes, 느린 단계). out 을 주면 겹쳐 돌려서 더 빠름: 되는 대로 파일로 내놓고 끝에 ('files', out, 느린 단계)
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
    crops, pos = ["312"], ["299", 0]
    for i, v in enumerate(views[:3]):  # 뒤·옆 사진도 배경을 지우고 같은 방법으로 잘라 조건을 한 목록으로 묶는다
        a, b, c, d = (f"6{i}{j}" for j in range(4)); crops.append(c)
        wf[a] = {"class_type": "LoadImage", "inputs": {"image": v}}
        wf[b] = {"class_type": "RemoveBackground", "inputs": dict(wf["192"]["inputs"], image=[a, 0])}
        wf[c] = {"class_type": "ImageCropToMask", "inputs": dict(wf["312"]["inputs"], images=[a, 0], masks=[b, 0])}
        wf[d] = {"class_type": "Trellis2Conditioning", "inputs": dict(wf["299"]["inputs"], image=[c, 0])}
        wf[f"6{i}4"] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos, "conditioning_2": [d, 0]}}
        pos = [f"6{i}4", 0]
    wf["3"]["inputs"]["positive"] = wf["91"]["inputs"]["positive"] = pos
    if views and not px:  # 뼈대·모양은 매 걸음 모든 사진을 셈해 평균하는 대신 걸음마다 한 장씩 번갈아: 정답 스캔 22개에서 뼈대가 더 정확하고 모양 계산이 절반. 색 단계는 처음 몇 걸음(full)만 평균 (처음부터 번갈아 쓰면 뒤쪽 색이 탁해짐)
        for k, full in (("41", 0), ("42", q.get("full", 2))): wf[k] = {"class_type": "DobjTurns", "inputs": {"model": ["40", 0], "full": full}}
        wf["199"]["inputs"]["model"] = wf["279"]["inputs"]["model"] = ["41", 0]; wf["12"]["inputs"]["model"] = ["42", 0]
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
    pics = []
    if extra is not None and (not px or q.get("paint", True)):  # 입힐 사진들: 두 배로 또렷한 그림과 윤곽
        for i, c in enumerate(crops):
            c = wf[c]["inputs"]; k = f"7{i}"; pics.append(f"{out or tempfile.gettempdir() + chr(47) + name[:-4]}_{i}.npz")
            wf[k + "1"] = {"class_type": "MaskToImage", "inputs": {"mask": c["masks"]}}  # ComfyUI 0.50 의 자르기 노드는 윤곽을 안 내보내서, 윤곽 그림을 같은 자리로 한 번 더 자름(값은 제곱이 됨)
            wf[k + "2"] = {"class_type": "ImageCropToMask", "inputs": dict(c, images=[k + "1", 0])}
            wf[k + "3"] = {"class_type": "ImageCropToMask", "inputs": dict(c, width=2048, height=2048)}
            wf[k + "4"] = {"class_type": "DobjPics", "inputs": {"pic": [k + "3", 0], "mask": [k + "2", 0], "path": pics[-1]}}
        if px and isinstance(fov, list):
            wf["700"] = {"class_type": "PreviewAny", "inputs": {"source": fov}}
    for k, s in zip(("3", "18", "23", "12"), q["steps"]):
        wf[k]["inputs"]["steps"] = s; wf[k]["inputs"]["seed"] = seed + int(k)
    wf["12"]["inputs"]["sampler_name"] = "ipndm"  # 색: 앞 걸음들의 방향을 이어 써서, 같은 6걸음으로 40걸음 결과에 가까워짐. euler 6걸음은 사진에 안 보인 쪽 무늬가 뭉개졌음. 모양 단계(18·23)는 면이 거칠어져서 그대로 둠
    n = max(1, min(8, q.get("pick", 4))) if views and not px else 1
    if n > 1:  # 같은 사진도 시드에 따라 팔이 하나 더 붙는 등 뼈대가 크게 틀릴 때가 있음: n 개를 만들어 사진 윤곽과 가장 맞는 하나를 쓴다 (사진 1장은 실행마다 거의 같아서 안 씀)
        wf["87"]["inputs"]["batch_size"] = n; wf["119"]["inputs"]["resolution"] = "64"; wf["91"]["inputs"]["voxel"] = ["38", 0]
        wf["38"] = {"class_type": "DobjPick", "inputs": {"voxel": ["119", 0], **{f"mask{i}": wf[c]["inputs"]["masks"] for i, c in enumerate(crops)}}}
    wf["322"]["inputs"]["filename_prefix"] = f"dobj/{name[:-4]}"
    if out and {"500", "224"} <= wf.keys() and "233" not in wf and has("DobjColor"):
        overlap(wf, out)
    for kind, v, p in run(wf, 1500):
        if kind == "stage":
            yield kind, v, p
        elif "801" in wf:
            yield "files", out, p
        else:
            if pics:
                import numpy as np
                extra.update(pics=[], up=max(1, min(2, q.get("up", 1))))
                for f in pics:
                    with np.load(f) as z:
                        extra["pics"].append((z["pic"].astype(np.float32), np.sqrt(z["mask"].astype(np.float32) / 255)))
                    os.remove(f)
                extra["fov"] = (float(v["700"]["text"][0]) if isinstance(fov, list) else fov) if px else None
            yield "glb", glb_jpeg(view(v["322"]["3d"][0]), q.get("jpeg", 88)), p


def photo(b, stem):
    """사진(base64)을 ComfyUI 입력 폴더에 둠. JPEG 는 받은 그대로 (PNG 로 다시 쓰면 2048 화소 한 장에 0.3초)"""
    b = base64.b64decode(b.split(",")[-1])
    if b[:3] == b"\xff\xd8\xff":
        name = stem + ".jpg"; open(f"/comfyui/input/{name}", "wb").write(b)
    else:
        name = stem + ".png"; Image.open(io.BytesIO(b)).convert("RGB").save(f"/comfyui/input/{name}", compress_level=1)
    return name


def sweep():
    """끝난 작업의 사진·결과 파일을 지움: 손님 사진을 남기지 않고, 오래 켜진 워커의 디스크가 차지 않게"""
    for f in glob.glob("/comfyui/input/dobj_*") + glob.glob("/comfyui/output/dobj/*") + glob.glob(tempfile.gettempdir() + "/dobj_" + "?" * 10 + "[._]*"):
        if "dobj_heat" not in f:
            try:
                os.remove(f)
            except OSError:
                pass


def model(inp, send=None):
    """사진 -> GLB. early 를 부탁한 새 앱에는 모양 · 요철 · 색을 되는 대로 따로 보내고(색을 만드는 동안 모양이 먼저 감, 받는 쪽이 glb_put 처럼 끼움), 아니면 GLB 하나로 보냄"""
    import numpy as np
    stem = f"dobj_{uuid.uuid4().hex[:10]}"; name, *views = [photo(b, stem + (f"_v{i}" if i else "")) for i, b in enumerate([inp["image"], *(inp.get("views") or [])[:3]])]
    f35 = inp.get("f35"); f35 = float(f35) if isinstance(f35, (int, float)) and 8 <= f35 <= 600 else 0.0
    seed = int(inp.get("seed") or random.randrange(1, 2 ** 31)); t = time.time()
    tune = inp.get("tune") if isinstance(inp.get("tune"), dict) else {}; flat = float(tune.get("flat", 0.6)); pack = inp.get("pack") == "meshopt"
    want = bool(inp.get("orient")) or inp.get("quality") == "pro"; px = engine_of(inp.get("quality"), tune, views) == "pixal"; extra = {} if want or px or views else None
    up = max(1, min(2, int(tune.get("up", QUALITY.get(inp.get("quality"), _FAST).get("up", 1))))); tmp = f"{tempfile.gettempdir()}/{stem}"; live = []; kj = dict(quality=88, optimize=True)

    def shape(raw, yaw=0):  # 그림과 상관없는 뒷일: 돌리기 · 바닥에 세우기 · 모양 압축. 색을 입히는 동안 옆에서 함
        g, o = rotate_glb(raw, [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]) if yaw else raw, None
        if px:
            g, o = settle(g, not want)
        return (*(meshopt(g) if pack else (g, False)), o)  # 압축은 새 앱만 요청함 (옛 앱은 풀기 도구가 없어 원본을 받음)

    def look(fov):  # Pixal3D 는 사진과 픽셀이 맞음: 카메라는 +Z 쪽, 거리 0.5/tan(화각/2)
        d = 0.5 / math.tan(math.radians(fov) / 2); return dict(cam=(np.eye(3), d, d, 0.5, 0.5), ok=True)

    def front(raw=None):
        """사진 1장: 색이 나오기 전에 뒤에서 할 수 있는 것. 모양을 눌러 보내고, 사진이 덮는 만큼 요철을 눕혀 보냄"""
        def wait(f):  # 만드는 도중에 나오는 파일
            while not os.path.exists(tmp + f):
                if not live:
                    raise RuntimeError("파일이 안 나옴 " + f)
                time.sleep(.01)
            return tmp + f

        def first():
            g = shape(raw)
            for x in parts("file", g[0], name="geo") if early else ():
                send(x)
            return g
        raw = open(wait(".glb"), "rb").read(); g = SIDE.submit(first); m = _pv_mesh(raw); m["Q"] = m["P"]
        with np.load(wait("_0.npz")) as z:
            s = dict(look(float(z["fov"])), pic=z["pic"].astype(np.float32), mask=np.sqrt(z["mask"].astype(np.float32) / 255), prio=1.)
        nm = np.load(wait("_n.npy")).astype(np.float32); n = len(nm) * up; j = _pv_jpeg(_pv_u8(_pv_flat(nm, _pv_bake(m, [_pv_see(m, s)], np.zeros_like(m["P"]), np.zeros((n, n, 3), np.float32), up)[1], flat))); m["nm"] = None
        for x in parts("file", j, name=f"img{glb_pics(g.result()[0])[1]}") if early else ():
            send(x)
        return m, s, g, j
    for out in [tmp] * bool(tune.get("paint", True)) + [None]:
        early = send and px and out and pack and inp.get("early"); live[:] = [1]; ex = ThreadPoolExecutor(1); f = ex.submit(front) if out and px else None
        try:
            for kind, v, p in build(name, inp.get("quality"), seed, views, inp.get("faces"), tune, extra, f35, out):
                if kind == "stage":
                    yield {"type": "stage", "name": v, "p": p}
                else:
                    glb, slow = v, p
            live.clear(); made = round(time.time() - t, 1); orient = paint = side = None; arr = {}; new = {}; raw = glb; fast = px and kind == "files"
            if kind == "files":
                raw, arr = files(tmp)
            if fast:
                m, s, side, nj = f.result()
            break
        except Exception as e:  # 새 길이 막히면 하던 순서로 처음부터 (먼저 보낸 모양은 받는 쪽이 버림)
            if not out:
                raise
            print("model", type(e).__name__, str(e)[:300], flush=True)
        finally:
            live.clear(); ex.shutdown(wait=False)
    if views and kind == "files":
        extra.update(pics=[], up=up)
        for i in range(1 + len(views)):
            with np.load(f"{tmp}_{i}.npz") as z:
                extra["pics"].append((z["pic"].astype(np.float32), np.sqrt(z["mask"].astype(np.float32) / 255)))
    pics = (extra or {}).get("pics")
    if pics or fast:
        yield {"type": "stage", "name": "사진 색 입히는 중"}
        try:
            t2 = time.time()
            if fast:
                shots = [s]; arr.pop(m["kn"]); m["tex"] = arr[m["kt"]].astype(np.float32)
            else:
                side = SIDE.submit(shape, raw) if px else None; m = _pv_mesh(raw)
                if arr:
                    m["tex"], m["nm"] = (arr[m[k]].astype(np.float32) for k in ("kt", "kn"))
                if px:
                    m["Q"] = m["P"]; shots = [look(extra["fov"])]
                else:
                    shots = fit_photos(m, pics); yaw = -shots[0]["yaw"] - (0 if want else math.pi / 2); orient = {"yaw": round(math.degrees(yaw)) % 360, "shots": [{k: v for k, v in s.items() if k in ("same", "iou", "sure", "ok")} for s in shots]}; side = SIDE.submit(shape, raw, yaw)
            t3 = time.time(); use = shots if fast else [dict(s, pic=p, mask=k) for s, (p, k) in zip(shots, pics) if s["ok"]] if tune.get("paint", True) else []
            if use:
                new, paint = photo_paint(m, use, flat=flat, up=up)
            elif shots[0].get("gain", 1) > 1.02:  # 못 맞췄으면 사진만큼 밝히기만 (여러 장 결과는 사진보다 어두울 때가 많음)
                new = {m["kt"]: (m["tex"] + 24) * min(2.5, shots[0]["gain"]) - 24}
            paint = dict(paint or {}, secs=[round(t3 - t2, 2), round(time.time() - t3, 2)])
        except Exception as e:  # 입히기가 실패해도 원래 결과는 보낸다
            paint = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    glb, packed, o = side.result() if side else shape(raw); orient = o or orient; at = dict(zip(glb_pics(raw), glb_pics(glb)))
    jobs = {**{k: (v, kj) for k, v in arr.items()}, **{k: (v, {}) for k, v in new.items()}}; put = dict(zip(jobs, _pp_threads(lambda x: _pv_jpeg(x[0] if x[0].dtype == np.uint8 else _pv_u8(x[0]), **x[1]), jobs.values())))
    if fast:
        put[m["kn"]] = nj
    put = {at[k]: v for k, v in put.items()}; info = {}
    if early:  # 모양과 요철은 이미 갔으므로 나머지만
        out = [x for k, v in put.items() if k != at[m["kn"]] for x in parts("file", v, name=f"img{k}")]; info["files"] = ["geo", *(f"img{k}" for k in put)]; size = len(glb) + sum(map(len, put.values()))
    else:
        glb = glb_put(glb, put) if put else glb; out = list(parts("glb", glb)); size = len(glb)
    yield from out if early else ()
    yield {"type": "info", "bytes": size, "secs": round(time.time() - t, 1), "made": made, "parts": len(out), "pack": "meshopt" if packed else "", **info,
           "slow": slow, "cu130": os.path.exists(CU130), "orient": orient, "quality": inp.get("quality") or "fast", "engine": "pixal" if px else "trellis", "paint": paint, "load": round(os.getloadavg()[0]), **HOST}  # load: 기계 전체가 바쁜 정도 (cpus 에 가까우면 CPU 일이 몇 배 느려짐)
    yield from () if early else out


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
            _, pics, _ = draw(it["prompt"], 1, seed + k)
            name = f"dobj_{uuid.uuid4().hex[:10]}.png"
            Image.open(io.BytesIO(pics[0])).convert("RGB").save(f"/comfyui/input/{name}")
            for out in (f"{tempfile.gettempdir()}/{name[:-4]}", None):
                try:
                    for kind, v, p in build(name, "fast", seed + k, out=out):
                        if kind == "stage":
                            yield {"type": "stage", "name": f"{label}: {v}", "p": p}
                    break
                except Exception as e:  # 겹쳐 돌리다 막히면 하던 순서로
                    if not out:
                        raise
                    print("scene", str(e)[:200], flush=True)
            if kind == "files":
                v, arr = files(out); v = glb_put(v, {i: _pv_jpeg(a, quality=88, optimize=True) for i, a in arr.items()})
            glb = settle(v, True)[0] if engine_of("fast", None, ()) == "pixal" else v
            open(f"{d}/objects/{it['id']}.glb", "wb").write(meshopt(glb)[0])
        except Exception as e:  # 물체 하나가 실패해도 장면은 보낸다 (앱은 없는 파일을 건너뜀)
            yield {"type": "warn", "message": f"{it.get('prompt', '')}: {str(e)[:200]}"}
    names = sorted(os.path.relpath(os.path.join(r, f), d).replace(os.sep, "/") for r, _, fs in os.walk(d) for f in fs)
    yield {"type": "info", "secs": round(time.time() - t, 1), "files": names, **HOST}
    for rel in names:
        yield from parts("file", open(f"{d}/{rel}", "rb").read(), name=rel)
    shutil.rmtree(d, ignore_errors=True)


# ---- 미리 데우기 (2026-12-30) ---------------------------------------------------------------
# 새로 켜진 워커의 첫 3D 는 계산(H100 10초 남짓)보다 모델 올리기 · 첫 계산 준비가 길다. 앱을 열거나 사진을 고를 때 오는 warm 요청에 답한 뒤,
# 뒤에서 막대 하나를 실제로 만들어 본다. 진짜 일이 오면 바로 비켜 준다(올려 둔 모델은 남음).
SIDE = ThreadPoolExecutor(1)
HEAT = {"done": set(), "stop": False, "t": None}


def preheat(kinds):
    """kinds: images(글 -> 그림), model(사진 1장 -> 3D), views(여러 장 -> 3D). 한 워커에서 종류마다 한 번"""
    try:
        from PIL import ImageDraw
        import scipy.ndimage, scipy.sparse.linalg, scipy.spatial  # 색 입히기가 쓰는 것도 미리 불러 둠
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
            for _ in [draw("a red toy ball", 1, 1)] if k == "images" else build("dobj_heat.png", "fast", 1, ["dobj_heat.png"] if k == "views" else (), out=f"{tempfile.gettempdir()}/dobj_heat"):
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
            yield from at_once(job, lambda send: images(inp))
        elif mode == "model":
            if isinstance(inp.get("fill"), dict):
                yield {"type": "stage", "name": "사진 잘린 곳 채우는 중"}
                done = fill_in(inp)
                if done:
                    yield done
            yield from at_once(job, lambda send: ahead(model(inp, send)))
        elif mode == "fill":  # 채운 사진만 (확인용)
            yield {"type": "stage", "name": "사진 잘린 곳 채우는 중"}
            yield fill_in(inp) or {"type": "error", "message": "fill 이 비었습니다"}
        elif mode == "scene":
            yield from at_once(job, lambda send: scene(inp))
        else:
            raise ValueError(f"모르는 mode: {mode}")
        yield {"type": "end"}
    except Exception as e:
        yield {"type": "error", "message": str(e)[:500]}
    finally:
        if mode != "warm":
            sweep()


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
