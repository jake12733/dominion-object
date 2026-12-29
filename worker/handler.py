# Dominion Object 서버리스 워커 (RunPod). 글 -> 그림 후보 -> (고른 그림/사진) -> 텍스처 입힌 3D GLB
# 입력 {"mode":"warm"} | {"mode":"images","prompt":"...","count":4} | {"mode":"model","image":"<base64>","quality":"fast|high"}
# 결과는 /stream 으로 조각조각 보낸다(한 조각 1MB 제한, /run 결과 10MB 제한 때문)
import runpod, json, time, os, io, copy, base64, random, struct, uuid, urllib.request
import websocket
from PIL import Image

C = "127.0.0.1:8188"
V = os.environ.get("DOBJ_DIR", "/runpod-volume/dobj")
WF = json.load(open(f"{V}/workflows.json", encoding="utf-8"))
READY = "/tmp/dobj_ready"
EXPAND = """You write prompts for an image generator. The image will be converted into a 3D model, so it must show exactly ONE complete object.
Rules: the whole object fully visible and centered, three-quarter view from slightly above, plain light grey seamless background, soft even studio lighting, no cast shadows, no text, no people unless asked, no ground plane or scenery, sharp details, realistic materials (say which), game asset style.
Translate the user's request (it may be Korean) into English faithfully: keep the main subject and every part the user names, and when a Korean word has several meanings pick the one that fits a physical object (e.g. 사자 is a lion). Then add concrete visual details about shape, parts, materials and colors. Write English words only. Output ONLY the final prompt, one paragraph, under 90 words.
User request: """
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
    t = time.time()
    try:
        while time.time() - t < limit:
            m = ws.recv()
            if not isinstance(m, str):
                continue
            m = json.loads(m); d = m.get("data", {})
            if d.get("prompt_id") not in (None, pid):
                continue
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
    yield ("done", h["outputs"], None)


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


def images(inp):
    text = str(inp.get("prompt", "")).strip()[:500]
    if not text:
        raise ValueError("prompt 가 비었습니다")
    n = max(1, min(4, int(inp.get("count", 4)))); seed = int(inp.get("seed") or random.randrange(1, 2 ** 31))
    wf = copy.deepcopy(WF["images"])
    wf["90"]["inputs"]["prompt"] = EXPAND + text
    wf["90"]["inputs"]["sampling_mode.seed"] = seed
    wf["57:3"]["inputs"]["seed"] = seed
    wf["57:13"]["inputs"]["batch_size"] = n
    yield {"type": "stage", "name": "그림 그리는 중"}
    for kind, v, _ in run(wf, 600):
        if kind == "done":
            yield {"type": "prompt", "text": v["91"]["text"][0], "seed": seed}
            for i, f in enumerate(v["9"]["images"]):
                yield {"type": "image", "i": i, "jpg": base64.b64encode(jpeg(view(f))).decode()}


def model(inp):
    raw = base64.b64decode(inp["image"].split(",")[-1])
    name = f"dobj_{uuid.uuid4().hex[:10]}.png"
    Image.open(io.BytesIO(raw)).convert("RGB").save(f"/comfyui/input/{name}")
    q = QUALITY.get(inp.get("quality"), QUALITY["fast"]); seed = int(inp.get("seed") or random.randrange(1, 2 ** 31))
    wf = copy.deepcopy(WF["model"])
    wf["122"]["inputs"]["image"] = name
    wf["94"]["inputs"]["target_resolution"] = q["res"]
    wf["241"]["inputs"]["resolution"] = q["remesh"]
    wf["186"]["inputs"]["target_face_count"] = q["faces"]
    wf["288"]["inputs"]["value"] = q["tex"]; wf["224"]["inputs"]["resolution"] = q["tex"]
    for k, s in zip(("3", "18", "23", "12"), q["steps"]):
        wf[k]["inputs"]["steps"] = s; wf[k]["inputs"]["seed"] = seed + int(k)
    wf["322"]["inputs"]["filename_prefix"] = f"dobj/{name[:-4]}"
    t = time.time()
    for kind, v, p in run(wf, 1500):
        if kind == "stage":
            yield {"type": "stage", "name": v, "p": p}
        else:
            glb = glb_jpeg(view(v["322"]["3d"][0]))
    b = base64.b64encode(glb).decode(); step = 700_000; n = (len(b) + step - 1) // step
    yield {"type": "info", "bytes": len(glb), "secs": round(time.time() - t, 1), "parts": n}
    for i in range(n):
        yield {"type": "glb", "i": i, "n": n, "data": b[i * step:(i + 1) * step]}


def handler(job):
    inp = job.get("input") or {}
    mode = inp.get("mode", "warm")
    try:
        try:
            api("/system_stats")
        except Exception:
            yield {"type": "stage", "name": "서버 켜는 중 (처음 한 번, 1분 안팎)"}
        ready()
        if mode == "warm":
            yield {"type": "ready"}
        elif mode == "images":
            yield from images(inp)
        elif mode == "model":
            yield from model(inp)
        else:
            raise ValueError(f"모르는 mode: {mode}")
        yield {"type": "end"}
    except Exception as e:
        yield {"type": "error", "message": str(e)[:500]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
