# 자산 한 번 손질(웹용): 땅 텍스처, HDRI(+해 방향·지평선 색 계산), 물결 노멀맵, 나무 빌보드 아틀라스, library.json
# 폰용 가벼운 판: 땅 텍스처 1K(거칠기 512), HDRI 1K -> docs/assets/lite/..., 대응표 docs/assets/lite.json (모델 lite 는 prep_models.mjs 가 만듦)
# 쓰기: python prep_textures.py <폴리헤이븐 캐시> <작업 폴더(blender_prep·prep_models 결과)> <docs 폴더> <library.json 경로>
import json, math, os, shutil, sys
import numpy as np
from PIL import Image
from scipy import ndimage

cache, prep, docs, lib_path = sys.argv[1:5]
man = json.load(open(os.path.join(cache, "assets.json"), encoding="utf-8"))
A = os.path.join(docs, "assets")
SRC = "https://polyhaven.com/a/"
lib = {"version": 1, "license_note": "모든 자산 CC0 1.0, 상업 사용 가능. 땅·하늘·모델은 Poly Haven(https://polyhaven.com/license), "
       "건물·구조물·선인장 모양은 engine/tools/make_buildings.py 로 직접 만들어 CC0 로 공개(그림은 Poly Haven CC0). 자산마다 license·source 참고",
       "textures": {}, "hdris": {}, "models": {}}
lite = {}                                                      # 원래 경로 -> 폰용 경로


def out(rel):
    p = os.path.join(A, rel); os.makedirs(os.path.dirname(p), exist_ok=True); return p


# 1) 땅 텍스처: 2K 색·노멀(JPEG 82), 1K 거칠기
for role, t in man["textures"].items():
    d = {}
    for k, size, q, lsize, lq in (("diff", 2048, 82, 1024, 80), ("nor", 2048, 88, 1024, 84), ("rough", 1024, 85, 512, 80)):
        rel = f"textures/{t['id']}/{k}_{size // 1024}k.jpg"; lrel = f"lite/textures/{t['id']}/{k}_{lsize}.jpg"
        im = Image.open(os.path.join(cache, t[k])).convert("RGB")
        (im if im.size[0] == size else im.resize((size, size), Image.LANCZOS)).save(out(rel), quality=q, optimize=True); d[k] = "assets/" + rel
        im.resize((lsize, lsize), Image.LANCZOS).save(out(lrel), quality=lq, optimize=True); lite["assets/" + rel] = "assets/" + lrel
    lib["textures"][role] = {"id": t["id"], "tile": t["tile"], **d, "license": "CC0", "source": SRC + t["id"]}


# 2) HDRI: 2K 그대로 복사 + 1K 로 해 방향(three.js equirect 규칙)·해 색·지평선 색
def read_hdr(path):
    b = open(path, "rb").read(); i = b.index(b"\n\n") + 2; j = b.index(b"\n", i)
    h, w = int(b[i:j].split()[1]), int(b[i:j].split()[3]); p = j + 1; img = np.zeros((h, w, 4), np.uint8)
    for y in range(h):
        p += 4
        for c in range(4):
            x = 0
            while x < w:
                n = b[p]; p += 1
                if n > 128:
                    img[y, x:x + n - 128, c] = b[p]; p += 1; x += n - 128
                else:
                    img[y, x:x + n, c] = np.frombuffer(b, np.uint8, n, p); p += n; x += n
    e = img[..., 3].astype(np.int32)
    return np.where(e[..., None] > 0, img[..., :3] * np.ldexp(1.0, e - 136)[..., None], 0).astype(np.float32)


for role, h in man["hdris"].items():
    rel = f"hdri/{h['id']}_2k.hdr"; shutil.copyfile(os.path.join(cache, h["render"]), out(rel))
    lrel = f"lite/hdri/{h['id']}_1k.hdr"; shutil.copyfile(os.path.join(cache, h["web"]), out(lrel)); lite["assets/" + rel] = "assets/" + lrel
    a = read_hdr(os.path.join(cache, h["web"])); H, W = a.shape[:2]
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    py, px = np.unravel_index(np.argmax(lum), lum.shape)
    az = ((px + 0.5) / W - 0.5) * 360.0                 # three.js: u = atan2(z, x)/(2pi) + 0.5
    el = (0.5 - (py + 0.5) / H) * 180.0                 # 윗줄이 하늘 꼭대기
    sc = a[max(0, py - 2):py + 3, max(0, px - 2):px + 3].reshape(-1, 3).mean(0)
    band = a[int(H * 0.47):int(H * 0.5)].reshape(-1, 3).mean(0)
    lib["hdris"][role] = {"id": h["id"], "file": "assets/" + rel, "sun": {"azimuth": round(float(az), 2), "elevation": round(float(el), 2),
                          "color": [round(float(c), 3) for c in sc / max(sc.max(), 1e-6)], "peak": round(float(lum.max() / max(np.median(lum), 1e-6)), 1)},
                          "horizon": [round(float(c), 4) for c in band], "license": "CC0", "source": SRC + h["id"]}

# 3) 물결 노멀맵(이어 붙여도 이음새 없음): 정수 파수 사인파 합
N = 1024; rng = np.random.default_rng(3); yy, xx = np.mgrid[0:N, 0:N] / N; gx = np.zeros((N, N)); gy = np.zeros((N, N))
for _ in range(160):
    k = rng.integers(-40, 41, 2)
    if not k.any():
        continue
    amp = 0.6 / np.linalg.norm(k) ** 2.0; ph = 2 * np.pi * (k[0] * xx + k[1] * yy) + rng.uniform(0, 6.3)
    gx += amp * 2 * np.pi * k[0] * np.cos(ph); gy += amp * 2 * np.pi * k[1] * np.cos(ph)
n = np.dstack([-gx, -gy, np.full((N, N), 14.0)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8)).save(out("textures/water_normal.jpg"), quality=90)
lib["water_normal"] = "assets/textures/water_normal.jpg"

# 4) 모델 + 나무 빌보드 아틀라스(3방향, 투명 가장자리 색 번짐 막기)
models = json.load(open(os.path.join(prep, "models.json"), encoding="utf-8"))
bb = json.load(open(os.path.join(prep, "blender_prep.json"), encoding="utf-8"))
KIND = {"tree": "tree", "pine": "tree", "grass": "grass", "fern": "fern", "shrub_a": "shrub", "shrub_b": "shrub", "rocks": "rock", "boulder": "rock",
        "cliff_a": "cliffrock", "cliff_b": "cliffrock", "stump": "prop", "log": "prop", "firepit": "prop", "table": "prop", "lantern": "prop",
        "ship": "ship", "barrels": "prop", "crate": "prop", "castle": "building", "lighthouse": "building",
        # v3. kind 는 엔진 동작: tree(빌보드+바람), grass/fern/shrub(거리로 거름+바람), plant(늘 보임, 바람 없음), rock/cliffrock/prop/building/ship(늘 보임)
        "broadleaf": "tree", "jacaranda": "tree", "deadtree": "tree", "quiver": "tree", "palm": "tree", "cactus": "plant",
        "flowers_a": "grass", "flowers_b": "grass", "flowers_c": "grass", "dandelion": "grass", "succulent_a": "grass", "bush_dry": "shrub",
        "succulent_b": "shrub", "nettle": "fern", "drybranch": "rock", "dboulder_a": "rock", "dboulder_b": "rock", "dstones": "rock",
        "dcliff_a": "cliffrock", "dcliff_b": "cliffrock", "streetlamp": "prop", "bench": "prop", "picnic": "prop", "pier": "prop", "ship_b": "ship",
        "statue": "prop", "wine_barrel": "prop", "bucket": "prop", "basket": "prop", "lantern_b": "prop", "planter": "prop", "chest": "prop",
        "crate_b": "prop", "cottage_stone": "building", "house_timber": "building", "house_plaster": "building", "cabin_log": "building",
        "barn": "building", "shed": "building", "ruins": "building", "bridge_wood": "building", "bridge_stone": "building", "market_stall": "prop",
        "well": "prop", "fence": "prop", "cart": "prop", "hay_bale": "prop"}
PHID = {"castle": "modular_fort_01", "lighthouse": "modular_fort_01 + Lantern_01", "deadtree": "jacaranda_tree (잎을 뺌)"}
bld = json.load(open(os.path.join(prep, "buildings", "buildings.json"), encoding="utf-8")) if os.path.exists(os.path.join(prep, "buildings", "buildings.json")) else {}
for mid, m in models.items():
    if mid not in KIND:
        continue
    e = {"kind": KIND[mid], "file": m["file"], "variants": m["variants"], "bytes": m["bytes"], "license": "CC0"}
    if mid in bld:          # 자체 제작 모양 + Poly Haven 그림
        e["source"] = "engine/tools/make_buildings.py (모양 직접 제작, CC0)"; e["textures_from"] = [SRC + x for x in bld[mid]["textures"]]
        e["license_note"] = "모양 CC0(직접 제작), 그림 Poly Haven CC0" if bld[mid]["textures"] else "CC0(직접 제작)"
    else:
        e["source"] = SRC + (PHID.get(mid) or man["models"][mid]["id"]).split(" ")[0]; e["license_note"] = "Poly Haven CC0 1.0"
    if m.get("lite"):
        lite[m["file"]] = m["lite"]
    if mid in ("tree", "pine", "broadleaf", "jacaranda", "deadtree", "quiver", "palm"):
        bbs = sorted([k for k in bb if k.startswith(mid + "_")], key=lambda k: int(k.split("_")[1]))
        for v in e["variants"]:                                   # 높이가 가장 가까운 빌보드와 짝
            k = min(bbs, key=lambda k: abs(bb[k]["height"] - v["size"][1])); vi = k.split("_")[1]
            frames = [np.asarray(Image.open(os.path.join(prep, f"bb_{mid}_{vi}_{j}.png")).convert("RGBA")) for j in range(3)]
            img = np.concatenate(frames, 1).copy(); hole = img[..., 3] < 8
            idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
            img[..., :3] = img[..., :3][idx[0], idx[1]]
            rel = f"billboards/{mid}_{vi}.webp"; Image.fromarray(img).save(out(rel), quality=88, method=6)
            v["billboard"] = {"file": "assets/" + rel, "frames": 3, "views": bb[k]["views"], "width": bb[k]["frame"][0], "height": bb[k]["frame"][1]}
    lib["models"][mid] = e

json.dump(lib, open(lib_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(lite, open(out("lite.json"), "w", encoding="utf-8"), indent=0)
tot = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(A) for f in fs)
big = max(((os.path.getsize(os.path.join(r, f)), f) for r, _, fs in os.walk(A) for f in fs))
print("prep_textures ok", round(tot / 1048576, 1), "MB total, biggest", round(big[0] / 1048576, 1), "MB", big[1])
