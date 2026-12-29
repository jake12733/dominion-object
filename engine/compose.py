"""DOMINION 엔진: 장면 설계(spec) -> 장면 꾸러미(scene.json + 지형 파일). 순수 파이썬(numpy, PIL, scipy). Blender 없음.

    from compose import compose
    r = compose(spec, "out/scene1", seed=7)   # -> {"files": [...], "make": [{"id","prompt","size","position","rotation_y"}]}

    python compose.py spec.json <out_dir> [--seed N]
    python compose.py --selftest [out_root]

좌표: three.js 와 같음(Y 위, 미터). 지형은 원점 가운데 정사각형(크기 size). 높이 파일 행 = z(-size/2 -> +size/2), 열 = x.
"""
import json, math, os, re, sys, time
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = json.load(open(os.path.join(HERE, "library.json"), encoding="utf-8"))
SKY = {"day": ("day", 0), "sunset": ("sunset", 0), "overcast": ("overcast", 0), "clear": ("clear", 0), "snow": ("day", 0), "night": ("night", 0)}


# ---------------- 높이 ----------------
def value_noise(n, cells, rng):
    g = rng.random((cells + 1, cells + 1))
    x = np.linspace(0, cells, n); i = np.minimum(x.astype(int), cells - 1); t = x - i; t = t * t * (3 - 2 * t)
    a = g[i][:, i] * (1 - t) + g[i][:, i + 1] * t
    b = g[i + 1][:, i] * (1 - t) + g[i + 1][:, i + 1] * t
    return a * (1 - t)[:, None] + b * t[:, None]


def fbm(n, rng, octaves=6, base=3):
    out = np.zeros((n, n)); amp = 1.0; tot = 0.0
    for o in range(octaves):
        out += amp * value_noise(n, base * 2 ** o, rng); tot += amp; amp *= 0.5
    return out / tot


def heightfield(t, n, S, rng):
    xs = np.linspace(-S / 2, S / 2, n); X, Z = np.meshgrid(xs, xs)          # X: 열(동쪽 +x), Z: 행(+z)
    f = fbm(n, rng); d = fbm(n, rng, 4, 12); H = float(t.get("height", 20)); kind = t.get("type", "hills")
    if kind == "coast":        # -z 쪽은 바다, +z 쪽은 절벽 위 평지
        edge = -S * 0.05 + (f - 0.5) * S * 0.3
        land = np.clip((Z - edge) / 9 + 0.5, 0, 1) ** 1.5
        Y = -7 + land * (H + 7) + land * (fbm(n, rng, 5, 2) - 0.5) * H * 0.5 + d * 1.5
        Y += (fbm(n, rng, 4, 24) - 0.5) * 7 * np.clip(land * (1 - land) * 4, 0, 1)
    elif kind == "lake":
        r = np.hypot(X, Z) / (S * 0.24)
        Y = H * f * np.clip(r - 0.6, 0, 1.5) + 1.2 - 5.5 * np.exp(-r ** 2 * 1.4) + d * 1.2
    elif kind == "mountain":
        r = np.hypot(X, Z - S * 0.12) / (S * 0.5)
        ridge = 1 - np.abs(2 * fbm(n, rng, 5, 4) - 1)
        Y = H * np.clip(1 - r, 0, 1) ** 1.4 * (0.6 + 0.6 * ridge) + 8 * f + d * 2
    elif kind == "island":
        r = np.hypot(X, Z) / (S * 0.36)
        Y = (H + 4) * np.clip(1 - r ** 2, -0.3, 1) * (0.5 + f) - 4 + d
    elif kind == "flat":
        Y = 3 * f + d
    else:
        Y = H * f + d * 1.5
    return X, Z, Y


class Field:
    def __init__(s, Y, S):
        s.Y, s.S, s.n = Y, S, Y.shape[0]
        gz, gx = np.gradient(Y, S / (s.n - 1)); s.NY = 1 / np.sqrt(1 + gx ** 2 + gz ** 2)

    def at(s, x, z, A=None):
        A = s.Y if A is None else A
        fx = np.clip((np.asarray(x, float) + s.S / 2) / s.S * (s.n - 1), 0, s.n - 1.001)
        fz = np.clip((np.asarray(z, float) + s.S / 2) / s.S * (s.n - 1), 0, s.n - 1.001)
        j = fx.astype(int); i = fz.astype(int); u = fx - j; v = fz - i
        return (A[i, j] * (1 - u) + A[i, j + 1] * u) * (1 - v) + (A[i + 1, j] * (1 - u) + A[i + 1, j + 1] * u) * v


def place_at(F, X, Z, kind, W, rng):
    S, Y, NY = F.S, F.Y, F.NY
    inner = (np.abs(X) < S * 0.3) & (np.abs(Z) < S * 0.3)
    land = Y > (W if W is not None else -1e9) + 0.6; flat = NY > 0.93

    def pick(mask, score):
        idx = np.flatnonzero(mask.ravel())
        if not len(idx):
            idx = np.flatnonzero((inner & land).ravel()) if (inner & land).any() else np.arange(Y.size)
        i = idx[np.argmax(score.ravel()[idx])]
        return float(X.ravel()[i]), float(Z.ravel()[i])
    if kind == "cliff":
        hi = Y > np.percentile(Y[inner], 70) - 2
        x, z = pick(inner & flat & hi & (np.abs(X) < S * 0.15), -Z)
        return x, z + 10
    if kind == "sea":
        x, z = pick(inner & (Y < (W or 0) - 2.5) & (np.abs(X) < S * 0.2), Z)
        return x, z - 22
    if kind == "shore":
        return pick(inner & flat & land & (Y < (W or 0) + 3), -np.hypot(X, Z + S * 0.2))
    if kind == "top":
        return pick(inner & (NY > 0.86), Y)
    if kind == "center":
        return pick(inner & flat & land, -np.hypot(X, Z))
    return pick(inner & flat & land, rng.random(Y.shape))


def poisson(pts, min_d, count):
    if len(pts) < 2:
        return pts[:count]
    keep = np.ones(len(pts), bool)
    for i, j in sorted(cKDTree(pts[:, [0, 2]]).query_pairs(min_d)):
        if keep[i] and keep[j]:
            keep[j] = False
    return pts[keep][:count]


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


def slug(s, k):
    s = re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")[:32] or "obj"
    return f"{k}-{s}"


# ---------------- spec 다듬기 (작은 LLM 출력 대비) ----------------
TYPES = ("coast", "lake", "mountain", "island", "flat", "hills")
ATS = ("cliff", "sea", "shore", "top", "center", "any")
LAND_WORDS = {"pond", "lake", "river", "sea", "ocean", "oasis", "beach", "hill", "hills", "mountain", "water", "island",
              "forest", "grass", "tree", "trees", "rock", "rocks", "sand", "snow", "sky", "cloud", "clouds", "fog", "ground"}


def _s(v):
    return v.strip().lower() if isinstance(v, str) else v


def _num(v, d, lo=-1e9, hi=1e9):
    try:
        v = float(max(v) if isinstance(v, (list, tuple)) else v)
    except (TypeError, ValueError):
        return d
    return d if v != v else min(max(v, lo), hi)


def clean(spec):
    """공백·대소문자 맞춤, 모르는 type/ground/sky 는 기본값, 모르는 asset 은 make(물체 엔진)로, 땅 이름(pond 등)은 버림."""
    spec = dict(spec or {}) if isinstance(spec, dict) else {}
    t = dict(spec.get("terrain") or {}) if isinstance(spec.get("terrain"), dict) else {}
    t["type"] = _s(t.get("type")) if _s(t.get("type")) in TYPES else "hills"
    t["size"] = _num(t.get("size"), 240, 80, 600); t["height"] = _num(t.get("height"), 20, 0, 120)
    if "seed" in t:
        t["seed"] = int(_num(t["seed"], 1))
    spec["terrain"] = t
    g = _s(spec.get("ground")); spec["ground"] = g if g in LIB["textures"] else "grass"
    s = _s(spec.get("sky")); spec["sky"] = s if s in SKY else "day"
    w = spec.get("water")
    if isinstance(w, dict):
        spec["water"] = {"level": _num(w.get("level"), 0, -20, 50)}
    elif w in (True, 1) or _s(w) in ("yes", "true", "sea", "lake"):
        spec["water"] = {"level": 0.0}
    else:
        spec["water"] = {"level": 0.0} if t["type"] in ("coast", "lake", "island") else None
    spec["fog"] = _num(spec.get("fog"), 0.25, 0, 1)
    title = re.sub(r"[\ufffd\x00-\x1f]", "", str(spec.get("title") or "")).strip()
    spec["title"] = title[:80]
    veg = spec.get("vegetation") if isinstance(spec.get("vegetation"), dict) else {}
    spec["vegetation"] = {k: (_s(v) if k == "tree_kind" else _num(v, 0.3, 0, 1)) for k, v in veg.items()}
    objs = []
    for o in spec.get("objects") or []:
        o = {"make": o} if isinstance(o, str) else (dict(o) if isinstance(o, dict) else None)
        if not o:
            continue
        a = _s(o.get("asset"))
        if a in LIB["models"] and LIB["models"][a]["kind"] in ("prop", "building", "ship", "rock"):
            o["asset"] = a; o.pop("make", None)
        else:
            text = str(o.get("make") or o.get("asset") or o.get("name") or "").strip()
            o.pop("asset", None)
            if not text or _s(text) in LAND_WORDS:
                continue
            o["make"] = text[:120]
        o["at"] = _s(o.get("at")) if _s(o.get("at")) in ATS else "any"
        for k in ("size", "x", "z", "dx", "dy", "dz", "rot"):
            if k in o:
                v = _num(o[k], None)
                if v is None:
                    o.pop(k)
                else:
                    o[k] = v
        if "size" in o:
            o["size"] = min(max(o["size"], 0.2), 80)
        if ("x" in o) != ("z" in o):
            o.pop("x", None); o.pop("z", None)
        objs.append(o)
    spec["objects"] = objs[:12]
    cam = spec.get("camera") if isinstance(spec.get("camera"), dict) else {}
    spec["camera"] = {k: _num(v, None) for k, v in cam.items() if _num(v, None) is not None}
    return spec


# ---------------- 본체 ----------------
def compose(spec, out_dir, seed=None):
    t0 = time.time(); os.makedirs(os.path.join(out_dir, "terrain"), exist_ok=True); spec = clean(spec)
    t = spec.get("terrain", {}) or {}; S = float(t.get("size", 240)); n = int(min(513, max(129, t.get("grid", 513))))
    seed = int(seed if seed is not None else t.get("seed", 1)); rng = np.random.default_rng(seed)
    W = (spec.get("water") or {}).get("level", 0.0) if spec.get("water") else None
    M = LIB["models"]; base = spec.get("ground", "grass") if spec.get("ground") in LIB["textures"] else "grass"
    sky = spec.get("sky", "day") if spec.get("sky") in SKY else "day"; fog = float(np.clip(spec.get("fog", 0.25), 0, 1))
    X, Z, Y = heightfield(t, n, S, rng); F = Field(Y, S)
    snow = base == "snow" or sky == "snow"; H = float(t.get("height", 20))

    # 주인공 물체: 자산 목록에 있으면 그것, 없으면 make(워커가 물체 엔진으로 만들어 objects/<id>.glb 로 넣음)
    objs, make = [], []
    for k, o in enumerate(spec.get("objects") or []):
        a = o.get("asset")
        if a in M and M[a]["kind"] in ("prop", "building", "ship", "rock"):
            v = M[a]["variants"][0]["size"]; s = float(o["size"]) / max(v) if o.get("size") else 1.0
            size = [round(c * s, 3) for c in v]; src = M[a]["file"]; oid = slug(a, k)
        else:
            text = o.get("make") or a or "object"; s0 = float(o.get("size") or 2.0); size = [s0, s0, s0]
            oid = slug(text, k); src = f"objects/{oid}.glb"; a = None
        x, z = (o["x"], o["z"]) if "x" in o and "z" in o else place_at(F, X, Z, o.get("at", "any"), W, rng)
        x += float(o.get("dx", 0)); z += float(o.get("dy", o.get("dz", 0)))
        r = max(size[0], size[2]) / 2
        ring = [(x + r * math.cos(q), z + r * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 9)[:-1]] + [(x, z)]
        gy = min(float(F.at(px, pz)) for px, pz in ring)
        on_water = W is not None and o.get("at") == "sea"
        if not on_water and r > 3:      # 큰 건물: 밑 땅을 고르게
            gy = float(np.median([F.at(px, pz) for px, pz in ring]))
            w = np.clip((r * 1.8 - np.hypot(X - x, Z - z)) / (r * 0.7), 0, 1); w = w * w * (3 - 2 * w)
            Y = Y * (1 - w) + gy * w; F = Field(Y, S)
        y = (W - 0.048 * size[1]) if on_water else gy - 0.08
        rot = float(o.get("rot", rng.uniform(0, 360)))
        ob = {"id": oid, "src": src, "position": [round(x, 3), round(y, 3), round(z, 3)], "rotation_y": round(rot, 1), "size": size}
        if a:
            ob["asset"] = a; ob["scale"] = round(s, 4)
        else:
            make.append({"id": oid, "prompt": text, "size": size, "position": ob["position"], "rotation_y": ob["rotation_y"]})
        objs.append(ob)
    heroes = [(o["position"][0], o["position"][2], max(o["size"][0], o["size"][2]) / 2, o["size"][1], o["position"][1]) for o in objs]

    # 카메라: 방향(az) 없으면 낮고 안 가리는 쪽(물 위·골짜기)을 고름
    cam = spec.get("camera") or {}
    if heroes:
        fx = float(np.mean([h[0] for h in heroes])); fz = float(np.mean([h[1] for h in heroes])); fy = float(np.mean([h[4] + 0.35 * h[3] for h in heroes]))
    else:
        fx = fz = 0.0; fy = float(F.at(0, 0)) + 2
    dist = float(cam.get("dist", S * 0.42)); hgt = float(cam.get("height", 10)); lens = float(cam.get("lens", 30))

    def view(q):
        x, z = fx + dist * math.cos(q), fz + dist * math.sin(q); y = max(float(F.at(x, z)), W if W is not None else -1e9) + hgt; up = 0.0
        for tt in np.linspace(0.05, 0.8, 24):
            px, pz = x + (fx - x) * tt, z + (fz - z) * tt
            up = max(up, (float(F.at(px, pz)) + 0.4 - (y + (fy - y) * tt)) / (1 - tt))
        return x, y, z, up
    azs = [math.radians(cam["az"])] if "az" in cam else list(np.radians(np.arange(0, 360, 15)))
    az = min(azs, key=lambda q: (lambda v: v[1] + 3 * v[3])(view(q)))
    cx, cy, cz, up = view(az); cy += min(up, dist * 0.5)

    # 땅 섞임 지도(R=바위 절벽, G=모래, B=눈, 나머지=바탕)
    jit = (fbm(n, rng, 4, 40) - 0.5)
    snowline = None if base == "snow" else (float(np.percentile(Y, 80)) if snow else None)
    sand = smooth(W + 1.6, W + 0.6, Y + jit * 5) if (W is not None and base != "sand") else np.zeros_like(Y)
    rock = smooth(0.86, 0.70, F.NY + jit * 0.28)
    snw = smooth(snowline - 3, snowline + 3, Y + jit * 40) if snowline is not None else np.zeros_like(Y)
    wr, ws, wn = rock * (1 - snw), sand * (1 - rock) * (1 - snw), snw
    splat = np.dstack([wr, ws, wn]); res = 512
    Image.fromarray((np.clip(splat, 0, 1) * 255).astype(np.uint8)).resize((res, res), Image.BILINEAR).save(os.path.join(out_dir, "terrain", "splat.png"), optimize=True)
    y0, y1 = float(Y.min()), float(Y.max())
    ((Y - y0) / max(y1 - y0, 1e-6) * 65535).round().astype("<u2").tofile(os.path.join(out_dir, "terrain", "height.u16"))

    # 식생·바위 흩뿌리기 (인스턴스: [x, y, z, 회전도, 배율, 변종])
    veg = spec.get("vegetation") or {}; wl = W if W is not None else -1e9
    hx = np.array([h[0] for h in heroes]) if heroes else np.zeros(0); hz = np.array([h[1] for h in heroes]) if heroes else np.zeros(0)
    hr = np.array([h[2] for h in heroes]) if heroes else np.zeros(0)

    def clear_of(p, extra):
        ok = np.ones(len(p), bool)
        for a_, b_, r_ in zip(hx, hz, hr):
            ok &= np.hypot(p[:, 0] - a_, p[:, 2] - b_) > r_ + extra
        return ok & (np.hypot(p[:, 0] - cx, p[:, 2] - cz) > 5)

    def corridor(p):
        d = np.array([fx - cx, fz - cz]); L = np.linalg.norm(d) + 1e-6; d /= L
        rel = p[:, [0, 2]] - [cx, cz]; tt = rel @ d / L; perp = np.abs(rel @ [-d[1], d[0]])
        return ~((tt > 0) & (tt < 0.92) & (perp < 2.5 + tt * L * 0.1))

    def scatter(count, near, radius):
        k = max(count * 6, 64)
        if near is None:
            xz = rng.uniform(-S * 0.47, S * 0.47, (k, 2))
        else:
            q = rng.uniform(0, 2 * math.pi, k); rr = radius * np.sqrt(rng.uniform(0, 1, k))
            xz = np.stack([near[0] + rr * np.cos(q), near[1] + rr * np.sin(q)], 1); xz = xz[(np.abs(xz) < S * 0.48).all(1)]
        y = F.at(xz[:, 0], xz[:, 1]); ny = F.at(xz[:, 0], xz[:, 1], F.NY)
        return np.stack([xz[:, 0], y, xz[:, 1], ny], 1)

    tree_asset = "pine" if (veg.get("tree_kind") == "pine" or (snow and veg.get("tree_kind") != "tree")) else "tree"
    rad = max(18.0, dist * 0.6)
    KINDS = [  # (자산, 수, 근처만?, 최소 간격, 조건, 배율 범위, 묻힘)
        (tree_asset, int(260 * float(veg.get("trees", 0.4))), None, 4.5,
         lambda p: (p[:, 1] > wl + 1.5) & (p[:, 3] > 0.84) & clear_of(p, 3) & corridor(p) & ((snowline is None) | (p[:, 1] < (snowline or 0) + 25)),
         (0.75, 1.25) if tree_asset == "pine" else (1.0, 1.7), 0.1),
        ("rocks", int(70 * float(veg.get("rocks", 0.3))), None, 3.0, lambda p: (p[:, 1] > wl - 0.5) & clear_of(p, 1), (0.6, 1.8), 0.15),
        ("boulder", int(10 * float(veg.get("rocks", 0.3))), None, 8.0, lambda p: (p[:, 1] > wl + 0.3) & clear_of(p, 2) & corridor(p), (1.5, 3.0), 0.2),
        ("cliffrock", int(90 * max(float(veg.get("rocks", 0.3)), 0.3)) if t.get("type") in ("coast", "mountain", "island") else 0, None, 5.0,
         lambda p: (p[:, 3] < 0.78) & (p[:, 1] > wl - 2) & clear_of(p, 2), (2.0, 4.5), 0.35),
        ("grass", 0 if snow else int(2600 * float(veg.get("grass", 0.4))), (fx, fz), 0.55,
         lambda p: (p[:, 1] > wl + 0.7) & (p[:, 3] > 0.86) & clear_of(p, 0.4) & corridor(p), (1.2, 2.6), 0.02),
        ("fern", 0 if snow else int(500 * float(veg.get("ferns", 0.2))), (fx, fz), 1.1, lambda p: (p[:, 1] > wl + 1) & (p[:, 3] > 0.86) & clear_of(p, 0.8) & corridor(p), (0.7, 1.4), 0.02),
        ("shrub", 0 if snow else int(260 * max(float(veg.get("ferns", 0.2)), float(veg.get("grass", 0.4)) * 0.5)), (fx, fz), 1.0,
         lambda p: (p[:, 1] > wl + 1) & (p[:, 3] > 0.86) & clear_of(p, 0.8) & corridor(p), (1.5, 3.2), 0.03),
        ("stump", int(10 * float(veg.get("trees", 0.4))) if not snow else 0, (fx, fz), 4.0, lambda p: (p[:, 1] > wl + 1) & (p[:, 3] > 0.88) & clear_of(p, 2) & corridor(p), (0.8, 1.3), 0.05),
    ]
    groups = []
    for asset, count, near, min_d, ok, (s0, s1), sink in KINDS:
        if count <= 0:
            continue
        ids = {"cliffrock": ["cliff_a", "cliff_b"], "shrub": ["shrub_a", "shrub_b"]}.get(asset, [asset])
        pts = scatter(count, near, rad if near else None); pts = poisson(pts[ok(pts)], min_d, count)
        if not len(pts):
            continue
        pick = rng.integers(0, len(ids), len(pts))
        for gi, mid in enumerate(ids):
            p = pts[pick == gi]
            if not len(p):
                continue
            nv = len(M[mid]["variants"]); m = len(p); sc = rng.uniform(s0, s1, m)
            hgt_ = np.array([M[mid]["variants"][v]["size"][1] for v in range(nv)])
            var = rng.integers(0, nv, m); yy = p[:, 1] - sink * sc * hgt_[var]
            items = np.stack([p[:, 0], yy, p[:, 2], rng.uniform(0, 360, m), sc, var], 1)
            groups.append({"asset": mid, "kind": M[mid]["kind"], "items": [[round(float(a), 2) for a in it[:5]] + [int(it[5])] for it in items]})

    # 하늘·해·안개
    hd = LIB["hdris"][SKY[sky][0]]; dh = hd if SKY[sky][0] in ("day", "clear", "overcast") else LIB["hdris"]["day"]; el = float(hd["sun"]["elevation"]) if sky not in ("overcast", "night") else (35.0 if sky == "overcast" else -20.0)
    sun_az = math.degrees(az) + (145 if sky in ("sunset", "night") else 75)
    hour = 18 - 12 / math.pi * math.asin(max(-1, min(1, el / 62)))
    hz = np.array(hd["horizon"], float); hz = hz / max(hz.max(), 1e-6)
    info = {
        "version": VERSION, "title": spec.get("title", ""), "seed": seed, "size": S,
        "terrain": {"height": "terrain/height.u16", "n": n, "min": round(y0, 3), "max": round(y1, 3), "splat": "terrain/splat.png",
                    "layers": [LIB["textures"][r] for r in (base, "rock" if snow else "cliff", "sand", "snow")], "skirt": {"height": H, "seed": seed}},
        "water": None if W is None else {"level": W, "color": [0.02, 0.075, 0.085], "normal": LIB["water_normal"]},
        "sky": {"name": sky, "hdri": hd["file"], "hdri_sun_azimuth": hd["sun"]["azimuth"],
                "day_hdri": dh["file"], "day_hdri_sun_azimuth": dh["sun"]["azimuth"],
                "sunset_hdri": LIB["hdris"]["sunset"]["file"], "sunset_hdri_sun_azimuth": LIB["hdris"]["sunset"]["sun"]["azimuth"],
                "night_hdri": LIB["hdris"]["night"]["file"], "night_hdri_sun_azimuth": LIB["hdris"]["night"]["sun"]["azimuth"],
                "overcast": sky == "overcast"},
        "sun": {"azimuth": round(sun_az % 360, 2), "elevation": round(el, 2), "color": hd["sun"]["color"]},
        "time": round(hour, 2),
        "fog": {"amount": fog, "density": round(0.0045 * fog * fog, 6), "falloff": round(1 / (0.35 * H + 15), 5),
                "base": round(W if W is not None else y0, 2), "color": [round(float(c), 4) for c in hz]},
        "camera": {"position": [round(cx, 3), round(cy, 3), round(cz, 3)], "target": [round(fx, 3), round(fy, 3), round(fz, 3)],
                   "fov_h": round(math.degrees(2 * math.atan(18 / lens)), 2)},
        "instances": groups, "objects": objs,
        "models": {g["asset"]: {k: M[g["asset"]][k] for k in ("kind", "file", "variants")} for g in groups},
    }
    json.dump(info, open(os.path.join(out_dir, "scene.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    files = ["scene.json", "terrain/height.u16", "terrain/splat.png"]
    return {"files": files, "make": make, "seconds": round(time.time() - t0, 3),
            "counts": {g["asset"]: len(g["items"]) for g in groups}}


EXAMPLES = {
    "coast": {"title": "해질녘 해안 절벽 위 등대 마을", "terrain": {"type": "coast", "size": 240, "height": 24, "seed": 7}, "ground": "grass", "water": {"level": 0},
              "sky": "sunset", "fog": 0.35, "vegetation": {"trees": 0.25, "tree_kind": "tree", "grass": 0.5, "ferns": 0.3, "rocks": 0.4},
              "objects": [{"asset": "lighthouse", "at": "cliff", "size": 30}, {"asset": "barrels", "at": "cliff", "dx": -14, "dy": 4}, {"asset": "ship", "at": "sea", "rot": 70}],
              "camera": {"az": -40, "dist": 100, "height": 40, "lens": 30}},
    "camping": {"title": "숲속 호숫가 캠핑장", "terrain": {"type": "lake", "size": 200, "height": 16, "seed": 3}, "ground": "forest", "water": {"level": 0}, "sky": "day",
                "fog": 0.2, "vegetation": {"trees": 0.6, "tree_kind": "pine", "grass": 0.5, "ferns": 0.5, "rocks": 0.3},
                "objects": [{"asset": "firepit", "at": "shore"}, {"asset": "table", "at": "shore", "dx": 3.5, "dy": 2.5, "rot": 20}, {"asset": "log", "at": "shore", "dx": -2.8, "dy": 1.2, "rot": 80},
                            {"asset": "lantern", "at": "shore", "dx": 1.3, "dy": -1.1, "size": 0.35}, {"make": "pair of brown hiking boots", "at": "shore", "dx": -1.0, "dy": -1.6, "size": 0.32, "rot": 40}],
                "camera": {"dist": 14, "height": 2.0, "lens": 35}},
    "snowcastle": {"title": "눈 덮인 산속 성", "terrain": {"type": "mountain", "size": 300, "height": 70, "seed": 11}, "ground": "snow", "sky": "snow", "fog": 0.3,
                   "vegetation": {"trees": 0.8, "tree_kind": "pine", "rocks": 0.4}, "objects": [{"asset": "castle", "at": "top", "rot": 30}],
                   "camera": {"dist": 150, "height": 45, "lens": 35}},
}


def selftest(root):
    for name, spec in EXAMPLES.items():
        out = os.path.join(root, name); r = compose(spec, out)
        info = json.load(open(os.path.join(out, "scene.json"), encoding="utf-8"))
        assert info["version"] == VERSION and r["seconds"] < 3, (name, r["seconds"])
        for f in r["files"]:
            assert os.path.getsize(os.path.join(out, f)) > 100, f
        assert os.path.getsize(os.path.join(out, "terrain/height.u16")) == info["terrain"]["n"] ** 2 * 2
        assert sum(len(g["items"]) for g in info["instances"]) > 50 and info["objects"], name
        c, tg = np.array(info["camera"]["position"]), np.array(info["camera"]["target"]); assert np.linalg.norm(c - tg) > 3
        print(f"{name}: {r['seconds']}s, objects {len(info['objects'])}, make {len(r['make'])}, " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()))
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--selftest"]:
        selftest(a[1] if len(a) > 1 else os.path.join(HERE, "_selftest"))
    else:
        sd = int(a[a.index("--seed") + 1]) if "--seed" in a else None
        print(json.dumps(compose(json.load(open(a[0], encoding="utf-8")), a[1], sd), ensure_ascii=False))
