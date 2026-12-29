"""DOMINION 엔진: 장면 설계(spec) -> 장면 꾸러미(scene.json + 지형 파일). 순수 파이썬(numpy, PIL, scipy). Blender 없음.

    from compose import compose
    r = compose(spec, "out/scene1", seed=7)   # -> {"files": [...], "make": [{"id","prompt","size","position","rotation_y"}]}

    python compose.py spec.json <out_dir> [--seed N]
    python compose.py --selftest [out_root]

좌표: three.js 와 같음(Y 위, 미터). 지형은 원점 가운데 정사각형(크기 size). 높이 파일 행 = z(-size/2 -> +size/2), 열 = x.
지형 종류: coast lake mountain island flat hills (v2) + desert valley beach mesa farmland village (v3).
마을·농지는 길·광장·밭과 집·울타리·가로등 같은 구조물을 스스로 놓는다(instances, kind building/prop).
"""
import json, math, os, re, sys, time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt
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


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


def shore(Y, W, k=0.65, w=2.5):
    """물가 근처 기울기만 완만하게(모래사장이 넓어짐). 단조 증가라 모양은 유지."""
    t = Y - W; return W + t - k * w * np.tanh(t / w)


def meander(xs, S, rng, a1=0.07, a2=0.03):
    p1, p2 = rng.uniform(0, 6.3, 2)
    return S * a1 * np.sin(2 * np.pi * xs / (S * 0.95) + p1) + S * a2 * np.sin(2 * np.pi * xs / (S * 0.41) + p2)


def heightfield(t, n, S, rng):
    xs = np.linspace(-S / 2, S / 2, n); X, Z = np.meshgrid(xs, xs)          # X: 열(동쪽 +x), Z: 행(+z)
    f = fbm(n, rng); d = fbm(n, rng, 4, 12); H = float(t.get("height", 20)); kind = t.get("type", "hills"); aux = {}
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
    elif kind == "island":     # 가운데 섬, 둘레는 넓은 모래사장
        r = np.hypot(X, Z) / (S * 0.36)
        Y = shore((H + 4) * np.clip(1 - r ** 2, -0.3, 1) * (0.5 + f) - 4 + d, 0.0)
    elif kind == "flat":
        Y = 3 * f + d
    elif kind == "desert":     # 모래언덕: 완만한 바람받이 + 30도 안팎 미끄럼면, 언덕 사이 평지
        a = rng.uniform(0, np.pi); lam = 52.0; u = X * math.cos(a) + Z * math.sin(a)
        fr = ((u + (fbm(n, rng, 4, 3) - 0.5) * lam * 1.4) / lam) % 1.0
        prof = np.where(fr < 0.74, (fr / 0.74) ** 1.5, (1 - fr) / 0.26)
        amp = 0.2 + 0.8 * smooth(0.3, 0.7, fbm(n, rng, 3, 3))
        Y = H * 0.42 * prof * amp + H * 0.3 * f + d * 0.6
    elif kind == "valley":     # 강 골짜기: x 방향으로 굽이치는 강(물 높이 0) + 둔치 + 양쪽 비탈
        zc = meander(xs, S, rng); dist = np.abs(Z - zc[None, :]) / np.sqrt(1 + np.gradient(zc, xs) ** 2)[None, :]
        w = 5.0 + 2.0 * value_noise(n, 3, rng)
        river = -2.0 * (1 - np.clip(dist / w, 0, 1) ** 2) + 0.9 * smooth(w, w + 4, dist)
        plain = 0.9 + 0.5 * d + smooth(w + 8, S * 0.45, dist) ** 1.3 * H * (0.55 + 0.7 * f)
        Y = river + (plain - 0.9) * smooth(w + 2, w + 8, dist)
        aux = {"river_d": dist - w, "river": np.stack([xs, zc], 1), "river_w": w}
    elif kind == "beach":      # 모래사장: -z 쪽 바다, 완만한 모래, 뒤로 낮은 언덕과 풀밭
        s = Z - (-S * 0.12 + (value_noise(n, 3, rng) - 0.5) * S * 0.12)
        Y = np.where(s < 0, s * 0.05, s * 0.028) + H * 0.6 * smooth(S * 0.1, S * 0.42, s) * (0.4 + f) + d * 0.5 * smooth(0, 25, s)
        Y = np.maximum(Y, -9.0)
    elif kind == "mesa":       # 메사·협곡: 계단 같은 평평한 고원 + 가파른 벼랑 + 굽이진 마른 골짜기
        g = fbm(n, rng, 5, 2) + (d - 0.5) * 0.05; g = np.clip((g - np.percentile(g, 3)) / (np.percentile(g, 97) - np.percentile(g, 3)), 0, 1)
        lv = 2.4 * g; k = np.floor(lv); Y = H * (k + smooth(0.78, 0.96, lv - k)) / 2.4 + 1.2 * d
        zc = meander(xs, S, rng, 0.08, 0.04); dist = np.abs(Z - zc[None, :]); w = 9.0 + 4.0 * value_noise(n, 3, rng)
        floor = float(np.percentile(Y, 2)) - 1.5; Y = floor + (Y - floor) * smooth(w, w + 7, dist) + 0.6 * d
        aux = {"canyon_d": dist - w}
    elif kind == "farmland":   # 들판·농지: 아주 완만한 구릉(밭·길은 lay_farm 이 만듦)
        Y = H * 0.35 * f + d * 0.5
    elif kind == "village":    # 마을: 완만한 땅(길·광장·집터는 lay_village 가 만듦)
        Y = H * 0.3 * f + d * 0.4
    else:
        Y = H * f + d * 1.5
    return X, Z, Y, aux


class Field:
    def __init__(s, Y, S):
        s.Y, s.S, s.n = Y, S, Y.shape[0]
        gz, gx = np.gradient(Y, S / (s.n - 1)); s.NY = 1 / np.sqrt(1 + gx ** 2 + gz ** 2)

    def at(s, x, z, A=None):
        return bil(s.Y if A is None else A, s.S, x, z)


def bil(A, S, x, z):
    n = A.shape[0]
    fx = np.clip((np.asarray(x, float) + S / 2) / S * (n - 1), 0, n - 1.001)
    fz = np.clip((np.asarray(z, float) + S / 2) / S * (n - 1), 0, n - 1.001)
    j = fx.astype(int); i = fz.astype(int); u = fx - j; v = fz - i
    return (A[i, j] * (1 - u) + A[i, j + 1] * u) * (1 - v) + (A[i + 1, j] * (1 - u) + A[i + 1, j + 1] * u) * v


def window(n, S, x, z, r):
    """(x, z) 둘레 r 안 격자 조각과 그 칸들의 x·z 거리."""
    c = S / (n - 1)
    j0, j1 = max(0, int((x - r + S / 2) / c)), min(n, int((x + r + S / 2) / c) + 2)
    i0, i1 = max(0, int((z - r + S / 2) / c)), min(n, int((z + r + S / 2) / c) + 2)
    return (slice(i0, i1), slice(j0, j1)), -S / 2 + np.arange(j0, j1) * c - x, -S / 2 + np.arange(i0, i1) * c - z


def flatten(Y, S, x, z, r_in, r_out, h=None):
    sl, dx, dz = window(Y.shape[0], S, x, z, r_out); d = np.hypot(dx[None, :], dz[:, None]); sub = Y[sl]
    if h is None:
        h = float(np.median(sub[d < r_in])) if (d < r_in).any() else float(bil(Y, S, x, z))
    w = smooth(r_out, r_in, d); Y[sl] = sub * (1 - w) + h * w
    return h


def mark_rect(A, S, x, z, w, d, th, pad=1.0):
    """돌린 직사각형(가로 w, 깊이 d, 회전 th 라디안, three.js Y축 규칙) 자리를 A 에 1 로 표시(가장자리 pad m 부드럽게)."""
    sl, dx, dz = window(A.shape[0], S, x, z, math.hypot(w, d) / 2 + pad); XX, ZZ = np.meshgrid(dx, dz)
    lx = XX * math.cos(th) - ZZ * math.sin(th); lz = XX * math.sin(th) + ZZ * math.cos(th)
    A[sl] = np.maximum(A[sl], smooth(pad, 0, np.maximum(np.abs(lx) - w / 2, np.abs(lz) - d / 2)))


def place_at(F, X, Z, kind, W, rng, aux=None, lay=None):
    S, Y, NY = F.S, F.Y, F.NY
    inner = (np.abs(X) < S * 0.3) & (np.abs(Z) < S * 0.3)
    land = Y > (W if W is not None else -1e9) + 0.6; flat = NY > 0.93
    if lay is not None and lay.get("block") is not None:
        flat &= lay["block"] < 0.5

    def pick(mask, score):
        idx = np.flatnonzero(mask.ravel())
        if not len(idx):
            idx = np.flatnonzero((inner & land).ravel()) if (inner & land).any() else np.arange(Y.size)
        i = idx[np.argmax(score.ravel()[idx])]
        return float(X.ravel()[i]), float(Z.ravel()[i])
    if kind == "center" and lay is not None and lay.get("square") is not None:
        return tuple(lay["square"])
    if kind == "cliff":
        hi = Y > np.percentile(Y[inner], 70) - 2
        x, z = pick(inner & flat & hi & (np.abs(X) < S * 0.15), -Z)
        return x, z + 10
    if kind == "sea":
        x, z = pick(inner & (Y < (W or 0) - 2.5) & (np.abs(X) < S * 0.2), Z)
        return x, z - 22
    if kind in ("shore", "river"):
        if aux and "river_d" in aux:          # 강 골짜기: 강가 둔치
            return pick(inner & flat & land & (aux["river_d"] > 3) & (aux["river_d"] < 9), -np.hypot(X, Z))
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


def slug(s, k):
    s = re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")[:32] or "obj"
    return f"{k}-{s}"


def size_of(a):
    return LIB["models"][a]["variants"][0]["size"] if a in LIB["models"] else [4, 4, 4]


# ---------------- 마을·농지 배치 ----------------
def lay_village(Y, S, rng, W, want_well):
    """큰길(+옆길·골목), 가운데 광장, 길 따라 집터(평평하게)와 집·울타리·마당 소품·뒷마당 나무·가로등. Y 를 고침."""
    n = Y.shape[0]; xs = np.linspace(-S / 2, S / 2, n); XX, ZZ = np.meshgrid(xs, xs); items = {}
    add = lambda a, x, z, rot, sc=1.0: items.setdefault(a, []).append([float(x), float(z), float(rot) % 360, float(sc)])
    a = rng.uniform(0, math.pi); dv = np.array([math.cos(a), math.sin(a)]); nv = np.array([-dv[1], dv[0]])
    ts = np.arange(-S * 0.75, S * 0.75 + 0.1, 1.5); bend, ph = rng.uniform(5, 12) * rng.choice([-1, 1]), rng.uniform(0, 6.3)
    main = ts[:, None] * dv + nv * (bend * np.sin(ts / (S * 0.5) * math.pi + ph))[:, None]
    c0 = main[np.argmin(np.hypot(main[:, 0], main[:, 1]))]
    ts2 = np.arange(-S * 0.38, S * 0.38 + 0.1, 1.5); b2 = rng.uniform(3, 8)
    roads = [(main, 2.6), (c0 + ts2[:, None] * nv + dv * (b2 * np.sin(ts2 / (S * 0.38) * 1.7))[:, None], 2.0)]
    if rng.random() < 0.75:                       # 골목 하나 더
        k0 = int(np.clip(np.argmin(np.hypot(*(main - c0).T)) + rng.choice([-1, 1]) * int(S * 0.2 / 1.5), 0, len(main) - 1))
        roads.append((main[k0] + rng.choice([-1, 1]) * np.arange(0, S * 0.3, 1.5)[:, None] * nv, 1.7))
    P = np.stack([XX.ravel(), ZZ.ravel()], 1); D = np.full(n * n, np.inf); trees = []
    for pts, hw in roads:
        tr = cKDTree(pts); trees.append((tr, hw)); D = np.minimum(D, tr.query(P, distance_upper_bound=16.0, workers=-1)[0] - hw)
    D = np.minimum(D, 30.0).reshape(n, n)                               # 먼 곳은 30 m (inf 면 보간이 nan)
    Y += (gaussian_filter(Y, 6.0) - Y) * smooth(6.0, 0.5, D)           # 길 가로 기울기 없앰
    flatten(Y, S, c0[0], c0[1], 12.5, 22)
    sq = smooth(13.5, 11.5, np.hypot(XX - c0[0], ZZ - c0[1]))
    block = np.maximum(smooth(1.4, 0.0, D), sq)
    foot = []

    def free(x, z, r):
        return abs(x) < S * 0.43 and abs(z) < S * 0.43 and math.hypot(x - c0[0], z - c0[1]) > 14 + r and \
            all(math.hypot(x - p, z - q) > r + rr + 1.2 for p, q, rr in foot)
    pool = ["house_plaster"] * 3 + ["cottage_stone"] * 3 + ["house_timber"] * 2 + ["cabin_log", "shed"]
    pool = [h for h in pool if h in LIB["models"]]
    yard = [p for p in ("wine_barrel", "crate_b", "cart", "planter", "bucket", "barrels") if p in LIB["models"]]
    gtrees = [p for p in ("tree", "jacaranda", "broadleaf") if p in LIB["models"]]
    lamps = 0
    for ri, (pts, hw) in enumerate(roads):
        k = int(rng.integers(4, 9))
        while k < len(pts) - 3 and pool:
            p = pts[k]; t = pts[k + 2] - pts[k - 2]; t = t / np.linalg.norm(t); nr = np.array([-t[1], t[0]]); step = 11
            for sd in (-1, 1):
                if rng.random() < 0.15:
                    continue
                hid = pool[rng.integers(len(pool))]; sz = size_of(hid); wd, dp = sz[0], sz[2]; r = math.hypot(wd, dp) / 2
                q = p + sd * nr * (hw + 2.4 + rng.uniform(0, 2.5) + dp / 2); fwd = -sd * nr; th = math.atan2(fwd[0], fwd[1])
                lx = np.array([math.cos(th), -math.sin(th)])
                corners = [q + lx * (cx * wd / 2) - fwd * (cz * dp / 2) for cx in (-1, 1) for cz in (-1, 1)]
                if not free(q[0], q[1], r) or min(bil(D, S, c[0], c[1]) for c in corners) < 0.8:
                    continue
                if bil(Y, S, q[0], q[1]) < (W if W is not None else -1e9) + 1.2:
                    continue
                foot.append((q[0], q[1], r)); flatten(Y, S, q[0], q[1], r + 0.8, r + 5.0)
                add(hid, q[0], q[1], math.degrees(th)); mark_rect(block, S, q[0], q[1], wd + 1.2, dp + 1.2, th, 1.5)
                step = max(step, int((wd + 5) / 1.5))
                if rng.random() < 0.55 and "fence" in LIB["models"]:      # 뒤·옆 울타리
                    bx, bz = wd / 2 + 2.0, dp / 2 + 3.0
                    for e0, e1 in (((-bx, -bz), (bx, -bz)), ((-bx, -bz), (-bx, bz * 0.4)), ((bx, -bz), (bx, bz * 0.4))):
                        a0 = q + lx * e0[0] + fwd * e0[1]; a1 = q + lx * e1[0] + fwd * e1[1]; L = float(np.linalg.norm(a1 - a0)); u = (a1 - a0) / L
                        for s_ in range(max(1, round(L / 3.1))):
                            c = a0 + u * (s_ + 0.5) * L / max(1, round(L / 3.1))
                            if bil(D, S, c[0], c[1]) > 0.6:
                                add("fence", c[0], c[1], math.degrees(math.atan2(-u[1], u[0])), L / max(1, round(L / 3.1)) / 3.14)
                if yard and rng.random() < 0.7:
                    c = q + lx * rng.choice([-1, 1]) * (wd / 2 + 1.3) + fwd * rng.uniform(-dp / 3, dp / 3)
                    add(yard[rng.integers(len(yard))], c[0], c[1], rng.uniform(0, 360))
                if gtrees and rng.random() < 0.6:
                    c = q - fwd * (dp / 2 + rng.uniform(5, 9)) + lx * rng.uniform(-wd / 2, wd / 2); tid = gtrees[rng.integers(len(gtrees))]
                    if bil(D, S, c[0], c[1]) > 3:
                        add(tid, c[0], c[1], rng.uniform(0, 360), rng.uniform(*TREE_SCALE.get(tid, (1, 1.5))))
            if ri == 0 and "streetlamp" in LIB["models"] and lamps < 14:     # 큰길 가로등(한 칸마다 양쪽 번갈아)
                sd = 1 if lamps % 2 else -1; c = p + sd * nr * (hw + 0.9)
                if abs(c[0]) < S * 0.45 and abs(c[1]) < S * 0.45 and block[int(round((c[1] + S / 2) / S * (n - 1))), int(round((c[0] + S / 2) / S * (n - 1)))] < 0.9:   # 밖이면 먼저 거름(12-29 '대도시' index 560 오류)
                    add("streetlamp", c[0], c[1], math.degrees(math.atan2(-sd * nr[0], -sd * nr[1]))); lamps += 1
            k += step
    # 광장: 우물(가운데 주인공이 없을 때), 길 사이로 노점·벤치
    dirs = [math.atan2(v[1], v[0]) for v in (dv, -dv, nv, -nv)]
    gaps = sorted(a_ % (2 * math.pi) for a_ in dirs); mids = [(g0 + ((g1 - g0) % (2 * math.pi)) / 2) for g0, g1 in zip(gaps, gaps[1:] + gaps[:1])]
    if want_well and "well" in LIB["models"]:
        add("well", c0[0], c0[1], rng.uniform(0, 360))
    for j, m in enumerate(mids):
        c = c0 + 9.5 * np.array([math.cos(m), math.sin(m)]); fwd = (c0 - c) / 9.5
        if j % 2 == 0 and "market_stall" in LIB["models"]:
            add("market_stall", c[0], c[1], math.degrees(math.atan2(fwd[0], fwd[1])))
        elif "bench" in LIB["models"]:
            c = c0 + 11.0 * np.array([math.cos(m), math.sin(m)]); add("bench", c[0], c[1], math.degrees(math.atan2(fwd[0], fwd[1])))
    if "cart" in LIB["models"]:
        m = mids[1] + 0.35; c = c0 + 10.5 * np.array([math.cos(m), math.sin(m)]); add("cart", c[0], c[1], rng.uniform(0, 360))
    G = smooth(0.9, -0.4, D + (value_noise(n, 40, rng) - 0.5) * 0.8)
    return {"G": G, "B": sq, "block": block, "items": items, "square": (float(c0[0]), float(c0[1])), "roads": D}


def lay_farm(Y, S, rng, W, _want):
    """반듯한 밭(갈아엎은 밭·풀밭·건초밭), 흙길, 길가 나무 줄, 가운데 농가(집·헛간·창고·우물·수레·건초)."""
    n = Y.shape[0]; xs = np.linspace(-S / 2, S / 2, n); XX, ZZ = np.meshgrid(xs, xs); items = {}
    add = lambda a, x, z, rot, sc=1.0: items.setdefault(a, []).append([float(x), float(z), float(rot) % 360, float(sc)])
    rot = int(rng.integers(0, 2)); U, V = (XX, ZZ) if rot == 0 else (ZZ, XX)      # 밭은 축에 맞춤(밭고랑 그림 방향과 같게)
    w2 = (lambda u, v: (u, v)) if rot == 0 else (lambda u, v: (v, u))
    du, dvv = rng.uniform(48, 64), rng.uniform(34, 46); u0, v0 = rng.uniform(0, du), rng.uniform(0, dvv)
    fu, fv = (U - u0) / du, (V - v0) / dvv; iu, iv = np.floor(fu), np.floor(fv); lu = np.round(fu)
    hsh = lambda a, b: (((a.astype(np.int64) + 1000) * 73856093) ^ ((b.astype(np.int64) + 1000) * 19349663)) % 997 / 997.0
    keep = hsh(lu, iv) < 0.55
    D = np.minimum(np.abs(fv - np.round(fv)) * dvv, np.where(keep, np.abs(fu - lu) * du, 1e9)) - 1.6
    Y += (gaussian_filter(Y, 5.0) - Y) * smooth(5.0, 0.4, D)
    kind = hsh(iu + 7, iv + 3)                    # 밭 종류: <0.5 갈아엎은 밭, <0.72 건초밭, 나머지 풀밭
    B = (kind < 0.5) * smooth(2.0, 4.5, D)
    block = smooth(1.4, 0.0, D)
    # 농가: 가운데에서 가까운 칸, 길(v 줄) 바로 옆
    uc = (math.floor((0 - u0) / du) + 0.5) * du + u0; vl = round((0 - v0) / dvv) * dvv + v0
    face = math.degrees(math.atan2(*(w2(0.0, -1.0))))
    farm = [("house_timber", uc - 9, vl + 1.6 + 3.0 + 4.3), ("barn", uc + 9, vl + 1.6 + 4.0 + 6.5), ("shed", uc - 1, vl + 26), ("well", uc - 1, vl + 13),
            ("cart", uc + 3.5, vl + 7.5), ("hay_bale", uc + 16, vl + 6), ("hay_bale", uc + 17.5, vl + 8), ("hay_bale", uc + 15.8, vl + 9.6)]
    cx, cz = w2(uc, vl + 12); flatten(Y, S, cx, cz, 17, 28)
    for a, u, v in farm:
        if a in LIB["models"]:
            x, z = w2(u, v); add(a, x, z, face + (rng.uniform(0, 360) if a in ("cart", "hay_bale") else 0)); s = size_of(a)
            mark_rect(block, S, x, z, s[0] + 1, s[2] + 1, math.radians(face), 1.5)
    yard = smooth(24, 19, np.hypot(XX - cx, ZZ - cz)); B *= 1 - yard
    if "fence" in LIB["models"]:                  # 농가 마당 울타리(길 쪽은 열어 둠)
        for (a0, a1) in (((uc - 17, vl + 31), (uc + 19, vl + 31)), ((uc - 17, vl + 5), (uc - 17, vl + 31)), ((uc + 19, vl + 5), (uc + 19, vl + 31))):
            p0, p1 = np.array(w2(*a0)), np.array(w2(*a1)); L = float(np.linalg.norm(p1 - p0)); u = (p1 - p0) / L; m = max(1, round(L / 3.1))
            for s_ in range(m):
                c = p0 + u * (s_ + 0.5) * L / m
                if abs(c[0]) < S * 0.47 and abs(c[1]) < S * 0.47:
                    add("fence", c[0], c[1], math.degrees(math.atan2(-u[1], u[0])), L / m / 3.14)
    # 건초밭에 건초 더미, 길가 나무 줄
    cells = {(int(a_), int(b_)) for a_, b_ in zip(iu[::16, ::16].ravel(), iv[::16, ::16].ravel())}
    for (a_, b_) in cells:
        k_ = hsh(np.array([a_ + 7]), np.array([b_ + 3]))[0]
        if 0.5 <= k_ < 0.72 and "hay_bale" in LIB["models"]:
            for _ in range(int(rng.integers(3, 8))):
                u, v = u0 + (a_ + rng.uniform(0.15, 0.85)) * du, v0 + (b_ + rng.uniform(0.2, 0.8)) * dvv; x, z = w2(u, v)
                if abs(x) < S * 0.46 and abs(z) < S * 0.46 and bil(block, S, x, z) < 0.3:
                    add("hay_bale", x, z, rng.uniform(0, 360), rng.uniform(0.9, 1.1))
    trs = [p for p in ("broadleaf", "jacaranda", "tree") if p in LIB["models"]]
    for j in range(-6, 7):
        if trs and hsh(np.array([j + 40]), np.array([3]))[0] < 0.35:
            v = v0 + j * dvv + 3.6
            for u in np.arange(-S / 2 + 4, S / 2 - 4, rng.uniform(9, 13)):
                x, z = w2(u + rng.uniform(-1.5, 1.5), v + rng.uniform(-0.6, 0.6)); tid = trs[rng.integers(len(trs))]
                if abs(z) < S * 0.47 and abs(x) < S * 0.47 and bil(block, S, x, z) < 0.3 and rng.random() < 0.8:
                    add(tid, x, z, rng.uniform(0, 360), rng.uniform(*TREE_SCALE.get(tid, (1, 1.5))))
    G = smooth(0.9, -0.4, D + (value_noise(n, 40, rng) - 0.5) * 0.8)
    block = np.maximum(block, (kind < 0.5) * smooth(2.5, 4.0, D) * 0.6)        # 갈아엎은 밭에는 풀·덤불 안 심음(0.6), 나무는 막음
    return {"G": G, "B": B, "block": block, "items": items, "square": None, "roads": D}


# ---------------- 지형 종류별 땅·식생 ----------------
NEW_TYPES = ("desert", "valley", "beach", "mesa", "farmland", "village")
TYPES = ("coast", "lake", "mountain", "island", "flat", "hills") + NEW_TYPES
TYPE_WORDS = {"dune": "desert", "dunes": "desert", "sand dunes": "desert", "sahara": "desert", "river": "valley", "river valley": "valley",
              "canyon": "mesa", "plateau": "mesa", "farm": "farmland", "field": "farmland", "fields": "farmland", "town": "village",
              "plain": "flat", "plains": "flat", "seaside": "beach", "shore": "beach", "sea": "coast", "ocean": "coast"}
GROUND_WORDS = {"dirt": "drygravel", "mud": "drygravel", "gravel": "drygravel", "red sand": "redsand", "field": "meadow"}
TREE_KINDS = {"tree": ["tree"], "pine": ["pine"], "broadleaf": ["broadleaf", "jacaranda"], "palm": ["palm"], "dead": ["deadtree"],
              "desert": ["quiver", "palm"], "mixed": ["tree", "broadleaf", "pine"]}
TREE_SCALE = {"tree": (1.0, 1.7), "pine": (0.75, 1.25), "broadleaf": (1.5, 2.4), "jacaranda": (0.42, 0.7), "palm": (2.6, 4.2),
              "quiver": (1.1, 1.9), "deadtree": (0.3, 0.5), "cactus": (0.75, 1.3)}
PAL0 = dict(tree=["tree"], shrub=["shrub_a", "shrub_b"], fern=["fern"], grass=["grass"], flower=["flowers_a", "flowers_b", "dandelion"],
            rock=["rocks"], boulder=["boulder"], cliff=["cliff_a", "cliff_b"], plant=[], debris=["stump"], flowers=0.15)
DRY = dict(shrub=["bush_dry", "succulent_b"], fern=["succulent_a"], grass=[], flower=["flowers_c"], rock=["dstones"], boulder=["dboulder_a", "dboulder_b"],
           cliff=["dcliff_a", "dcliff_b"], plant=["cactus"], debris=["drybranch"])
PAL = {"coast": dict(flowers=0.12), "lake": dict(flower=["dandelion", "flowers_b"], flowers=0.12), "mountain": dict(tree=["pine"], flowers=0.05),
       "island": dict(tree=["palm", "broadleaf"], shrub=["shrub_b", "succulent_b"], flower=["flowers_a"]),
       "beach": dict(tree=["palm"], shrub=["succulent_b", "shrub_b"], fern=["succulent_a"], flower=["flowers_a"], flowers=0.1),
       "flat": dict(flower=["flowers_a", "flowers_b", "flowers_c", "dandelion"], flowers=0.3), "hills": dict(flowers=0.2),
       "desert": dict(DRY, tree=["quiver", "palm"], flowers=0.05), "mesa": dict(DRY, tree=["deadtree", "quiver"], flowers=0.03),
       "valley": dict(tree=["broadleaf", "tree", "jacaranda"], fern=["fern", "nettle"], flower=["flowers_b", "flowers_c", "dandelion"], flowers=0.3),
       "farmland": dict(tree=["broadleaf", "jacaranda"], flowers=0.25), "village": dict(tree=["tree", "jacaranda", "broadleaf"], flower=["flowers_a", "flowers_b", "flowers_c"], flowers=0.3)}
LAYERS = {"desert": ("desert", "strata", "drygravel", "redsand"), "mesa": ("redground", "strata", "redsand", "drygravel"),
          "valley": (None, "cliff", "riverbed", "forest"), "beach": (None, "rock", "sand", "sand"), "farmland": (None, "rock", "path", "furrows"),
          "village": (None, "rock", "path", "cobble")}
STATIC = ("prop", "building", "ship", "rock", "plant", "tree")


# ---------------- spec 다듬기 (작은 LLM 출력 대비) ----------------
ATS = ("cliff", "sea", "shore", "top", "center", "any", "river")
LAND_WORDS = {"pond", "lake", "river", "sea", "ocean", "oasis", "beach", "hill", "hills", "mountain", "water", "island", "desert", "dune", "dunes",
              "forest", "grass", "tree", "trees", "rock", "rocks", "sand", "snow", "sky", "cloud", "clouds", "fog", "ground", "road", "field", "village"}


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
    ty = TYPE_WORDS.get(_s(t.get("type")), _s(t.get("type")))
    t["type"] = ty if ty in TYPES else "hills"
    t["size"] = _num(t.get("size"), 240, 80, 600); t["height"] = _num(t.get("height"), 20, 0, 120)
    if "seed" in t:
        t["seed"] = int(_num(t["seed"], 1))
    spec["terrain"] = t
    g = GROUND_WORDS.get(_s(spec.get("ground")), _s(spec.get("ground"))); spec["ground"] = g if g in LIB["textures"] else "grass"
    s = _s(spec.get("sky")); spec["sky"] = s if s in SKY else "day"
    w = spec.get("water")
    if isinstance(w, dict):
        spec["water"] = {"level": _num(w.get("level"), 0, -20, 50)}
    elif w in (True, 1) or _s(w) in ("yes", "true", "sea", "lake", "river"):
        spec["water"] = {"level": 0.0}
    else:
        spec["water"] = {"level": 0.0} if t["type"] in ("coast", "lake", "island", "beach", "valley") else None
    if t["type"] in ("valley", "beach", "island") and spec["water"] is not None:
        spec["water"] = {"level": 0.0}                      # 이 지형들은 물 높이 0 에 맞춰 만듦
    spec["fog"] = _num(spec.get("fog"), 0.25, 0, 1)
    title = re.sub(r"[\ufffd\x00-\x1f]", "", str(spec.get("title") or "")).strip()
    spec["title"] = title[:80]
    veg = spec.get("vegetation") if isinstance(spec.get("vegetation"), dict) else {}
    spec["vegetation"] = {k: (_s(v) if k == "tree_kind" else _num(v, 0.3, 0, 1)) for k, v in veg.items()}
    if spec["vegetation"].get("tree_kind") not in TREE_KINDS:
        spec["vegetation"].pop("tree_kind", None)
    objs = []
    for o in spec.get("objects") or []:
        o = {"make": o} if isinstance(o, str) else (dict(o) if isinstance(o, dict) else None)
        if not o:
            continue
        a = _s(o.get("asset"))
        if a in LIB["models"] and LIB["models"][a]["kind"] in STATIC and (LIB["models"][a]["kind"] not in ("tree", "plant") or len(LIB["models"][a]["variants"]) == 1):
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
    seed = int(seed if seed is not None else t.get("seed", 1)); rng = np.random.default_rng(seed); ttype = t["type"]
    W = (spec.get("water") or {}).get("level", 0.0) if spec.get("water") else None
    M = LIB["models"]; ground = spec.get("ground", "grass")
    sky = spec.get("sky", "day") if spec.get("sky") in SKY else "day"; fog = float(np.clip(spec.get("fog", 0.25), 0, 1))
    snow = ground == "snow" or sky == "snow"; H = float(t.get("height", 20))
    if ttype == "desert":
        base = ground if ground in ("desert", "drygravel", "redground", "redsand") else "desert"
    elif ttype == "mesa":
        base = ground if ground in ("redsand", "drygravel", "desert", "redground") else "redground"
    elif ttype in NEW_TYPES:
        base = "snow" if snow else ground if ground in ("grass", "forest", "meadow") else "grass"
        if base == "grass" and ttype in ("valley", "village", "farmland", "beach"): base = "meadow"   # 마을·들판·골짜기는 초록 들풀
    else:
        base = ground
    X, Z, Y, aux = heightfield(t, n, S, rng)
    lay = None
    if ttype in ("village", "farmland"):
        want_well = not any(o.get("at") == "center" for o in spec.get("objects") or [])
        lay = (lay_village if ttype == "village" else lay_farm)(Y, S, rng, W, want_well)
    F = Field(Y, S)

    # 주인공 물체: 자산 목록에 있으면 그것, 없으면 make(워커가 물체 엔진으로 만들어 objects/<id>.glb 로 넣음)
    objs, make = [], []
    for k, o in enumerate(spec.get("objects") or []):
        a = o.get("asset")
        if a in M and M[a]["kind"] in STATIC:
            v = M[a]["variants"][0]["size"]; s = float(o["size"]) / max(v) if o.get("size") else 1.0
            size = [round(c * s, 3) for c in v]; src = M[a]["file"]; oid = slug(a, k)
        else:
            text = o.get("make") or a or "object"; s0 = float(o.get("size") or 2.0); size = [s0, s0, s0]
            oid = slug(text, k); src = f"objects/{oid}.glb"; a = None
        at = o.get("at", "any"); bridge = at == "river" and "river" in aux and "bridge" in (a or o.get("make") or "").lower(); pier = a == "pier" and W is not None and at in ("shore", "any")
        if bridge:            # 강 위 다리: 강 가운데 선에서 가운데와 가까운 점, 다리 길이 방향(x)이 강을 가로지름
            rl = aux["river"]; i = int(np.argmin(np.hypot(rl[:, 0] - float(o.get("dx", 0)), rl[:, 1])))
            tv = rl[min(i + 2, len(rl) - 1)] - rl[max(i - 2, 0)]; tv = tv / np.linalg.norm(tv); nr = np.array([-tv[1], tv[0]])
            x, z = float(rl[i, 0]), float(rl[i, 1]); rot0 = math.degrees(math.atan2(-nr[1], nr[0]))
            if a and not o.get("size"):   # 다리 길이를 강폭 + 양쪽 둔치에 맞춤
                s = max(1.0, (2 * float(bil(aux["river_w"], S, x, z)) + 5) / v[0]); size = [round(c * s, 3) for c in v]
        else:
            x, z = (o["x"], o["z"]) if "x" in o and "z" in o else place_at(F, X, Z, at, W, rng, aux, lay)
            x += float(o.get("dx", 0)); z += float(o.get("dy", o.get("dz", 0))); rot0 = None
            if pier:   # 부두: 긴 쪽(z)을 내리막(바다) 쪽으로, 2m 만 땅에 걸치고 나머지는 물 위
                gz_, gx_ = np.gradient(F.Y, S / (F.n - 1)); ux, uz = -float(bil(gx_, S, x, z)), -float(bil(gz_, S, x, z)); ul = math.hypot(ux, uz) or 1.0
                ux, uz = ux / ul, uz / ul; x += ux * (size[2] / 2 - 2); z += uz * (size[2] / 2 - 2); rot0 = math.degrees(math.atan2(ux, uz))
        r = max(size[0], size[2]) / 2
        if W is not None and not bridge and not pier and at != "sea" and (F.Y < W + 0.3).any():   # 물에 걸치면 가장 가까운 마른 평지로 (오두막이 강에 빠지던 것)
            dw = distance_transform_edt(F.Y >= W + 0.3) * (S / (F.n - 1))
            if float(bil(dw, S, x, z)) < r + 1 and (ok := (dw > r + 1.5) & (F.NY > 0.9)).any():
                i = int(np.argmin(np.where(ok, np.hypot(X - x, Z - z), np.inf))); x, z = float(X.ravel()[i]), float(Z.ravel()[i])
        ring = [(x + r * math.cos(q), z + r * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 9)[:-1]] + [(x, z)]
        gy = min(float(F.at(px, pz)) for px, pz in ring)
        on_water = W is not None and at == "sea"
        if bridge:
            ends = [float(F.at(x + nr[0] * sg * size[0] / 2, z + nr[1] * sg * size[0] / 2)) for sg in (-1, 1)]
            gy = min(ends) + 0.08
        elif not on_water and not pier and r > 3:      # 큰 건물: 밑 땅을 고르게
            gy = float(np.median([F.at(px, pz) for px, pz in ring]))
            w = np.clip((r * 1.8 - np.hypot(X - x, Z - z)) / (r * 0.7), 0, 1); w = w * w * (3 - 2 * w)
            Y = Y * (1 - w) + gy * w; F = Field(Y, S)
        y = (W - 0.048 * size[1]) if on_water else (W + 0.9 - 3.57 * s) if pier else gy - 0.08   # 부두 바닥판(3.57m)이 물 위 0.9m
        rot = float(o.get("rot", rot0 if rot0 is not None else rng.uniform(0, 360)))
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
    elif lay is not None and lay.get("square"):
        fx, fz = lay["square"]; fy = float(F.at(fx, fz)) + 3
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

    # 땅 섞임 지도(R=바위 절벽, G·B=지형 종류마다 다름, 나머지=바탕)
    jit = (fbm(n, rng, 4, 40) - 0.5); y0, y1 = float(Y.min()), float(Y.max()); NY = F.NY; snowline = None
    if ttype in NEW_TYPES:
        l = LAYERS[ttype]; layers = [base, l[1], l[2], "snow" if (snow and ttype == "farmland") else l[3]]
        rock = smooth(0.84, 0.68, NY + jit * 0.28); g_ = np.zeros_like(Y); b_ = np.zeros_like(Y)
        if ttype == "desert":
            rock = smooth(0.66, 0.5, NY + jit * 0.2); flat = smooth(0.985, 0.996, NY)
            g_ = flat * smooth(np.percentile(Y, 20), np.percentile(Y, 5), Y + jit * 3)   # 언덕 사이 가장 낮은 곳만 자갈
            b_ = 0.45 * smooth(0.5, 0.7, fbm(n, rng, 3, 4) + jit * 0.3) * (1 - g_)   # 붉은 모래는 옅게 번지듯
        elif ttype == "mesa":
            rock = smooth(0.8, 0.62, NY + jit * 0.25)
            g_ = smooth(4.0, 0.0, aux["canyon_d"] + jit * 6) * (1 - rock)
            b_ = smooth(0.97, 0.99, NY) * smooth(np.percentile(Y, 55), np.percentile(Y, 70), Y) * smooth(0.45, 0.6, fbm(n, rng, 3, 5))
        elif ttype == "valley":
            g_ = smooth(4.5, 1.0, aux["river_d"] + jit * 4)
            b_ = smooth(0.985, 0.92, NY + jit * 0.05) * smooth(y0 + 4, y0 + 10, Y) * smooth(0.5, 0.64, fbm(n, rng, 3, 5)) * 0.85 * (1 - g_)   # 숲바닥은 군데군데
        elif ttype == "beach":
            g_ = smooth(W + 3.4, W + 1.8, Y + jit * 2.5)
        else:
            g_, b_ = lay["G"], lay["B"]
        wr = rock * (1 - g_ * (ttype in ("village", "farmland"))); splat = np.dstack([wr, g_ * (1 - wr), b_ * (1 - wr) * (1 - g_)])
        skirt_h = H
    else:
        layers = [base, "rock" if snow else "cliff", "sand", "snow"]
        snowline = None if base == "snow" else (float(np.percentile(Y, 80)) if snow else None)
        sand_hi, sand_lo = (2.4, 1.0) if ttype == "island" else (1.6, 0.6)
        sand = smooth(W + sand_hi, W + sand_lo, Y + jit * 5) if (W is not None and base != "sand") else np.zeros_like(Y)
        rock = smooth(0.86, 0.70, NY + jit * 0.28)
        snw = smooth(snowline - 3, snowline + 3, Y + jit * 40) if snowline is not None else np.zeros_like(Y)
        splat = np.dstack([rock * (1 - snw), sand * (1 - rock) * (1 - snw), snw]); skirt_h = H
    res = 512
    Image.fromarray((np.clip(splat, 0, 1) * 255).astype(np.uint8)).resize((res, res), Image.BILINEAR).save(os.path.join(out_dir, "terrain", "splat.png"), optimize=True)
    ((Y - y0) / max(y1 - y0, 1e-6) * 65535).round().astype("<u2").tofile(os.path.join(out_dir, "terrain", "height.u16"))

    veg = spec.get("vegetation") or {}; wl = W if W is not None else -1e9
    hx = np.array([h[0] for h in heroes]) if heroes else np.zeros(0); hz = np.array([h[1] for h in heroes]) if heroes else np.zeros(0)
    hr = np.array([h[2] for h in heroes]) if heroes else np.zeros(0)
    groups, gmap = [], {}

    def put(mid, items):
        if mid not in gmap:
            gmap[mid] = {"asset": mid, "kind": M[mid]["kind"], "items": []}; groups.append(gmap[mid])
        gmap[mid]["items"] += items

    # 마을·농지 구조물(집·울타리·가로등·나무...): 주인공 자리와 겹치면 뺌
    if lay is not None:
        for mid, its in lay["items"].items():
            if mid not in M:
                continue
            nv_ = len(M[mid]["variants"]); out = []
            for x, z, rot, sc in its:
                r_ = max(size_of(mid)[0], size_of(mid)[2]) * sc / 2
                if any(math.hypot(x - a_, z - b_) < r_ + rr + 1.0 for a_, b_, rr in zip(hx, hz, hr)):
                    continue
                yy = float(F.at(x, z)) - (0.05 if M[mid]["kind"] == "building" else 0.03 if M[mid]["kind"] == "prop" else 0.1)
                out.append([round(x, 2), round(yy, 2), round(z, 2), round(rot, 1), round(sc, 3), int(rng.integers(0, nv_))])
            if out:
                put(mid, out)

    # 식생·바위 흩뿌리기 (인스턴스: [x, y, z, 회전도, 배율, 변종])
    BLK = lay["block"] if lay is not None else None
    BLKT = np.minimum(1.0, gaussian_filter(BLK, 5.0) * 2.5) if BLK is not None else None   # 나무는 길·집에서 더 떨어지게

    def clear_of(p, extra, block=None):
        ok = np.ones(len(p), bool)
        for a_, b_, r_ in zip(hx, hz, hr):
            ok &= np.hypot(p[:, 0] - a_, p[:, 2] - b_) > r_ + extra
        if block is not None:
            ok &= F.at(p[:, 0], p[:, 2], block) < 0.5
        return ok & (np.hypot(p[:, 0] - cx, p[:, 2] - cz) > 5)

    def corridor(p, tmax=0.92):
        d = np.array([fx - cx, fz - cz]); L = np.linalg.norm(d) + 1e-6; d /= L
        rel = p[:, [0, 2]] - [cx, cz]; tt = rel @ d / L; perp = np.abs(rel @ [-d[1], d[0]])
        return ~((tt > 0) & (tt < tmax) & (perp < 2.5 + tt * L * 0.1))

    def scatter(count, near, radius):
        k = max(count * 6, 64)
        if near is None:
            xz = rng.uniform(-S * 0.47, S * 0.47, (k, 2))
        else:
            q = rng.uniform(0, 2 * math.pi, k); rr = radius * np.sqrt(rng.uniform(0, 1, k))
            xz = np.stack([near[0] + rr * np.cos(q), near[1] + rr * np.sin(q)], 1); xz = xz[(np.abs(xz) < S * 0.48).all(1)]
        y = F.at(xz[:, 0], xz[:, 1]); ny = F.at(xz[:, 0], xz[:, 1], F.NY)
        return np.stack([xz[:, 0], y, xz[:, 1], ny], 1)

    P = dict(PAL0, **PAL.get(ttype, {}))
    if veg.get("tree_kind"):
        P["tree"] = TREE_KINDS[veg["tree_kind"]]
    if snow and not veg.get("tree_kind"):
        P["tree"] = ["pine"]
    P = {k: ([m for m in v if m in M] if isinstance(v, list) else v) for k, v in P.items()}
    dry = ttype in ("desert", "mesa"); farm = ttype in ("village", "farmland")
    rad = max(18.0, dist * 0.6); camc = (cx + (fx - cx) * 0.35, cz + (fz - cz) * 0.35); camr = float(np.clip(0.35 * dist, 10, 45))
    trees, gr, fe, rk = float(veg.get("trees", 0.4)), float(veg.get("grass", 0.4)), float(veg.get("ferns", 0.2)), float(veg.get("rocks", 0.3))
    fl = float(veg.get("flowers", P["flowers"]))
    tcount = int((80 if dry else 90 if farm else 260) * trees)
    sl_ok = lambda p, ny: p[:, 3] > ny
    KINDS = [  # (자산들, 수, 근처만?(중심, 반지름), 최소 간격, 조건, 배율 범위, 묻힘)
        (P["tree"], tcount, None, 4.5 if not dry else 9.0,
         lambda p: (p[:, 1] > wl + 1.5) & sl_ok(p, 0.84) & clear_of(p, 3, BLKT) & corridor(p) & ((snowline is None) | (p[:, 1] < (snowline or 0) + 25)), (1.0, 1.7), 0.1),
        (P["plant"], int(90 * max(trees, 0.25)) if dry else 0, None, 5.0, lambda p: sl_ok(p, 0.9) & clear_of(p, 2) & corridor(p), (0.75, 1.3), 0.05),
        (P["rock"], int(70 * rk), None, 3.0, lambda p: (p[:, 1] > wl - 0.5) & clear_of(p, 1, BLK), (0.6, 1.8), 0.15),
        (P["boulder"], int((30 if dry else 10) * rk), None, 8.0, lambda p: (p[:, 1] > wl + 0.3) & clear_of(p, 2, BLK) & corridor(p), (1.5, 3.0) if not dry else (0.8, 2.0), 0.2),
        (P["cliff"], int(90 * max(rk, 0.3)) if ttype in ("coast", "mountain", "island", "mesa", "valley") else 0, None, 5.0,
         lambda p: (p[:, 3] < 0.78) & (p[:, 1] > wl - 2) & clear_of(p, 2), (2.0, 4.5) if not dry else (0.7, 1.6), 0.35),
        (P["grass"], 0 if snow else int(2600 * gr), (fx, fz), 0.55, lambda p: (p[:, 1] > wl + 0.7) & sl_ok(p, 0.86) & clear_of(p, 0.4, BLK) & corridor(p, 0.12), (1.2, 2.6), 0.02),
        (P["grass"], 0 if snow else int(1200 * gr), camc, 0.55, lambda p: (p[:, 1] > wl + 0.7) & sl_ok(p, 0.86) & clear_of(p, 0.4, BLK) & corridor(p, 0.12), (1.2, 2.6), 0.02),
        (P["flower"], 0 if snow else int(1100 * fl), (fx, fz), 0.7, lambda p: (p[:, 1] > wl + 0.8) & sl_ok(p, 0.9) & clear_of(p, 0.5, BLK) & corridor(p, 0.12), (0.9, 1.6), 0.02),
        (P["flower"], 0 if snow else int(500 * fl), camc, 0.7, lambda p: (p[:, 1] > wl + 0.8) & sl_ok(p, 0.9) & clear_of(p, 0.5, BLK) & corridor(p, 0.12), (0.9, 1.6), 0.02),
        (P["fern"], 0 if snow else int(500 * fe), (fx, fz), 1.1, lambda p: (p[:, 1] > wl + 1) & sl_ok(p, 0.86) & clear_of(p, 0.8, BLK) & corridor(p, 0.3), (0.7, 1.4), 0.02),
        (P["shrub"], 0 if snow else int((300 if dry else 260) * max(fe, gr * 0.5, 0.3 if dry else 0)), None if dry else (fx, fz), 1.0 if not dry else 3.0,
         lambda p: (p[:, 1] > wl + 1) & sl_ok(p, 0.86) & clear_of(p, 0.8, BLK) & corridor(p, 0.3), (1.5, 3.2) if not dry else (1.0, 2.2), 0.03),
        (P["debris"], int((40 * max(trees, 0.3)) if dry else (10 * trees if not snow else 0)), None if dry else (fx, fz), 4.0,
         lambda p: (p[:, 1] > wl + 1) & sl_ok(p, 0.88) & clear_of(p, 2, BLK) & corridor(p), (0.8, 1.3), 0.05),
    ]
    for ids, count, near, min_d, ok, (s0, s1), sink in KINDS:
        if count <= 0 or not ids:
            continue
        pts = scatter(count, near, rad if near == (fx, fz) else camr if near is not None else None); pts = poisson(pts[ok(pts)], min_d, count)
        if not len(pts):
            continue
        pick = rng.integers(0, len(ids), len(pts))
        for gi, mid in enumerate(ids):
            p = pts[pick == gi]
            if not len(p):
                continue
            nv = len(M[mid]["variants"]); m = len(p); a0, a1 = TREE_SCALE.get(mid, (s0, s1)); sc = rng.uniform(a0, a1, m)
            hgt_ = np.array([M[mid]["variants"][v]["size"][1] for v in range(nv)])
            var = rng.integers(0, nv, m); yy = p[:, 1] - sink * sc * hgt_[var]
            items = np.stack([p[:, 0], yy, p[:, 2], rng.uniform(0, 360, m), sc, var], 1)
            put(mid, [[round(float(a), 2) for a in it[:5]] + [int(it[5])] for it in items])

    # 하늘·해·안개
    hd = LIB["hdris"][SKY[sky][0]]; dh = hd if SKY[sky][0] in ("day", "clear", "overcast") else LIB["hdris"]["day"]; el = float(hd["sun"]["elevation"]) if sky not in ("overcast", "night") else (35.0 if sky == "overcast" else -20.0)
    sun_az = math.degrees(az) + (145 if sky in ("sunset", "night") else 75)
    hour = 18 - 12 / math.pi * math.asin(max(-1, min(1, el / 62)))
    hzc = np.array(hd["horizon"], float); hzc = hzc / max(hzc.max(), 1e-6)
    info = {
        "version": VERSION, "title": spec.get("title", ""), "seed": seed, "size": S, "kind": ttype,
        "terrain": {"height": "terrain/height.u16", "n": n, "min": round(y0, 3), "max": round(y1, 3), "splat": "terrain/splat.png",
                    "layers": [LIB["textures"][r] for r in layers], "skirt": {"height": skirt_h, "seed": seed}},
        "water": None if W is None else {"level": W, "color": [0.02, 0.075, 0.085], "normal": LIB["water_normal"]},
        "sky": {"name": sky, "hdri": hd["file"], "hdri_sun_azimuth": hd["sun"]["azimuth"],
                "day_hdri": dh["file"], "day_hdri_sun_azimuth": dh["sun"]["azimuth"],
                "sunset_hdri": LIB["hdris"]["sunset"]["file"], "sunset_hdri_sun_azimuth": LIB["hdris"]["sunset"]["sun"]["azimuth"],
                "night_hdri": LIB["hdris"]["night"]["file"], "night_hdri_sun_azimuth": LIB["hdris"]["night"]["sun"]["azimuth"],
                "overcast": sky == "overcast"},
        "sun": {"azimuth": round(sun_az % 360, 2), "elevation": round(el, 2), "color": hd["sun"]["color"]},
        "time": round(hour, 2),
        "fog": {"amount": fog, "density": round(0.0045 * fog * fog, 6), "falloff": round(1 / (0.35 * H + 15), 5),
                "base": round(W if W is not None else y0, 2), "color": [round(float(c), 4) for c in hzc]},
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
    "desert": {"title": "사막 모래언덕과 오아시스 낙타 대상", "terrain": {"type": "desert", "size": 260, "height": 22, "seed": 5}, "sky": "clear", "fog": 0.3,
               "vegetation": {"trees": 0.3, "tree_kind": "desert", "grass": 0.2, "rocks": 0.4, "flowers": 0.05},
               "objects": [{"asset": "ruins", "at": "center"}, {"make": "camel with saddle bags", "at": "center", "dx": 9, "dy": 4, "size": 2.2}],
               "camera": {"dist": 70, "height": 14, "lens": 32}},
    "valley": {"title": "강이 흐르는 골짜기의 나무다리", "terrain": {"type": "valley", "size": 260, "height": 40, "seed": 8}, "ground": "grass", "sky": "day", "fog": 0.3,
               "vegetation": {"trees": 0.55, "tree_kind": "broadleaf", "grass": 0.6, "ferns": 0.3, "rocks": 0.3, "flowers": 0.3},
               "objects": [{"asset": "bridge_wood", "at": "river"}, {"asset": "cabin_log", "at": "shore", "dx": 18, "dy": 10}],
               "camera": {"dist": 55, "height": 12, "lens": 30}},
    "village": {"title": "언덕 위 돌집 마을 광장", "terrain": {"type": "village", "size": 240, "height": 14, "seed": 4}, "ground": "grass", "sky": "day", "fog": 0.25,
                "vegetation": {"trees": 0.35, "grass": 0.5, "rocks": 0.15, "flowers": 0.35}, "objects": [],
                "camera": {"dist": 70, "height": 28, "lens": 30}},
    "beach": {"title": "야자수 해변", "terrain": {"type": "beach", "size": 240, "height": 14, "seed": 2}, "ground": "grass", "water": {"level": 0}, "sky": "clear", "fog": 0.2,
              "vegetation": {"trees": 0.35, "tree_kind": "palm", "grass": 0.4, "rocks": 0.25}, "objects": [{"asset": "pier", "at": "shore"}],
              "camera": {"dist": 60, "height": 10, "lens": 30}},
    "mesa": {"title": "붉은 협곡과 메사", "terrain": {"type": "mesa", "size": 300, "height": 45, "seed": 9}, "sky": "sunset", "fog": 0.3,
             "vegetation": {"trees": 0.2, "tree_kind": "dead", "grass": 0.2, "rocks": 0.5}, "objects": [],
             "camera": {"dist": 120, "height": 30, "lens": 30}},
    "farmland": {"title": "들판의 농가와 밭", "terrain": {"type": "farmland", "size": 300, "height": 12, "seed": 6}, "ground": "meadow", "sky": "day", "fog": 0.25,
                 "vegetation": {"trees": 0.3, "grass": 0.5, "flowers": 0.25, "rocks": 0.1}, "objects": [],
                 "camera": {"dist": 95, "height": 30, "lens": 30}},
}


def selftest(root):
    worst = 0.0
    for name, spec in EXAMPLES.items():
        out = os.path.join(root, name); r = compose(spec, out)
        info = json.load(open(os.path.join(out, "scene.json"), encoding="utf-8"))
        assert info["version"] == VERSION and r["seconds"] < 3, (name, r["seconds"])
        for f in r["files"]:
            assert os.path.getsize(os.path.join(out, f)) > 100, f
        assert os.path.getsize(os.path.join(out, "terrain/height.u16")) == info["terrain"]["n"] ** 2 * 2
        assert sum(len(g["items"]) for g in info["instances"]) > 50, name
        assert all(g["asset"] in info["models"] and g["items"] for g in info["instances"]), name
        assert len(info["terrain"]["layers"]) == 4 and all("diff" in L for L in info["terrain"]["layers"]), name
        c, tg = np.array(info["camera"]["position"]), np.array(info["camera"]["target"]); assert np.linalg.norm(c - tg) > 3
        if name == "village":
            assert sum(len(g["items"]) for g in info["instances"] if g["kind"] == "building") >= 6, "village houses"
        worst = max(worst, r["seconds"])
        print(f"{name}: {r['seconds']}s, objects {len(info['objects'])}, make {len(r['make'])}, " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()))
    # 예전 spec 모양(작은 LLM 이 틀리게 쓴 값)도 돌아야 함
    r = compose({"terrain": {"type": " Desert "}, "ground": "SAND", "vegetation": {"tree_kind": "baobab"}, "objects": ["oasis", {"asset": "Well", "at": "center"}]},
                os.path.join(root, "_messy"))
    assert r["counts"], r
    print(f"selftest ok (slowest {worst:.2f}s)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--selftest"]:
        selftest(a[1] if len(a) > 1 else os.path.join(HERE, "_selftest"))
    else:
        sd = int(a[a.index("--seed") + 1]) if "--seed" in a else None
        print(json.dumps(compose(json.load(open(a[0], encoding="utf-8")), a[1], sd), ensure_ascii=False))
