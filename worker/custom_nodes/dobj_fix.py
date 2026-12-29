# Dominion Object 작은 고침 두 가지와 화각 재기 노드 (ComfyUI 가 켜질 때 읽음)
# 1) torch 2.11+cu130 (cuDNN 9.19) 에서 Qwen3 글 생성(마스크 있는 주의 계산)이 cuDNN 주의 경로로 가면
#    "No valid execution plans built" 로 죽는다. ComfyUI 의 SDPA 순서에서 cuDNN 만 뺀다.
# 2) 서버리스 컨테이너는 CPU 가 224개로 보이지만 실제 몫(cgroup)은 그보다 훨씬 적다. scipy 등이 224개 스레드를 띄우면
#    몫을 넘겨 멈칫거려 텍스처 굽기가 2초 -> 25초로 느려진다. start.sh 가 넘긴 몫(DOBJ_CPUS)을 CPU 수로 알려 준다.
import os
import comfy.ops
from torch.nn.attention import SDPBackend

if isinstance(getattr(comfy.ops, "SDPA_BACKEND_PRIORITY", None), list):
    comfy.ops.SDPA_BACKEND_PRIORITY[:] = [b for b in comfy.ops.SDPA_BACKEND_PRIORITY if b != SDPBackend.CUDNN_ATTENTION]
_n = int(os.environ.get("DOBJ_CPUS") or 0)
if _n > 0:
    os.cpu_count = lambda: _n


class DobjFov:
    """사진 1장에서 물건을 자른 부분의 화각(도). Depth Anything 3 Small(Apache-2.0)이 추정한 카메라를 쓴다.
    전체 사진과 자른 자리(배경 포함)에서 한 번씩 재서 기하평균 (물건 7개에서 MoGe 와 25% 안쪽으로 맞음).
    f35: 사진 파일(EXIF)에 적힌 렌즈(35mm 환산 초점거리). 있으면 그걸로 셈한 화각을 쓴다 (실제 사진 14장에서 추정은 참값의 0.74~1.19배)
    공식 Pixal3D 틀이 쓰는 MoGe 2·3 은 가중치가 비상업 전용(CC BY-NC-SA 4.0)이라 쓰지 않는다"""
    RETURN_TYPES = ("FLOAT",); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"da3_model": ("DA3_MODEL",), "image": ("IMAGE",), "mask": ("MASK",), "pad_factor": ("FLOAT", {"default": 1.1})}, "optional": {"f35": ("FLOAT", {"default": 0.0})}}

    def run(self, da3_model, image, mask, pad_factor, f35=0.0):
        import math, torch, comfy.utils
        from comfy_extras.nodes_depth_anything_3 import DA3Inference
        im = image[:1, ..., :3].float().cpu(); H, W = im.shape[1:3]
        try:
            m = mask.reshape(-1, *mask.shape[-2:])[:1].float().cpu()
            if m.shape[1:] != (H, W):
                m = comfy.utils.common_upscale(m[None], W, H, "bilinear", "disabled")[0]
            y, x = torch.nonzero(m[0] > 0.5, as_tuple=True); x0, x1, y0, y1 = int(x.min()), int(x.max()), int(y.min()), int(y.max())
            side = max(2, round(max(x1 - x0, y1 - y0) * pad_factor)); l, t = round((x0 + x1 - side) / 2), round((y0 + y1 - side) / 2)
            crop = torch.zeros(1, side, side, 3); a, b, c, d = max(l, 0), max(t, 0), min(l + side, W), min(t + side, H)
            crop[:, b - t:d - t, a - l:c - l] = im[:, b:d, a:c]

            def tan(v):  # 사진이 두 장 이상이어야 카메라 해석기가 돌아서 같은 사진을 두 장 넣는다
                K = DA3Inference._execute_multiview(da3_model, v.repeat(2, 1, 1, 1), 504, "upper_bound_resize", "first", "cam_dec").args[0]["intrinsics"][0, 0]
                return float(K[0, 2] / K[0, 0])
            fov = math.degrees(2 * math.atan(math.sqrt(tan(im) * side / W * tan(crop))))
            if f35 > 0:  # 대각선 43.27mm 기준, 4:3 센서에서 16:9·정사각으로 잘린 사진도 맞게. 추정과 1.5배 넘게 다르면 나중에 잘라 낸 사진으로 보고 안 믿음
                lens = math.degrees(2 * math.atan(side / 2 / (f35 / 43.27 * max(max(W, H) * 5 / 4, min(W, H) * 5 / 3))))
                if 2 / 3 < fov / lens < 1.5:
                    return (max(8.0, min(80.0, lens)),)
            return (max(18.0, min(60.0, fov)) if math.isfinite(fov) else 32.0,)
        except Exception as e:  # 못 재면 흔한 값으로 계속 만든다
            print("DobjFov", type(e).__name__, str(e)[:200]); return (32.0,)


class DobjPixalCond:
    """Pixal3D 조건 (모양용 + 색용 한 번에). cams 가 비면 사진 1장(앞 카메라), 있으면 사진마다 카메라를 줘서 여러 장을 함께 되쏜다.
    공식 노드를 모양용·색용으로 두 번 쓰면 안 쓰는 해상도까지 두 번씩 만들어 7초가 걸려서, 단계마다 필요한 것만 만든다.
    cams: {"scale": 1.0, "views": [{"m": [16개, 카메라->세상(Z 위, 앞 카메라는 -Y 쪽)], "fov": 도}]} (사진 순서와 같음, 첫 장이 앞)"""
    RETURN_TYPES = ("CONDITIONING",) * 4; RETURN_NAMES = ("shape+", "shape-", "tex+", "tex-"); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip_vision_model": ("CLIP_VISION",), "shape_image": ("IMAGE",), "tex_image": ("IMAGE",), "fov": ("FLOAT", {"default": 32.0, "min": 1.0, "max": 170.0})},
                "optional": {"cams": ("STRING", {"default": ""})}}

    def run(self, clip_vision_model, shape_image, tex_image, fov, cams=""):
        import json, math, torch, comfy.model_management as mm
        from comfy_extras import nodes_trellis2 as nt
        dev, off = mm.get_torch_device(), mm.intermediate_device()
        hr_dev = dev if mm.get_total_memory(dev) > 40e9 else off  # 큰 GPU 면 사진 특징을 GPU 에 둔 채로 (CPU 로 옮겼다 되가져오기 생략)
        c = json.loads(cams) if cams else None
        if c:
            T = torch.tensor([v["m"] for v in c["views"]], dtype=torch.float32).reshape(-1, 4, 4); ang = torch.tensor([math.radians(v["fov"]) for v in c["views"]])
        else:
            ang = torch.tensor([math.radians(fov)]); T = nt.build_proj_transform_matrix(0.5 / torch.tan(ang / 2), 1, "cpu")
        n = T.shape[0]; ms = torch.tensor([float(c.get("scale", 1.0)) if c else 1.0])

        def cond(img, tex):
            e = nt._dino_encode_batch(clip_vision_model, img[:n], hr_dev, want_patches=True); lo, hi, comp = e["patches_512"], e["patches_1024"], e["composites"]
            up = lambda f, size, to: nt._naf_upsample(clip_vision_model.naf, f, comp, size, (to, to), hr_dev, dev)
            st = {"tex_1024": {"feature_map": hi, "feature_map_hr": up(hi, 1024, 1024), "image_resolution": 1024}} if tex else {
                "ss": {"feature_map": lo, "feature_map_hr": None, "image_resolution": 512},
                "shape_512": {"feature_map": lo, "feature_map_hr": up(lo, 512, 512), "image_resolution": 512},
                "shape_1024": {"feature_map": hi, "feature_map_hr": up(hi, 1024, 512), "image_resolution": 1024}}
            pack = {"stages": st, "transform_matrix": T, "camera_angle_x": ang, "mesh_scale": ms, "num_views": n, "patch_size": 16}
            g5, g10 = (e[k].mean(dim=0, keepdim=True).to(off) for k in ("global_512", "global_1024"))
            x = {"proj_feat_pack": pack}
            if not tex:
                x["trellis2_proj_feats"] = nt.compute_stage_proj_feats(pack, "ss", dense_grid_resolution=16, batch_size=1, device=dev)
            return [[g5, dict(x, embeds=g10)]], [[torch.zeros_like(g5), dict(x, embeds=torch.zeros_like(g10))]]
        return cond(shape_image, False) + cond(tex_image, True)


def view_cams(E, tn, masks, pad):
    """DA3 가 추정한 카메라(세상->카메라 3x4, OpenCV)들을 Pixal3D 카메라로 바꾼다. tn: tan(화각/2), masks: 물건이 가운데 오게 자른 윤곽(V,N,N), pad: 자를 때 여백.
    좌표: x 오른쪽, y 깊이, z 위. 앞 카메라는 (0,-d,0) 에서 가운데를 본다. 크기는 윤곽을 모두 만족하는 덩어리(비주얼 헐)가 1칸 상자에 들어가게 맞춘다.
    돌려줌: [{"m", "fov"(자른 자리 1.1 기준)}], 사진마다 덩어리가 윤곽을 채우는 비율 (낮으면 위치가 틀렸거나 다른 물건)"""
    import math, numpy as np
    n = len(E); E = [np.asarray(e, float).reshape(3, 4) for e in E]; R = [e[:, :3] for e in E]; C = [-r.T @ e[:, 3] for r, e in zip(R, E)]; N = masks.shape[1]
    P = [np.eye(3) - np.outer(r[2], r[2]) for r in R]; c = np.linalg.lstsq(sum(P), sum(q @ o for q, o in zip(P, C)), rcond=None)[0]  # 모든 사진 가운데 선이 가장 가까이 모이는 점
    M = np.stack([R[0][0], R[0][2], -R[0][1]]); A = [np.stack([M @ r[0], -M @ r[1], -M @ r[2]], 1) for r in R]; p = [M @ (o - c) for o in C]
    p = [q - np.array([p[0][0], 0, p[0][2]]) for q in p]  # 앞 카메라가 정확히 가운데를 보게
    half = max(np.linalg.norm(q) * t / pad for q, t in zip(p, tn)); H = 1.35 * half; g = (np.arange(60) + .5) / 60 * 2 * H - H; X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)

    def pix(i, Y):
        q = (Y - p[i]) @ A[i]; z = np.maximum(-q[:, 2], 1e-6); u = ((q[:, 0] / z / tn[i] + 1) / 2 * N).astype(int); v = ((1 - q[:, 1] / z / tn[i]) / 2 * N).astype(int); return u, v, (u >= 0) & (u < N) & (v >= 0) & (v < N) & (q[:, 2] < 0)
    ok = np.ones(len(X), bool)
    for i in range(n):
        u, v, k = pix(i, X); k[k] = masks[i][v[k], u[k]]; ok &= k
    hull = X[ok]; cover = []
    for i in range(n):
        im = np.zeros((N, N), bool)
        if len(hull):
            r = max(1, int(math.ceil(2 * H / 60 * N / (2 * tn[i] * np.linalg.norm(p[i])) / 2)))
            u, v, k = pix(i, hull)
            for a in range(-r, r + 1):
                for b in range(-r, r + 1):
                    im[np.clip(v[k] + a, 0, N - 1), np.clip(u[k] + b, 0, N - 1)] = True
        cover.append(float((im & masks[i]).sum() / max(1, masks[i].sum())))
    if len(hull) < 50:
        return None, cover
    lo, hi = hull.min(0), hull.max(0); w = 2 * max(-lo[0], hi[0], -lo[2], hi[2]); side = any(abs(a[1, 2]) < .8 for a in A[1:])  # 옆에서 본 사진이 있어야 깊이를 안다
    cy, dep = ((lo[1] + hi[1]) / 2, hi[1] - lo[1]) if side else (0.0, w); k = .96 / max(w, dep); out = []
    for a, q, t in zip(A, p, tn):
        q = (q - np.array([0, cy, 0])) * k; m = np.eye(4); m[:3, :3] = a; m[:3, 3] = q; out.append({"m": [round(float(x), 6) for x in m.reshape(-1)], "fov": round(math.degrees(2 * math.atan(t * 1.1 / pad)), 3)})
    return out, cover


class Views:
    """같은 물건 사진 여러 장의 카메라 찾기. 사진마다 (R, p, s, f): R 앞 카메라 축 -> 이 카메라 축, p 물건 가운데가 보이는 화소, s 가운데 깊이에서 화소 하나의 길이(앞 사진 = 1), f 초점(화소).
    1) DA3 는 모든 카메라가 같은 점을 같은 크기로 본다고 여기는 버릇이 있어, 어림한 3D 가운데를 정면으로 보게 사진을 다시 찍어(가상 카메라) 두 번 묻고, 순서·좌우 뒤집기·해상도를 바꾼 답을 평균한다
    2) 윤곽 맞물림: 한 사진의 윤곽 점에서 쏜 광선은 다른 사진의 윤곽 안을 지나야 한다. 어긋난 만큼 카메라를 조금씩 고친다
    스캔 6개에서 화면 어긋남 2.5% -> 0.8% (물건 크기 대비)"""

    def __init__(s, rgba, focal, ask):
        """rgba: [(4,H,W) 배경 지운 사진(알파를 곱한 색)], focal: 초점(화소), ask(사진들 (S,S,3), 해상도) -> 세상->카메라 (V,3,4), tan(화각/2)"""
        import numpy as np
        from scipy.ndimage import binary_erosion, distance_transform_edt as edt
        s.im, s.ask, s.f, s.wh, s.edge, s.size, s.far = rgba, ask, list(focal), [], [], [], []
        for a in rgba:
            m = a[3].cpu().numpy(); H, W = m.shape; q = max(1, round(max(H, W) / 512)); m = m[:H // q * q, :W // q * q].reshape(H // q, q, W // q, q).mean((1, 3)) > .5
            y, x = np.nonzero(m & ~binary_erosion(m, border_value=1)); r = np.random.default_rng(0).choice(len(x), min(len(x), 120), False); e = max(np.ptp(x), np.ptp(y)) * q + q
            s.wh.append(np.array([W, H]) / 2); s.edge.append((np.stack([x, y], 1) + .5) * q); s.pick = getattr(s, "pick", []) + [r]; s.size.append(e); s.far.append((edt(~np.pad(m, 256)).astype(np.float32) * q / e, q))

    def ray(s, i, uv, f=None):
        import numpy as np
        f = f or s.f[i]; return np.concatenate([(np.asarray(uv, float) - s.wh[i]) / f, np.ones((*np.shape(uv)[:-1], 1))], -1)

    def look(s, i, uv):
        """화소 uv 를 정면으로 보게 돌리는 회전 (이 카메라 축 -> 가상 카메라 축)"""
        import numpy as np
        from scipy.spatial.transform import Rotation
        v = s.ray(i, uv); v /= np.linalg.norm(v); a = np.array([v[1], -v[0], 0.0]); n = np.linalg.norm(a); return Rotation.from_rotvec(a / max(n, 1e-12) * np.arcsin(min(1, n))).as_matrix()

    def shoot(s, i, L, t, S):
        """가상 카메라(회전 L, 반폭 tan t)로 다시 찍은 사진 (4,S,S)"""
        import torch, torch.nn.functional as F
        a = s.im[i]; u = (torch.arange(S, device=a.device) + .5) / S * 2 - 1; v, u = torch.meshgrid(u, u, indexing="ij"); d = torch.stack([u * t, v * t, torch.ones_like(u)], -1) @ torch.tensor(L, dtype=torch.float32, device=a.device)
        W, H = s.wh[i] * 2; g = d[..., :2] / d[..., 2:] * s.f[i]; g = torch.stack([g[..., 0] / W * 2, g[..., 1] / H * 2], -1); k = 2 * t * s.f[i] / S
        return F.grid_sample(a[None] if k < 1.5 else F.interpolate(a[None], scale_factor=1 / k, mode="area"), g[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]

    def tight(s, i):
        """물건을 가운데에 꽉 차게 보는 가상 카메라 (회전, 반폭 tan)"""
        import numpy as np
        c = (s.edge[i].min(0) + s.edge[i].max(0)) / 2; d = s.ray(i, s.edge[i])
        for _ in range(3):
            L = s.look(i, c); q = d @ L.T; q = q[:, :2] / q[:, 2:]; lo, hi = q.min(0), q.max(0); v = np.append((lo + hi) / 2, 1) @ L; c = v[:2] / v[2] * s.f[i] + s.wh[i]
        return L, float((hi - lo).max() / 2)

    def guess(s, ids, look, t, order, flip, res):
        """DA3 에 한 번 묻고 (R, p, s, f) 로. 말이 안 되는 답이면 None"""
        import numpy as np, torch
        ims = [s.shoot(ids[a], look[a], t[a], 768)[:3].movedim(0, -1) for a in order]; E, tn = s.ask(torch.stack([x.flip(1) for x in ims] if flip else ims), res); n = len(ids); R, T, tt = [None] * n, [None] * n, [None] * n; M = np.diag([-1.0, 1, 1]) if flip else np.eye(3)
        for a, e, k in zip(order, E, tn):
            R[a], T[a], tt[a] = M @ e[:3, :3] @ M, M @ e[:3, 3], k
        P = [np.eye(3) - np.outer(r[2], r[2]) for r in R]; c = np.linalg.lstsq(sum(P), sum(p @ (-r.T @ x) for p, r, x in zip(P, R, T)), rcond=None)[0]; out = []  # 모든 카메라의 가운데 선이 가장 가까이 모이는 점
        for a, i in enumerate(ids):
            q = R[a] @ c + T[a]; z = q[2]; q = look[a].T @ np.array([q[0] / tt[a] * t[a], q[1] / tt[a] * t[a], q[2]]) * tt[a] / t[a]
            if min(z, q[2]) <= 0:  # 물건이 카메라 뒤에 있음 (다른 물건 사진이 섞이면 가끔)
                return None
            out.append([look[a].T @ R[a], q[:2] / q[2] * s.f[i] + s.wh[i], q[2] / s.f[i], s.f[i]])  # 화각은 DA3 값(늘 약 40도) 대신 우리 값으로, 보이는 크기는 그대로
        R0, s0 = out[0][0], out[0][2]
        return [[r @ R0.T, p, z / s0, f] for r, p, z, f in out]

    @staticmethod
    def mean(L):
        import numpy as np
        from scipy.spatial.transform import Rotation
        out = []
        for c in zip(*L):
            q = Rotation.from_matrix([x[0] for x in c]); m = q.mean()
            for _ in range(6):  # 튀는 답은 덜 믿음
                m = q.mean(1 / np.maximum((q * m.inv()).magnitude(), .026))
            out.append([m.as_matrix(), np.median([x[1] for x in c], 0), float(np.exp(np.median([np.log(x[2]) for x in c]))), c[0][3]])
        return out

    def at(s, i, c):
        """이 카메라에서 본 물건 가운데 (3,)"""
        return s.ray(i, c[1], c[3]) * c[2] * c[3]

    def recenter(s, ids, cs):
        """모든 윤곽을 만족하는 덩어리의 한가운데로 기준점을 옮김"""
        import numpy as np
        w = max(s.size[i] * c[2] for i, c in zip(ids, cs)); g = ((np.arange(64) + .5) / 32 - 1) * w; X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3); ok = np.ones(len(X), bool)
        for i, c in zip(ids, cs):
            q = X[ok] @ c[0].T + s.at(i, c); ok[ok] = (q[:, 2] > 0) & (s.off(i, q[:, :2] / np.maximum(q[:, 2:], 1e-6) * c[3] + s.wh[i]) < .004)
        if ok.sum() < 30:
            return cs
        x = (X[ok].min(0) + X[ok].max(0)) / 2; out = []
        for i, c in zip(ids, cs):
            q = c[0] @ x + s.at(i, c); out.append([c[0], q[:2] / q[2] * c[3] + s.wh[i], q[2] / c[3], c[3]])
        return [[r, p, z / out[0][2], f] for r, p, z, f in out]

    def off(s, i, uv):
        """화소가 윤곽 밖으로 나간 거리 (물건 크기 = 1)"""
        from scipy.ndimage import map_coordinates
        d, q = s.far[i]; uv = uv / q - .5 + 256; return map_coordinates(d, [uv[..., 1].ravel(), uv[..., 0].ravel()], order=1, mode="nearest").reshape(uv.shape[:-1])

    def fit(s, ids, cs, sigma=.003):
        """윤곽 맞물림으로 다듬기. DA3 답에서 멀어질수록 벌점 (회전 4도, 자리 1.2%, 크기 2%, 초점 8%). 돌려줌: 카메라, 남은 어긋남(물건 크기 대비)"""
        import numpy as np
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        n = len(ids)

        def cams(x):
            out = [[cs[0][0], cs[0][1], cs[0][2], cs[0][3] * np.exp(x[0] * .08)]]
            for a in range(1, n):
                y = x[a * 7 - 6:a * 7 + 1]; out.append([Rotation.from_rotvec(y[:3] * .07).as_matrix() @ cs[a][0], cs[a][1] + y[3:5] * .012 * s.size[ids[a]], cs[a][2] * np.exp(y[5] * .02), cs[a][3] * np.exp(y[6] * .08)])
            return out

        def gap(x):
            C = cams(x); T = [s.at(i, c) for i, c in zip(ids, C)]; out = []
            for a, i in enumerate(ids):
                d = s.ray(i, s.edge[i][s.pick[i]], C[a][3]); X = d[:, None] * (T[a][2] + np.linspace(-.75, .75, 48) * s.size[i] * C[a][2])[None, :, None]; X = (X - T[a]) @ C[a][0]; v = 0
                for b, j in enumerate(ids):
                    if b != a:
                        q = X @ C[b][0].T + T[b]; v = v + s.off(j, q[..., :2] / np.maximum(q[..., 2:], 1e-6) * C[b][3] + s.wh[j]) ** 2
                out.append(np.sqrt(v.min(1) + 1e-10) * np.sqrt(10 / len(d)))
            return np.concatenate(out)
        b = least_squares(lambda x: np.concatenate([gap(x) / sigma, x]), np.zeros(7 * n - 6), max_nfev=20, diff_step=1e-2); return cams(b.x), float(np.sqrt((gap(b.x) ** 2).sum() / 10 / n))

    def solve(s, ids, tries=(((0, 1), 0, 756), ((1, 0), 1, 504), ((0, 1), 1, 504), ((1, 0), 0, 756))):
        """ids 사진들(첫 장이 앞)의 카메라. 돌려줌: 카메라(못 찾으면 None), 윤곽 어긋남"""
        import numpy as np
        n = len(ids); e = max(s.size[i] / s.wh[i].max() for i in ids); cs = None
        for _ in range(2):
            if cs is None:  # 처음에는 사진에서 보이는 크기 비율 그대로
                look = [s.look(i, (s.edge[i].min(0) + s.edge[i].max(0)) / 2) for i in ids]; t = [1.1 * e * s.wh[i].max() / 2 / s.f[i] for i in ids]
            else:  # 어림한 가운데를 정면으로, 같은 크기로
                look = [s.look(i, c[1]) for i, c in zip(ids, cs)]; far = [np.linalg.norm(s.at(i, c)) for i, c in zip(ids, cs)]; need = []
                for i, L, z in zip(ids, look, far):
                    q = s.ray(i, s.edge[i]) @ L.T; need.append(np.abs(q[:, :2] / q[:, 2:]).max() * z)
                t = [1.1 * max(need) / z for z in far]
            L = [c for o, fl, res in tries if (c := s.guess(ids, look, t, [(a + (n - 1) * o[0]) % n for a in range(n)], fl, res))]
            if not L:
                return None, 1.0
            cs = s.recenter(ids, s.mean(L))
        return s.fit(ids, cs)

    def shots(s, ids, cs):
        """Pixal3D 에 넣을 사진(물건이 꽉 차게, 여백 1.1)과 카메라, 덩어리가 윤곽을 채우는 비율"""
        import numpy as np, torch
        T = [s.tight(i) for i in ids]; ms = [s.shoot(i, L, t * 1.35, 96)[3].cpu().numpy() > .5 for i, (L, t) in zip(ids, T)]
        cams, cover = view_cams([np.concatenate([L @ c[0], (L @ s.at(i, c))[:, None]], 1) for i, c, (L, _) in zip(ids, cs, T)], [t * 1.35 for _, t in T], np.stack(ms), 1.35)
        return torch.stack([s.shoot(i, L, t * 1.1, 1024)[:3].movedim(0, -1) for i, (L, t) in zip(ids, T)]).cpu(), cams, cover


class DobjViews:
    """같은 물건을 다른 쪽에서 찍은 사진들(앞이 첫 장)을 Pixal3D 여러 장 모델에 넣을 사진 묶음과 카메라로 만든다 (Views). fov: 사진마다 물건을 여백 1.1 로 자른 자리의 화각(DobjFov).
    배경을 지운 물건만 보고 찾으므로 물건을 돌려 찍었든 사람이 돌며 찍었든 같다. 다른 물건이거나 안 맞는 사진은 빼고, 남은 게 앞 사진뿐이면 앞 사진 하나로 만든다"""
    RETURN_TYPES = ("IMAGE", "STRING", "STRING"); RETURN_NAMES = ("images", "cams", "info"); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        o = {f"{k}{i}": (t,) for i in (3, 4) for k, t in (("image", "IMAGE"), ("mask", "MASK"))}; o.update({f"fov{i}": ("FLOAT", {"default": 32.0}) for i in range(1, 5)})
        return {"required": {"da3_model": ("DA3_MODEL",), "image1": ("IMAGE",), "mask1": ("MASK",), "image2": ("IMAGE",), "mask2": ("MASK",)}, "optional": o}

    def run(self, da3_model, **kw):
        import itertools, json, math, time, numpy as np, torch, torch.nn.functional as F, comfy.model_management as mm
        from comfy_extras.nodes_depth_anything_3 import DA3Inference
        t0 = time.time(); pics, foc = [], []
        for i in range(1, 5):
            if kw.get(f"image{i}") is None:
                continue
            im = kw[f"image{i}"][:1, ..., :3].float().cpu(); H, W = im.shape[1:3]; m = kw[f"mask{i}"]; m = m.reshape(-1, *m.shape[-2:])[:1].float().cpu()
            m = F.interpolate(m[None], (H, W), mode="bilinear")[0] if m.shape[1:] != (H, W) else m; m = ((m - .5) / .4).clamp(0, 1)  # 윤곽을 또렷하게 (흐린 테두리에 배경색이 묻음)
            if (m > .5).sum() < 200:  # 물건을 못 찾은 사진은 뺌 (앞 사진이면 사진 전체를 물건으로 봄)
                if pics:
                    continue
                m = torch.ones_like(m)
            y, x = torch.nonzero(m[0] > .5, as_tuple=True); e = max(int(x.max() - x.min()), int(y.max() - y.min())) + 1; foc.append(e * 1.1 / 2 / math.tan(math.radians(float(kw.get(f"fov{i}") or 32.0)) / 2)); pics.append(torch.cat([im[0] * m[0][..., None], m[0][..., None]], -1).movedim(-1, 0).to(mm.get_torch_device()))
        if len({tuple(p.shape) for p in pics}) == 1:  # 크기가 같은 사진이면 같은 카메라로 보고 화각을 하나로
            foc = [math.exp(sum(map(math.log, foc)) / len(foc))] * len(foc)

        def ask(ims, res):
            g = DA3Inference._execute_multiview(da3_model, ims.cpu(), res, "upper_bound_resize", "first", "cam_dec").args[0]; K = g["intrinsics"][0].double().cpu().numpy()
            return g["extrinsics"][0].double().cpu().numpy(), [float(2 / (k[0, 0] / k[0, 2] + k[1, 1] / k[1, 2])) for k in K]
        v = Views(pics, foc, ask); n = len(pics); info = []; best = None
        for size in range(n, 1, -1):  # 다 맞으면 다 쓰고, 아니면 한 장씩 뺀 묶음 중 가장 잘 맞는 것
            for sub in itertools.combinations(range(1, n), size - 1):
                sub = [0, *sub]
                try:
                    cs, gap = v.solve(sub)
                except (ValueError, np.linalg.LinAlgError) as e:  # 계산이 터짐(NaN 등) = 카메라를 못 찾음. 사진을 줄여 계속 만든다
                    print("DobjViews", sub, type(e).__name__, str(e)[:120]); cs = None
                if not cs:
                    info.append({"ids": sub, "gap": 1.0, "cover": [0.0], "cams": []}); continue
                pic, cams, cover = v.shots(sub, cs); info.append({"ids": sub, "gap": round(gap, 5), "cover": [round(c, 3) for c in cover], "cams": [[[round(float(x), 6) for x in c[0].reshape(-1)], [round(float(x), 2) for x in c[1]], round(c[2], 6), round(c[3], 2)] for c in cs]})
                if cams and gap < GAP and min(cover) > COVER and (not best or gap < best[0]):
                    best = (gap, sub, pic, cams)
            if best:
                break
        if not best:
            L, t = v.tight(0); best = (0, [0], v.shoot(0, L, t * 1.1, 1024)[:3].movedim(0, -1)[None].cpu(), None)
        return best[2], json.dumps({"scale": 1.0, "views": best[3]}) if best[3] else "", json.dumps({"used": best[1], "tries": info, "fov": [round(math.degrees(2 * math.atan(w.max() / f)), 1) for w, f in zip(v.wh, v.f)], "secs": round(time.time() - t0, 2)})


GAP = .005  # 윤곽 어긋남이 이보다 크면 다른 물건이거나 카메라를 못 찾은 것
COVER = .9  # 모든 윤곽을 만족하는 덩어리가 어느 사진의 윤곽을 이만큼도 못 채우면 다른 물건 (시험: 같은 물건 30묶음 .91~1, 한 번만 .85 · 섞인 사진 15묶음 0~.86, 두 번은 .95·.97 로 통과)
NODE_CLASS_MAPPINGS = {"DobjFov": DobjFov, "DobjPixalCond": DobjPixalCond, "DobjViews": DobjViews}
