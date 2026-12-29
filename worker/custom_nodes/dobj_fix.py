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
    공식 Pixal3D 틀이 쓰는 MoGe 2·3 은 가중치가 비상업 전용(CC BY-NC-SA 4.0)이라 쓰지 않는다"""
    RETURN_TYPES = ("FLOAT",); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"da3_model": ("DA3_MODEL",), "image": ("IMAGE",), "mask": ("MASK",), "pad_factor": ("FLOAT", {"default": 1.1})}}

    def run(self, da3_model, image, mask, pad_factor):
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


class DobjViews:
    """같은 물건을 다른 쪽에서 찍은 사진들(앞이 첫 장)의 카메라 위치를 Depth Anything 3 Base(Apache-2.0)로 찾아, Pixal3D 여러 장 모델에 넣을 사진 묶음과 카메라로 만든다.
    배경을 지운 물건만 보고 찾으므로 물건을 돌려 찍었든 사람이 돌며 찍었든 같다 (스캔 6개로 방향 오차 1~7도, 화면 어긋남 약 1%).
    맞지 않는 사진(윤곽을 95.5% 미만만 채움, 정답은 98% 이상·60도 틀리면 95% 이하)은 뺀다. 남은 게 앞 사진뿐이면 앞 사진 하나로 만든다"""
    RETURN_TYPES = ("IMAGE", "STRING", "STRING"); RETURN_NAMES = ("images", "cams", "info"); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"da3_model": ("DA3_MODEL",), "image1": ("IMAGE",), "mask1": ("MASK",), "image2": ("IMAGE",), "mask2": ("MASK",)},
                "optional": {"image3": ("IMAGE",), "mask3": ("MASK",), "image4": ("IMAGE",), "mask4": ("MASK",)}}

    def run(self, da3_model, **kw):
        import json, math, torch, numpy as np, torch.nn.functional as F
        from comfy_extras.nodes_depth_anything_3 import DA3Inference
        PAD, S = 1.35, 1024; big, tight, ms = [], [], []
        for i in range(1, 5):
            if kw.get(f"image{i}") is None:
                continue
            im = kw[f"image{i}"][:1, ..., :3].float().cpu(); H, W = im.shape[1:3]; m = kw[f"mask{i}"]; m = m.reshape(-1, *m.shape[-2:])[:1].float().cpu()
            if m.shape[1:] != (H, W):
                m = F.interpolate(m[None], (H, W), mode="bilinear")[0]
            m = ((m - .5) / .4).clamp(0, 1)  # 윤곽을 또렷하게 (흐린 테두리에 배경색이 묻음)
            if not (m > .5).any():  # 물건을 못 찾은 사진은 뺌 (앞 사진이면 사진 전체를 물건으로 봄)
                if big:
                    continue
                m = torch.ones_like(m)
            y, x = torch.nonzero(m[0] > .5, as_tuple=True); x0, x1, y0, y1 = int(x.min()), int(x.max()) + 1, int(y.min()), int(y.max()) + 1; e = max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            rgba = torch.cat([im * m[..., None], m[..., None]], -1).movedim(-1, 1)

            def cut(pad):  # 가운데·크기를 소수점까지 맞춰 자름
                h = e * pad / 2; u = torch.linspace(-1 + 1 / S, 1 - 1 / S, S); gx, gy = (cx + u * h) / W * 2 - 1, (cy + u * h) / H * 2 - 1
                k = max(1.0, 2 * h / S); src = rgba if k < 1.5 else F.interpolate(rgba, scale_factor=1 / k, mode="area")
                return F.grid_sample(src, torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            a = cut(PAD); big.append(a[:3].movedim(0, -1)); ms.append(F.interpolate(a[None, 3:], (96, 96), mode="area")[0, 0].numpy() > .5); tight.append(cut(1.1)[:3].movedim(0, -1))
        import itertools
        n, info, keep, cams = len(big), [], [0], None
        for size in range(n, 1, -1):  # 다 맞으면 다 쓰고, 아니면 한 장씩 뺀 묶음 중 가장 잘 맞는 것
            best = (0.955, None, None)
            for sub in itertools.combinations(range(1, n), size - 1):
                sub = [0, *sub]; g = DA3Inference._execute_multiview(da3_model, torch.stack([big[i] for i in sub]), 504, "upper_bound_resize", "first", "cam_dec").args[0]; K = g["intrinsics"][0].float().numpy()
                c, cover = view_cams(g["extrinsics"][0].float().numpy(), [float(k[0, 2] / k[0, 0]) for k in K], np.stack([ms[i] for i in sub]), PAD); info.append([sub, [round(x, 3) for x in cover]])
                if c and min(cover) >= best[0]:
                    best = (min(cover), sub, c)
            if best[1]:
                keep, cams = best[1], best[2]; break
        return (torch.stack([tight[i] for i in keep]), json.dumps({"scale": 1.0, "views": cams}) if cams else "", json.dumps({"used": keep, "tries": info}))


NODE_CLASS_MAPPINGS = {"DobjFov": DobjFov, "DobjPixalCond": DobjPixalCond, "DobjViews": DobjViews}
