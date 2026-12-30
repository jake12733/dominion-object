# Dominion Object 작은 고침들과 우리 노드들 (ComfyUI 가 켜질 때 읽음)
# 1) torch 2.11+cu130 (cuDNN 9.19) 에서 Qwen3 글 생성(마스크 있는 주의 계산)이 cuDNN 주의 경로로 가면
#    "No valid execution plans built" 로 죽는다. ComfyUI 의 SDPA 순서에서 cuDNN 만 뺀다.
# 2) 서버리스 컨테이너는 CPU 가 224개로 보이지만 실제 몫(cgroup)은 그보다 훨씬 적다. scipy 등이 224개 스레드를 띄우면
#    몫을 넘겨 멈칫거려 텍스처 굽기가 2초 -> 25초로 느려진다. start.sh 가 넘긴 몫(DOBJ_CPUS)을 CPU 수로 알려 준다.
# 3) ComfyUI 의 모양 정리·굽기 노드에서 되풀이하거나 돌아가는 일 줄이기 (한 번에 4초 안팎, 결과는 같음): _Jpeg, _remesh, _raster
import os
import comfy.ops
from torch.nn.attention import SDPBackend

if isinstance(getattr(comfy.ops, "SDPA_BACKEND_PRIORITY", None), list):
    comfy.ops.SDPA_BACKEND_PRIORITY[:] = [b for b in comfy.ops.SDPA_BACKEND_PRIORITY if b != SDPBackend.CUDNN_ATTENTION]
_n = int(os.environ.get("DOBJ_CPUS") or 0)
if _n > 0:
    os.cpu_count = lambda: _n


class _Jpeg:  # GLB 에 넣을 텍스처(2048 세 장)를 PNG 로 눌렀다가 handler.py 가 풀어 JPEG 로 바꾸는 데 2초: save_glb 에 그림 대신 이것을 넘겨 처음부터 JPEG 로 (파일 안의 형식 이름은 handler.py 의 glb_jpeg 가 고침)
    def __init__(self, im):
        self.im = im

    def save(self, f, **_):
        self.im.save(f, "JPEG", quality=88, optimize=True)


def _save_glb(old, *a, **k):
    return old(*a, **{n: _Jpeg(v) if n.endswith("_image") and v is not None else v for n, v in k.items()})


def _remesh(old, v, f, smooth_iters=0, _last=[], **k):
    """면을 줄일 모양과 요철용 모양은 다듬는 횟수(smooth_iters)만 다르다: 다시 짜기는 한 번만 하고 다듬기만 따로"""
    import torch
    from comfy_extras.mesh3d.postprocess.remesh import _taubin_smooth
    same = lambda a, b: torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b) if torch.is_tensor(a) else not torch.is_tensor(b) and a == b
    key = dict(k, v=v, f=f); hit = _last and _last[0].keys() == key.keys() and all(same(key[n], _last[0][n]) for n in key)
    r = _last[1] if hit else old(v, f, smooth_iters=0, **k); _last[:] = [] if hit else [key, r]
    return (_taubin_smooth(r[0], r[1], iters=int(smooth_iters)), *r[1:])


SO = os.environ.get("DOBJ_DIR", "/runpod-volume/dobj") + "/bin/paint.so"  # native/paint.c


def _raster(old, faces, uvs, size):
    """펼친 그림의 칸마다 어느 삼각형의 어디인가: GPU 로 조각 1024개를 돌며 1초 넘게 걸리는 것을 CPU 로 0.1초에 (색과 요철을 구울 때 한 번씩 부름)"""
    try:
        import ctypes, shutil, tempfile, torch, numpy as np, comfy.model_management as mm
        from concurrent.futures import ThreadPoolExecutor
        if not hasattr(_raster, "f"):
            assert " avx2 " in open("/proc/cpuinfo").read(), "AVX2 없음"; h, p = tempfile.mkstemp("-paint.so"); os.close(h); shutil.copyfile(SO, p); _raster.f = ctypes.CDLL(p).raster  # 배포하며 볼륨의 파일을 바꿔도 안 죽게 복사본을 염
        W = int(size); F, U, T, B = np.ascontiguousarray(faces, np.int32), np.ascontiguousarray(uvs, np.float32), np.full((W, W), -1, np.int32), np.zeros((W, W, 3), np.float32); q = [ctypes.c_void_p(a.ctypes.data) for a in (U, F, T, B)]; cut = np.linspace(0, W, 17).astype(int).tolist()
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda k: _raster.f(q[0], q[1], len(F), W, cut[k], cut[k + 1], q[2], q[3]), range(16)))
        T = torch.from_numpy(T).to(mm.get_torch_device()); return T.clamp(min=0).long(), torch.from_numpy(B).to(T.device), T >= 0
    except Exception as e:
        print("dobj_fix raster", type(e).__name__, str(e)[:200]); return old(faces, uvs, size)


for _node, _name, _new in (("MeshToFile3D", "save_glb", _save_glb), ("RemeshMesh", "remesh_narrow_band_dc", _remesh), ("BakeTextureFromVoxel", "_rasterize_uv_barycentric", _raster)):
    try:  # ComfyUI 는 이 파일들을 다른 모듈 이름으로 읽어서, 노드가 실제로 쓰는 쪽의 함수를 바꿔 끼운다
        import nodes, functools
        _g = nodes.NODE_CLASS_MAPPINGS[_node].execute.__func__.__globals__; _g[_name] = functools.partial(_new, _g[_name])
    except Exception as e:  # ComfyUI 가 바뀌어 못 끼우면 하던 대로
        print("dobj_fix", _name, type(e).__name__, str(e)[:200])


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
    """Pixal3D 조건 (모양용 + 색용 한 번에, 사진 1장). 공식 노드를 모양용·색용으로 두 번 쓰면 안 쓰는 해상도까지 두 번씩 만들어 7초가 걸려서, 단계마다 필요한 것만 만든다"""
    RETURN_TYPES = ("CONDITIONING",) * 4; RETURN_NAMES = ("shape+", "shape-", "tex+", "tex-"); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip_vision_model": ("CLIP_VISION",), "shape_image": ("IMAGE",), "tex_image": ("IMAGE",), "fov": ("FLOAT", {"default": 32.0, "min": 1.0, "max": 170.0})}}

    def run(self, clip_vision_model, shape_image, tex_image, fov):
        import math, torch, comfy.model_management as mm
        from comfy_extras import nodes_trellis2 as nt
        dev, off = mm.get_torch_device(), mm.intermediate_device()
        hr_dev = dev if mm.get_total_memory(dev) > 40e9 else off  # 큰 GPU 면 사진 특징을 GPU 에 둔 채로 (CPU 로 옮겼다 되가져오기 생략)
        ang = torch.tensor([math.radians(fov)]); T = nt.build_proj_transform_matrix(0.5 / torch.tan(ang / 2), 1, "cpu")

        def cond(img, tex):
            e = nt._dino_encode_batch(clip_vision_model, img[:1], hr_dev, want_patches=True); lo, hi, comp = e["patches_512"], e["patches_1024"], e["composites"]
            up = lambda f, size, to: nt._naf_upsample(clip_vision_model.naf, f, comp, size, (to, to), hr_dev, dev)
            st = {"tex_1024": {"feature_map": hi, "feature_map_hr": up(hi, 1024, 1024), "image_resolution": 1024}} if tex else {
                "ss": {"feature_map": lo, "feature_map_hr": None, "image_resolution": 512},
                "shape_512": {"feature_map": lo, "feature_map_hr": up(lo, 512, 512), "image_resolution": 512},
                "shape_1024": {"feature_map": hi, "feature_map_hr": up(hi, 1024, 512), "image_resolution": 1024}}
            pack = {"stages": st, "transform_matrix": T, "camera_angle_x": ang, "mesh_scale": torch.ones(1), "num_views": 1, "patch_size": 16}
            g5, g10 = (e[k].to(off) for k in ("global_512", "global_1024"))
            x = {"proj_feat_pack": pack}
            if not tex:
                x["trellis2_proj_feats"] = nt.compute_stage_proj_feats(pack, "ss", dense_grid_resolution=16, batch_size=1, device=dev)
            return [[g5, dict(x, embeds=g10)]], [[torch.zeros_like(g5), dict(x, embeds=torch.zeros_like(g10))]]
        return cond(shape_image, False) + cond(tex_image, True)


class DobjPics:
    """색 입히기에 쓸 사진(2048)과 윤곽(1024)을 서버 코드로 넘긴다. PNG 로 저장하고 읽으면 한 장에 0.5초 안팎이라 압축 없이 /tmp 에 둔다"""
    RETURN_TYPES = (); OUTPUT_NODE = True; FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pic": ("IMAGE",), "mask": ("IMAGE",), "path": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, **k):
        return float("nan")

    def run(self, pic, mask, path):
        import numpy as np
        a = lambda t: (t[0].float().cpu().clamp(0, 1) * 255 + 0.5).numpy().astype(np.uint8)
        np.savez(path, pic=a(pic)[..., :3], mask=a(mask)[..., 0]); return {"ui": {"text": [path]}}


class DobjPick:
    """뼈대 후보 여러 개(64칸)에서 사진들의 윤곽과 가장 잘 겹치는 하나를 골라 32칸으로 줄인다.
    정답 스캔 22개(후보 4개씩, DobjTurns 와 함께)에서 아무거나 쓸 때 오차 1.77%, 이렇게 고르면 1.62%, 정답을 보고 고르면 1.59%. 몇 걸음만 간 어림으로 미리 고르는 것은 잘 안 맞음(1.77%).
    사진마다 어디서 찍었는지 모르므로 후보를 648 방향(한 바퀴 72 x 기울기 9)에서 본 윤곽 중 가장 잘 겹치는 값을 쓴다"""
    RETURN_TYPES = ("VOXEL",); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"voxel": ("VOXEL",), "mask0": ("MASK",)}, "optional": {f"mask{i}": ("MASK",) for i in range(1, 4)}}

    def run(self, voxel, **masks):
        import math, torch, comfy.model_management as mm
        dev = mm.get_torch_device(); v = voxel.data.to(dev) > 0; N, R, S = 64, v.shape[-1], []
        try:
            T = []
            for m in masks.values():  # 윤곽을 N 칸 네모에 꽉 차게
                m = m.reshape(-1, *m.shape[-2:])[0].to(dev) > 0.5; y, x = torch.nonzero(m, as_tuple=True); y0, y1, x0, x1 = (float(k) for k in (y.min(), y.max() + 1, x.min(), x.max() + 1))
                o = ((torch.arange(N * 3, device=dev) + 0.5) / 3 - N / 2) * max(y1 - y0, x1 - x0) / (N - 2); a, b = (o + (y0 + y1) / 2).floor().long(), (o + (x0 + x1) / 2).floor().long()
                g = m[a.clamp(0, m.shape[0] - 1)][:, b.clamp(0, m.shape[1] - 1)] & ((a >= 0) & (a < m.shape[0]))[:, None] & ((b >= 0) & (b < m.shape[1])); T.append(g.reshape(N, 3, N, 3).float().mean((1, 3)).flatten())
            T = torch.stack(T); w = torch.arange(0, 360, 5, device=dev) * math.pi / 180; c, s, z = torch.cos(w), torch.sin(w), torch.zeros_like(w)
            for one in v:
                X = (torch.nonzero(one) + 0.5) / R; P = torch.stack([X[:, 0], X[:, 2], -X[:, 1]], 1); lo, hi = P.min(0).values, P.max(0).values; L = (hi - lo).max(); P = (P - (lo + hi) / 2) / L; best = torch.zeros(len(T), device=dev)
                for p in range(0, 63, 7):
                    d, e = math.cos(math.radians(p)), math.sin(math.radians(p)); A = torch.stack([c, z, -s, -s * e, z + d, -c * e, s * d, z + e, c * d], 1).reshape(-1, 3, 3)  # 오른쪽, 위, 카메라 쪽
                    q = P @ A.transpose(1, 2); k = 1 / (2.2 - q[..., 2]); x, y, r = q[..., 0] * k, -q[..., 1] * k, k * 0.5 / R / L; x0, x1, y0, y1 = (x - r).amin(1), (x + r).amax(1), (y - r).amin(1), (y + r).amax(1); f = (N - 2) / torch.maximum(x1 - x0, y1 - y0)
                    at = lambda t, a, b: ((t - ((a + b) / 2)[:, None]) * f[:, None] + N / 2).round().long().clamp(0, N); u0, u1, v0, v1 = at(x - r, x0, x1), at(x + r, x0, x1), at(y - r, y0, y1), at(y + r, y0, y1); I = torch.zeros(len(A), (N + 1) ** 2, device=dev)
                    for a, b, h in ((v0, u0, 1.0), (v0, u1, -1.0), (v1, u0, -1.0), (v1, u1, 1.0)):  # 칸마다 네모 한 장: 네 귀퉁이에 +1 -1 을 적고 두 번 더해 가면 채워진다
                        I.scatter_add_(1, a * (N + 1) + b, torch.full_like(x, h))
                    m = (I.reshape(-1, N + 1, N + 1).cumsum(1).cumsum(2)[:, :N, :N] > 0.5).float().flatten(1); i = m @ T.T; best = torch.maximum(best, (i / (m.sum(1)[:, None] + T.sum(1) - i)).amax(0))
                S.append(float(best.mean()))
            i = max(range(len(S)), key=S.__getitem__)
        except Exception as e:  # 못 고르면 첫 번째
            print("DobjPick", type(e).__name__, str(e)[:200]); i = 0
        return {"ui": {"text": [str([round(x, 4) for x in S]) + " " + str(i)]}, "result": (type(voxel)(torch.nn.functional.max_pool3d(v[i:i + 1].float()[None], R // 32)[0]),)}


class DobjTurns:
    """사진 여러 장의 조건을 매 걸음 다 셈해 평균하는 대신 걸음마다 한 장씩 번갈아 쓰게 한다 (TRELLIS 공식 다중 사진의 stochastic 방식)"""
    RETURN_TYPES = ("MODEL",); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "full": ("INT", {"default": 0, "min": 0, "max": 100})}}  # full: 처음 몇 걸음은 모든 사진으로 (색의 큰 틀)

    def run(self, model, full):
        import comfy.samplers
        m = model.clone()

        def turn(a):
            o = a["model_options"]; g = o["transformer_options"]["sample_sigmas"]; i = int((g - a["sigma"].max().to(g)).abs().argmin()); pos, *rest = a["conds"]  # i: 지금 몇째 걸음
            return comfy.samplers.calc_cond_batch(a["model"], [pos if i < full else [pos[(i - full) % len(pos)]], *rest], a["input"], a["sigma"], {k: v for k, v in o.items() if k != "sampler_calc_cond_batch_function"})
        m.set_model_sampler_calc_cond_batch_function(turn); return (m,)


NODE_CLASS_MAPPINGS = {"DobjFov": DobjFov, "DobjPixalCond": DobjPixalCond, "DobjPics": DobjPics, "DobjPick": DobjPick, "DobjTurns": DobjTurns}
