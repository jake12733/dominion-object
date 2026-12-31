# Dominion Object 작은 고침들과 우리 노드들 (ComfyUI 가 켜질 때 읽음)
# 1) torch 2.11+cu130 (cuDNN 9.19) 에서 Qwen3 글 생성(마스크 있는 주의 계산)이 cuDNN 주의 경로로 가면
#    "No valid execution plans built" 로 죽는다. ComfyUI 의 SDPA 순서에서 cuDNN 만 뺀다.
# 2) 서버리스 컨테이너는 CPU 가 224개로 보이지만 실제 몫(cgroup)은 그보다 훨씬 적다. scipy 등이 224개 스레드를 띄우면
#    몫을 넘겨 멈칫거려 텍스처 굽기가 2초 -> 25초로 느려진다. start.sh 가 넘긴 몫(DOBJ_CPUS)을 CPU 수로 알려 준다.
# 3) ComfyUI 의 모양 정리·굽기 노드에서 되풀이하거나 돌아가는 일 줄이기 (한 번에 4초 안팎, 결과는 같음): _Jpeg, _remesh, _raster, _crossed
# 4) ComfyUI 는 지난 작업들의 결과를 컴퓨터 메모리가 모자랄 때까지 들고 있는데 GPU 에 있는 것은 세지 않는다: 사진 특징(한 번에 3.7GB)이 쌓여,
#    한 워커가 열댓 번 만들면 GPU 가 차서 그 뒤로 모두 실패했음. 작업을 시작할 때 GPU 에 있는 지난 결과를 버린다 (불러 둔 모델은 그대로): _clean
# 5) 한 작업에 GPU 드라이버를 천 번쯤 불렀는데, 같은 기계의 다른 손님이 드라이버를 붙잡고 있으면 그동안 우리도 멈춘다(스무 번에 한 번쯤 17~22초). 메모리를 돌려줬다 다시 빌리고 빈자리를 되묻는 것이 거의 다라서,
#    80GB 급에서는 들고 있고 덜 묻는다: _drop, _room, _total, _pool. 미리 크게 빌려 두는 것은 dobj_fast.py
import ctypes, os, tempfile, threading
import torch
import comfy.model_management as mm, comfy.ops, nodes
from torch.nn.attention import SDPBackend

if isinstance(getattr(comfy.ops, "SDPA_BACKEND_PRIORITY", None), list):
    comfy.ops.SDPA_BACKEND_PRIORITY[:] = [b for b in comfy.ops.SDPA_BACKEND_PRIORITY if b != SDPBackend.CUDNN_ATTENTION]
_n = int(os.environ.get("DOBJ_CPUS") or 0)
if _n > 0:
    os.cpu_count = lambda n=_n: n


class _Jpeg:  # GLB 에 넣을 텍스처(2048 세 장)를 PNG 로 눌렀다가 handler.py 가 풀어 JPEG 로 바꾸는 데 2초: save_glb 에 그림 대신 이것을 넘겨 처음부터 JPEG 로 (파일 안의 형식 이름은 handler.py 의 glb_jpeg 가 고침)
    def __init__(self, im):  # 세 장을 동시에 누름. 진짜 파일에 써야 Pillow 가 다른 줄도 돌게 놓아준다 (메모리에 쓰면 차례로 도는 것과 같음)
        self.f, self.t = tempfile.TemporaryFile(), threading.Thread(target=lambda: im.save(self.f, "JPEG", quality=88, optimize=True)); self.t.start()

    def save(self, f, **_):
        self.t.join(); assert self.f.tell(), "JPEG 저장 실패"; self.f.seek(0); f.write(self.f.read()); self.f.close()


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


def paint_so():
    """native/paint.c 의 함수들. 배포하며 볼륨의 파일을 바꿔도 안 죽게 복사본을 염"""
    import ctypes, shutil
    if not hasattr(paint_so, "so"):
        assert " avx2 " in open("/proc/cpuinfo").read(), "AVX2 없음"; h, p = tempfile.mkstemp("-paint.so"); os.close(h); shutil.copyfile(SO, p); paint_so.so = ctypes.CDLL(p)
    return paint_so.so


def _raster(old, faces, uvs, size, _last=[], _one=threading.Lock()):
    """펼친 그림의 칸마다 어느 삼각형의 어디인가: GPU 로 조각 1024개를 돌며 1초 넘게 걸리는 것을 CPU 로 0.1초에. 색과 요철을 구울 때 한 번씩 부르므로 두 번째는 앞의 것을 그대로 줌"""
    try:
        import ctypes, torch, numpy as np, comfy.model_management as mm
        from concurrent.futures import ThreadPoolExecutor
        W = int(size); F, U = np.ascontiguousarray(faces, np.int32), np.ascontiguousarray(uvs, np.float32)
        with _one:
            if _last and _last[0] == W and np.array_equal(_last[1], F) and np.array_equal(_last[2], U):
                r = _last[3]; _last.clear(); return r
            T, B = np.full((W, W), -1, np.int32), np.zeros((W, W, 3), np.float32); q = [ctypes.c_void_p(a.ctypes.data) for a in (U, F, T, B)]; cut = np.linspace(0, W, 17).astype(int).tolist(); f = paint_so().raster
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(lambda k: f(q[0], q[1], len(F), W, cut[k], cut[k + 1], q[2], q[3]), range(16)))
            T = torch.from_numpy(T).to(mm.get_torch_device()); r = T.clamp(min=0).long(), torch.from_numpy(B).to(T.device), T >= 0; torch.cuda.current_stream().synchronize()  # 다른 줄(stream)에서도 씀
            _last[:] = [W, F.copy(), U.copy(), r]; return r
    except Exception as e:
        print("dobj_fix raster", type(e).__name__, str(e)[:200]); return old(faces, uvs, size)


def _crossed(old, uvs, faces, near, *a):
    """펼친 조각의 테두리가 스스로 엇갈리나: 조각 900개를 하나씩 numpy 로 보는 데 0.3초 걸리던 것"""
    import ctypes, numpy as np
    try:
        q = [np.ascontiguousarray(x, t) for x, t in ((uvs, np.float64), (faces, np.int64), (near, np.int64))]; r = paint_so().crossed(*(ctypes.c_void_p(x.ctypes.data) for x in q), ctypes.c_int64(len(faces)))
    except Exception:
        r = -1
    return old(uvs, faces, near, *a) if r < 0 else bool(r)


for _node, _mod, _name, _new in (("MeshToFile3D", "", "save_glb", _save_glb), ("RemeshMesh", "", "remesh_narrow_band_dc", _remesh), ("BakeTextureFromVoxel", "", "_rasterize_uv_barycentric", _raster), ("UnwrapMesh", "_uv_param", "_uv_boundary_self_intersects", _crossed)):
    try:  # ComfyUI 는 이 파일들을 다른 모듈 이름으로 읽어서, 노드가 실제로 쓰는 쪽의 함수를 바꿔 끼운다
        import functools
        _g = nodes.NODE_CLASS_MAPPINGS[_node].execute.__func__.__globals__; _g = vars(_g[_mod]) if _mod else _g; _g[_name] = functools.partial(_new, _g[_name])
    except Exception as e:  # ComfyUI 가 바뀌어 못 끼우면 하던 대로
        print("dobj_fix", _name, type(e).__name__, str(e)[:200])


def _on_gpu(x):
    """노드의 결과에 GPU 텐서가 들어 있나 (모델 묶음은 텐서가 아니므로 아님)"""
    if type(x).__module__.endswith("geometry_types"):  # MESH, VOXEL
        x = vars(x)
    return any(map(_on_gpu, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else torch.is_tensor(x) and x.device.type == "cuda"


def _clean(self):
    now = self.active_generation()
    for k in [k for k, e in self.cache.items() if self.used_generation.get(k, 0) < now and _on_gpu(e.outputs)]:
        [d.pop(k, None) for d in (self.cache, self.used_generation, self.timestamps, self.children)]
    _clean.old(self)


try:
    from comfy_execution.caching import RAMPressureCache
    _clean.old, RAMPressureCache.clean_unused = RAMPressureCache.clean_unused, _clean
except Exception as e:
    print("dobj_fix cache", type(e).__name__, str(e)[:200])


_big = mm.get_total_memory(mm.get_torch_device()) if torch.cuda.is_available() else 0


def _total(dev=None, torch_total_too=False):
    """GPU 의 크기: 안 변하므로 처음 것"""
    return _total.old(dev, torch_total_too) if torch_total_too or getattr(dev, "type", "cuda") != "cuda" else _big


def _room(dev=None, torch_free_too=False, ask=False):
    """빈자리: torch 가 쓰는 만큼은 torch 에게 묻고, 나머지는 작업이 끝날 때 드라이버에 물어 둔 것"""
    if getattr(dev, "type", "cuda") != "cuda":
        return _room.old(dev, torch_free_too)
    s = torch.cuda.memory_stats_as_nested_dict(); kept, used = (s[k]["all"]["current"] for k in ("reserved_bytes", "active_bytes"))
    if ask or not _room.all:
        _room.all = torch.cuda.mem_get_info()[0] + kept
    return (_room.all - used, kept - used) if torch_free_too else _room.all - used


def _drop(force=False):
    """작업이 끝날 때마다 torch 가 들고 있던 것을 다 돌려주던 것: 20GB 넘게 비었으면 그대로 둠 (모자라면 torch 가 스스로 돌려준다)"""
    all_, ours = _room(None, True, True)
    if force or all_ - ours < 20e9:
        _drop.old(force)


_room.all = 0
if _big > 70e9:
    for _k, _f in (("soft_empty_cache", _drop), ("get_free_memory", _room), ("get_total_memory", _total)):
        _f.old = getattr(mm, _k); setattr(mm, _k, _f)
try:  # int8 계산(comfy_kitchen)이 걸음마다 드라이버에서 빌리는 임시 자리: GPU 를 기다릴 때마다 드라이버가 걷어 가지 않게
    _cu, _dev, _pool = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.c_void_p()
    assert not (_cu.cuDeviceGet(ctypes.byref(_dev), 0) or _cu.cuDeviceGetDefaultMemPool(ctypes.byref(_pool), _dev) or _cu.cuMemPoolSetAttribute(_pool, 4, ctypes.byref(ctypes.c_uint64(4 << 30))))  # 4: RELEASE_THRESHOLD
except Exception as e:
    print("dobj_fix pool", type(e).__name__, str(e)[:200])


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
    """Pixal3D 조건 (모양용 + 색용 한 번에, 사진 1장). 공식 노드를 모양용·색용으로 두 번 쓰면 안 쓰는 해상도까지 두 번씩 만들어 7초가 걸려서, 단계마다 필요한 것만 만든다.
    part: shape · tex 면 그쪽만 (색용은 모양 정리가 도는 사이에 만듦, handler.py 의 overlap). after: 이 값이 나온 다음에 돌게"""
    RETURN_TYPES = ("CONDITIONING",) * 4; RETURN_NAMES = ("shape+", "shape-", "tex+", "tex-"); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip_vision_model": ("CLIP_VISION",), "shape_image": ("IMAGE",), "tex_image": ("IMAGE",), "fov": ("FLOAT", {"default": 32.0, "min": 1.0, "max": 170.0})}, "optional": {"part": ("STRING", {"default": ""}), "after": ("LATENT",)}}

    def run(self, clip_vision_model, shape_image, tex_image, fov, part="", after=None):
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
        return (cond(shape_image, False) if part != "tex" else (None, None)) + (cond(tex_image, True) if part != "shape" else (None, None))


class DobjPics:
    """색 입히기에 쓸 사진(2048)과 윤곽(1024)을 서버 코드로 넘긴다. PNG 로 저장하고 읽으면 한 장에 0.5초 안팎이라 압축 없이 /tmp 에 둔다"""
    RETURN_TYPES = (); OUTPUT_NODE = True; FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pic": ("IMAGE",), "mask": ("IMAGE",), "path": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, **k):
        return float("nan")

    def run(self, pic, mask, path, fov=0.0):
        import numpy as np
        a = lambda t: (t[0].float().cpu().clamp(0, 1) * 255 + 0.5).numpy().astype(np.uint8)
        np.savez(path + ".tmp.npz", pic=a(pic)[..., :3], mask=a(mask)[..., 0], fov=fov); os.replace(path + ".tmp.npz", path); return {"ui": {"text": [path]}}  # 다 쓴 뒤에 이름을 바꿈: handler.py 가 만드는 도중에도 기다렸다 읽음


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


def _soft(self):
    """그림 노드가 내놓는 PNG 는 handler.py 가 바로 읽고 지우는 임시 파일: 덜 눌러서 빨리 (칸의 값은 같음)"""
    _soft.old(self); self.compress_level = 1


_soft.old, nodes.SaveImage.__init__ = nodes.SaveImage.__init__, _soft
NODE_CLASS_MAPPINGS = {"DobjFov": DobjFov, "DobjPixalCond": DobjPixalCond, "DobjPics": DobjPics, "DobjPick": DobjPick, "DobjTurns": DobjTurns}
