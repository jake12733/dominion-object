# Dominion Object 빠르게 (2026-12-31)
# 모양이 나온 뒤 '모양 정리'(다시 짜기 · 면 줄이기 · 펼치기 · 요철 굽기)와 '색 계산'은 서로를 기다릴 필요가 없다.
# DobjMeshStart 가 모양 정리를 뒤에서 시작해 두고, 본 줄은 그동안 색을 계산한 뒤 DobjColor 에서 만난다. GPU 를 통째로 쓰는 다시 짜기(0.6초)만 먼저: 겹치면 서로 밀려 1.9초가 됨.
# GLB 하나로 묶는 대신 모양(.glb) · 요철(_n.npy) · 색(_b.npy) · 금속/거칠기(_m.npy)를 되는 대로 plan 의 out 이름으로 내놓는다: handler.py 가 색을 기다리는 동안 앞의 것부터 눌러 보냄.
# 하던 노드를 같은 값으로 그대로 부르고, 색 굽기만 같은 셈을 GPU 안에서 끝낸다(하던 노드는 CPU 를 오가느라 0.7초). 결과는 하던 것과 같다. 순서표는 handler.py 의 overlap 이 바꾼다.
# 이 파일을 못 읽으면 노드가 없는 것이므로 handler.py 가 하던 순서대로 만든다.
import contextlib, contextvars, functools, itertools, json, os, threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

import numpy as np
import torch
import nodes
import comfy.model_management as mm
from comfy_api.latest import _io

G = nodes.NODE_CLASS_MAPPINGS["BakeTextureFromVoxel"].execute.__func__.__globals__  # 모양 노드들이 실제로 쓰는 모듈 (dobj_fix.py 와 같은 까닭)
EX, SIDE = ThreadPoolExecutor(1, "dobj-mesh"), ThreadPoolExecutor(5, "dobj-mesh-side")  # EX 는 한 번에 하나만: numba 와 _remesh 의 기억을 두 작업이 함께 건드리지 않게
NOW = [None]  # 지금 하는 작업


def _normals(V, F, weld=True):
    """_smooth_vertex_normals 와 한 비트도 안 다르게 (더하는 순서까지 같음) 4배 빠르게: 자리 세 칸을 정수 하나로 묶어 찾고, 한 번에 더한다"""
    if not (weld and len(V) and len(F)):
        return _normals.old(V, F, weld)
    t = V[F]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); lo = V.min(0); q = np.round((V - lo) * (1.0 / (max(float((V.max(0) - lo).max()), 1e-9) * 1e-5))).astype(np.int64)
    _, g = np.unique((q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2], return_inverse=True); at = g[F.T.ravel()]; m = int(g.max()) + 1
    N = np.stack([np.bincount(at, np.tile(n[:, k], 3), m) for k in range(3)], 1)[g]; L = np.linalg.norm(N, axis=1, keepdims=True); N /= np.where(L > 1e-12, L, 1.0); return N.astype(np.float32)


_normals.old = G["_smooth_vertex_normals"]; G["_smooth_vertex_normals"] = _normals


def _nearest(mask, _last=[], _one=threading.Lock()):
    """그림의 칸마다 어느 칸의 값을 쓰나 (빈칸은 가장 가까운 칸): _jfa_fill 로 셈하되, 윤곽만 보고 정해지므로 한 번만 찾아 색 · 금속 · 요철 그림에 함께 씀"""
    with _one:
        if not (_last and _last[0].shape == mask.shape and torch.equal(_last[0], mask)):
            _last[:] = mask, _fill.old(torch.arange(mask.numel(), device=mask.device).reshape(*mask.shape, 1), mask).reshape(-1); torch.cuda.current_stream().synchronize()  # 다른 줄(stream)에서도 씀
        return _last[1]


def _fill(it, mask):
    return it.reshape(-1, it.shape[-1])[_nearest(mask)].reshape(it.shape)


_fill.old = G["_jfa_fill"]; G["_jfa_fill"] = _fill


def _free_gil():
    """펼친 조각을 칸에 채우는 numba 계산(0.4초)이 파이썬을 붙들어 색 계산이 멈추지 않게: 같은 함수를 nogil 로 다시 번역. 번역 저장소는 따로 (numba 는 이 설정을 저장 이름에 넣지 않음)"""
    import numba
    p, old = vars(G["_uv_pack"]), numba.config.CACHE_DIR
    try:
        if old:
            numba.config.CACHE_DIR = old.rstrip("/\\") + "_nogil"; os.makedirs(numba.config.CACHE_DIR, exist_ok=True)
        for n in ("_prepare_dims_jit", "_raster_all_jit", "_place_all_jit"):
            p[n] = numba.njit(cache=True, boundscheck=False, parallel=True, nogil=True)(p[n].py_func)
    finally:
        numba.config.CACHE_DIR = old


try:
    _free_gil()
except Exception as e:  # numba 가 없는 기계: 하던 대로
    print("dobj_fast nogil", type(e).__name__, str(e)[:200])
_prep = G["_prepare_gpu_mesh_processing"]  # 자리 만들기(다른 모델 내리기)는 본 줄과 겹치면 안 됨: 뒤에서 돌 때는 건너뜀 (80GB 기계에서만 뒤로 돌림)
# 고품질의 다시 짜기는 칸 수(1024 의 세제곱)만 보고 69GB 를 부탁해, 올려 둔 모델을 다 내렸다 다시 올렸음(7초). 실제로 쓰는 것은 그보다 훨씬 적음
G["_prepare_gpu_mesh_processing"] = lambda dev, need: None if threading.current_thread().name.startswith("dobj-mesh") else _prep(dev, min(need, 40e9))


def _node(plan, **links):
    """노드 하나를 ComfyUI 실행기와 같은 방법으로 부름. plan: [종류, 값]"""
    c = nodes.NODE_CLASS_MAPPINGS[plan[0]]; v = {**plan[1], **links}; d = _io.get_finalized_class_inputs(c.INPUT_TYPES(), v)[2]; d["hidden_inputs"] = {}
    return c.PREPARE_CLASS_CLONE(d).execute(**_io.build_nested_inputs(v, d)).args[0]


def _go(pool, f, *a):
    return pool.submit(contextvars.copy_context().run, f, *a)  # 진행률이 지금 노드 것으로 적히게


@functools.lru_cache(None)
def _line(who):
    """GPU 에서 따로 줄을 서야 색 계산이 쌓아 둔 일을 기다리지 않음. 줄마다 빌린 메모리를 따로 쥐므로 일마다 하나를 정해 두고 계속 씀"""
    return torch.cuda.Stream(mm.get_torch_device(), priority=-1)


def _mode(line):
    s = contextlib.ExitStack(); s.enter_context(torch.inference_mode())
    if line:
        s.enter_context(torch.cuda.stream(line))
    return s


def _put(path, a):
    """handler.py 가 읽을 파일: 다 쓴 뒤에 이름을 바꿔서, 보이면 온전한 것"""
    with open(path + ".tmp", "wb") as f:
        f.write(a) if isinstance(a, bytes) else np.save(f, a)
    os.replace(path + ".tmp", path)


def _u8(t, of=...):
    return (t.clamp(0.0, 1.0) * 255).to(torch.uint8)[of].cpu().numpy()  # ComfyUI 가 GLB 에 그림을 넣을 때와 같은 값


def _shape(low, p, line):
    """모양만 든 GLB (그림 자리는 한 칸짜리로 채움): 하던 노드 셋을 그대로 부르므로 모양 데이터는 하던 것과 같다"""
    with _mode(line):
        m = _node(p["apply"], mesh=low, **{k: torch.full((1, 1, 1, 3), v) for k, v in p["maps"].items()}); _put(p["out"] + ".glb", _node(p["file"], mesh=_node(p["normals"], mesh=m)).get_bytes())


def _spots(low, mesh, size, at, line):
    """색을 뽑을 자리 -> at: 그물이 덮는 칸의 번호, 그 칸이 있는 자리(촘촘한 원래 모양 위로 옮긴 것), 칸마다 어느 칸의 색을 쓰나. BakeTextureFromVoxel 의 앞부분과 같은 셈"""
    with _mode(line):
        dev = mm.get_torch_device(); (v, f), (rv, rf) = (G["get_mesh_batch_item"](m, 0)[:2] for m in (low, mesh)); uv = G["_normalize_uvs_to_unit"](low.uvs[0, :len(v)].cpu().numpy())
        face, bary, mask = G["_rasterize_uv_barycentric"](f.cpu().numpy(), uv, size); spot = mask.reshape(-1).nonzero()[:, 0]; P = (bary.reshape(-1, 3)[spot][:, :, None] * v.to(dev).float()[f.to(dev).long()[face.reshape(-1)[spot]]]).sum(1)
        tri = rv.to(dev).float()[rf.to(dev).long()]; bvh = G["_build_triangle_bvh"](tri); near = lambda q: G["_closest_points_on_mesh_bvh"](q, tri, bvh); k = max(1, -(-size // 1024)); m = mask[::k, ::k]
        if k > 1 and bool(m.any()):  # 하던 대로: 옮길 거리는 1024 칸에서만 재고 부드럽게 늘림
            lo = torch.zeros(size * size, 3, device=dev).index_put_((spot,), P).reshape(size, size, 3)[::k, ::k][m]; d = torch.zeros(*m.shape, 3, device=dev); d[m] = near(lo) - lo; i = torch.from_numpy(G["ndi"].distance_transform_edt(~m.cpu().numpy(), return_distances=False, return_indices=True)).to(dev).long()
            P = P + torch.nn.functional.interpolate(d[i[0], i[1]].permute(2, 0, 1)[None], size=(size, size), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).reshape(-1, 3)[spot]
        else:
            P = near(P)
        r = spot, P, _nearest(mask); torch.cuda.current_stream().synchronize(); at.set_result(r)


def _colors(P, voxel):
    """자리마다 색 · 금속 · 거칠기 (_sample_voxel_attrs_per_texel 과 같은 셈): 둘레 여덟 칸을 섞고, 여덟 칸이 다 비었으면 가장 가까운 칸"""
    dev, R = P.device, int(voxel.resolution); ty = torch.int32 if R ** 3 <= torch.iinfo(torch.int32).max else torch.int64; VC = voxel.data.to(dev)[:, -3:].to(ty); col = voxel.voxel_colors.to(dev).float()
    key = lambda c: (c[..., 0] * R + c[..., 1]) * R + c[..., 2]; skey, order = key(VC).sort()

    def find(c):  # 그 칸이 몇째 칸인가, 정말 있나
        k = key(c); i = torch.searchsorted(skey, k).clamp(max=len(skey) - 1); return order[i], ((c >= 0) & (c < R)).all(-1) & (skey[i] == k)
    g = (P + 0.5) / (1.0 / R) - 0.5; b = torch.floor(g).to(ty); f = g - b.float(); acc = torch.zeros(len(P), col.shape[1], device=dev); ws = torch.zeros(len(P), 1, device=dev)
    for d in itertools.product((0, 1), repeat=3):
        i, ok = find(b + torch.tensor(d, dtype=ty, device=dev)); x, y, z = (f[:, k] if d[k] else 1.0 - f[:, k] for k in range(3)); w = torch.where(ok, x * y * z, 0.0)[:, None]; acc += col[i] * w; ws += w
    ok = ws[:, 0] > 1e-8; out = torch.where(ok[:, None], acc / ws.clamp_min(1e-8), 0.0); miss = torch.nonzero(~ok)[:, 0]
    for r in (1, 4):
        g = torch.arange(-r, r + 1, dtype=ty, device=dev); off = torch.cartesian_prod(g, g, g); left = [miss[:0]]
        for q in miss.split(max(1, (1 << 23) // len(off))):
            Q = P[q][:, None]; c = ((Q + 0.5) * R - 0.5).round().to(ty) + off; i, ok = find(c); d = torch.where(ok, (((c.float() + 0.5) / R - 0.5 - Q) ** 2).sum(2), 1e30)
            j = (d == d.min(1, keepdim=True)[0]).int().argmax(1, keepdim=True); ok = ok.any(1); out[q[ok]] = col[i.gather(1, j)[ok, 0]]; left.append(q[~ok])  # 거리가 같으면 앞의 칸
        miss = torch.cat(left)
    if len(miss) > G["_BRUTE_NEAREST_MAX"]:  # 하던 노드도 여기서는 다른 방법(cKDTree)을 씀: 그 순서로 새로 만들게 함
        raise RuntimeError(f"모양에서 먼 칸이 너무 많음 {len(miss)}")
    if len(miss):
        c = (VC.float() + 0.5) / R - 0.5; d = torch.full((len(miss),), 1e30, device=dev); j = torch.zeros(len(miss), dtype=torch.long, device=dev); n = max(1, (1 << 26) // len(miss))
        for s in range(0, len(c), n):
            e, i = (P[miss][:, None] - c[None, s:s + n]).pow(2).sum(-1).min(1); j = torch.where(e < d, i + s, j); d = torch.minimum(d, e)
        out[miss] = col[j]
    return out


def _work(mesh, p, at, bg, lo=None, hi=None):
    def node(k, **links):
        if NOW[0] is not p:  # 중단된 작업이면 그만둠 (다음 작업이 기다리지 않게)
            raise RuntimeError("그만둔 작업")
        return _node(p[k], **links)
    line = _line(_work) if bg else None; side = lambda f, *a: _go(SIDE, f, *a, _line(f)) if bg else f(*a, None)
    with _mode(line):
        lo, hi = (lo, hi) if lo else (node("remesh", mesh=mesh), node("remesh_hi", mesh=mesh)); low = node("unwrap", mesh=node("decimate", mesh=lo))
        if bg:  # 다른 줄이 곧바로 읽으므로 여기까지는 끝내 둠
            line.synchronize()
        jobs = [side(_spots, low, mesh, p["size"], at), side(_shape, low, p)]; _put(p["out"] + "_n.npy", _u8(node("normal", low_poly=low, high_poly=hi)[0])); [j.result() for j in jobs if j]


class DobjMeshStart:
    RETURN_TYPES = ("DOBJ_JOB", "LATENT"); FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "latent": ("LATENT",), "plan": ("STRING", {"default": ""})}}  # latent: 색 계산이 이 노드 다음에 돌게 그대로 넘김

    def run(self, mesh, latent, plan):
        p = NOW[0] = json.loads(plan); at = Future(); big = mm.get_total_memory(mm.get_torch_device()) > p.get("min_gb", 70) * 1e9  # 작은 GPU 는 겹치면 자리가 모자람: DobjColor 가 이어서 함
        two = [_node(p[k], mesh=mesh) for k in ("remesh", "remesh_hi")] if big else (); torch.cuda.current_stream().synchronize()
        return ((_go(EX, _work, mesh, p, at, True, *two) if big else None, at, mesh, p), latent)


class DobjColor:
    """BakeTextureFromVoxel 과 같은 색 · 금속 · 거칠기 그림을 파일로 내놓음. 칠할 자리가 나오는 대로 (요철을 기다리지 않고) 시작함. 뒤에서 하던 일들도 여기서 끝나기를 기다림"""
    RETURN_TYPES = (); OUTPUT_NODE = True; FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"job": ("DOBJ_JOB",), "voxel": ("VOXEL",)}, "optional": {f"pics{i}": ("DOBJ_JOB",) for i in range(4)}}

    @classmethod
    def IS_CHANGED(cls, **k):
        return float("nan")

    def run(self, job, voxel, **pics):
        job, at, mesh, p = job; n = p["size"]
        if job:
            wait((job, at), return_when=FIRST_COMPLETED); at.done() or job.result()
        else:
            _work(mesh, p, at, False)
        spot, P, fill = at.result(); X = _colors(P, voxel); of = torch.zeros(n * n, dtype=torch.long, device=P.device); of[spot] = torch.arange(len(spot), device=P.device); of = of[fill]
        one = lambda k, i, no: torch.full_like(X[:, 0], no) if k not in p["maps"] else X[:, i] if X.shape[1] >= 5 else torch.zeros_like(X[:, 0])
        for k, c in (("_b", X[:, :3]), ("_m", torch.stack([torch.ones_like(X[:, 0]), one("roughness", 4, 1.0), one("metallic", 3, 0.0)], 1))):
            _put(p["out"] + k + ".npy", _u8(c, of).reshape(n, n, 3))
        for j in (job, *pics.values()):
            j and j.result()
        return {"ui": {"text": [p["out"]]}}


class DobjPicsStart:
    """DobjPics(색 입히기에 쓸 2048 사진과 윤곽)를 뒤에서: 사진을 자르는 동안 본 줄은 뼈대를 만든다"""
    RETURN_TYPES = ("DOBJ_JOB",); OUTPUT_NODE = True; FUNCTION = "run"; CATEGORY = "dobj"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "mask": ("MASK",), "path": ("STRING", {"default": ""}), "crop": ("STRING", {"default": ""})}, "optional": {"fov": ("FLOAT", {"default": 0.0})}}

    @classmethod
    def IS_CHANGED(cls, **k):
        return float("nan")

    def run(self, image, mask, path, crop, fov=0.0):
        c = json.loads(crop)

        def job():
            with _mode(None):
                cut = lambda im, n: _node(["ImageCropToMask", dict(c, width=n, height=n)], images=im, masks=mask)
                nodes.NODE_CLASS_MAPPINGS["DobjPics"]().run(cut(image, 2048), cut(_node(["MaskToImage", {}], mask=mask), 1024), path, fov)
        return {"ui": {"text": [path]}, "result": (_go(SIDE, job),)}


if mm.get_total_memory(mm.get_torch_device()) > 70e9:  # GPU 메모리를 줄마다 미리 크게(GB) 빌려 두고 쪼개 씀: 만드는 동안 드라이버를 부르지 않게 (dobj_fix.py 의 5)
    for _l, _n in ((None, 20), (_line(_work), 4), (_line(_spots), 4), (_line(_shape), 1)):
        with torch.cuda.stream(_l):
            [torch.empty(k, dtype=torch.uint8, device=mm.get_torch_device()) for k in (_n << 30, *[1 << 20] * 64)]
NODE_CLASS_MAPPINGS = {"DobjMeshStart": DobjMeshStart, "DobjColor": DobjColor, "DobjPicsStart": DobjPicsStart}
