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


NODE_CLASS_MAPPINGS = {"DobjFov": DobjFov, "DobjPixalCond": DobjPixalCond}
