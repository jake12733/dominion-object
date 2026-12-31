# Dominion Object: ComfyUI 를 빨리 켬 (2026-12-31). cd /comfyui && python boot.py <main.py 에 줄 것들>
# 하는 일은 `python main.py` 와 같다. 다만 (1) 우리가 안 쓰는 부분은 읽지 않고, 드물게 쓰는 것은 쓸 때 읽고
# (2) 80GB 급 GPU(H100)에서는 GPU 가 준비되자마자 3D 모델(하나 5GB)을 8갈래로 읽어 올리고(ComfyUI 는 첫 작업이 와서야 한 줄로, 초당 1.2GB), 다 켜지면 불러오기 노드들을 먼저 쓸 것부터 뒤에서 돌려
#     첫 작업이 앞의 것으로 일하는 동안 뒤의 것을 준비한다. 값은 파일 그대로. 켜지는 동안에 돌리면 파이썬을 서로 붙잡아 켜기가 7초 -> 12초로 늘었음. 이 파일이 실패하면 start.sh 가 main.py 를 그대로 켠다.
import asyncio, importlib.abc, importlib.util, json, os, runpy, struct, sys, types
from concurrent.futures import ThreadPoolExecutor

OFF = ("alembic", "sqlalchemy", "comfyui_workflow_templates")  # 파일 목록 창고, 화면용 보기(파일 수천 개를 하나씩 확인하느라 1초): 서버에서는 안 씀
LATER = {"scipy.stats", "scipy.signal", "scipy.integrate", "kornia"}
KEEP = {f"nodes_{n}.py" for n in "bg_removal camera custom_sampler depth_anything_3 images latent logic mask mesh_postprocess model_advanced post_processing preview_any primitive replacements save_3d sd3 slg textgen trellis2".split()}  # workflows.json · handler.py 의 순서표가 쓰는 노드 파일
BIG = ("pixal3d_int8_convrot.safetensors", "trellis_2_int8_convrot.safetensors")
EARLY = [("LoadBackgroundRemovalModel", dict(bg_removal_name="birefnet.safetensors")), ("LoadDA3Model", dict(model_name="depth_anything_3_small.safetensors", weight_dtype="fp32")), ("CLIPVisionLoader", dict(clip_name="dino_v3_L_naf_fp32.safetensors")),
         ("UNETLoader", dict(unet_name=BIG[0], weight_dtype="default")), ("VAELoader", dict(vae_name="trellis_2_shape_vae_bf16.safetensors")), ("UNETLoader", dict(unet_name=BIG[1], weight_dtype="default")),
         ("VAELoader", dict(vae_name="trellis_2_texture_vae_bf16.safetensors"))]  # 먼저 쓸 것부터. 순서표와 값이 같아야 건네짐
PRE = {}  # {파일: 올리는 중인 일}
EX, LOAD = ThreadPoolExecutor(1, "dobj-early"), ThreadPoolExecutor(1, "dobj-load")  # LOAD: 한 파일씩, 먼저 쓸 것부터


def fetch(path, hands=8, step=16 << 20):
    """safetensors 를 여러 갈래로 읽어 GPU 에 올림. 설정 글(comfy_quant)만 CPU 에 둠: ComfyUI 가 글로 읽음. 눈금(weight_scale)까지 꼭 함께 올려야 함: 무게가 이미 GPU 에 있으면 ComfyUI 가 눈금을 옮기지 않아, 층마다 CPU 에서 가져오느라 3배 느려졌음"""
    import torch, comfy.model_management as mm, comfy.utils
    dev = mm.get_torch_device(); size = os.path.getsize(path)
    with open(path, "rb") as f:
        base = 8 + struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(base - 8)); meta = head.pop("__metadata__", None)
        # 작은 것은 따로 모아 한 번에: GPU 계산은 16바이트 줄에 맞은 값만 빠른 길로 셈하는데 파일에서는 안 맞음. 하나씩 옮기면 2천 번 오가느라 1.6초
        small, at = {}, 0
        for k, v in head.items():
            a, b = v["data_offsets"]
            if b - a < 1 << 20 or a % 16:
                small[k] = at; at += -(-(b - a) // 64) * 64
        few = torch.empty(at, dtype=torch.uint8); view = memoryview(few.numpy())
        for k, p in small.items():
            a, b = head[k]["data_offsets"]; f.seek(base + a); assert f.readinto(view[p:p + b - a]) == b - a, "파일이 짧음 " + path
    big = torch.empty(size - base, dtype=torch.uint8, device=dev)

    def hand(k):
        line = torch.cuda.Stream(dev); pin = [torch.empty(step, dtype=torch.uint8, pin_memory=True) for _ in range(2)]; busy = [None, None]
        with open(path, "rb", buffering=0) as f, torch.cuda.stream(line):
            for i, at in enumerate(range(k * step, len(big), hands * step)):
                p, b = pin[i % 2], busy[i % 2]
                if b:
                    b.synchronize()
                v = memoryview(p.numpy())[:min(step, len(big) - at)]; n = 0; f.seek(base + at)
                while n < len(v):
                    r = f.readinto(v[n:]); n += r
                    if not r:
                        raise OSError("파일이 짧음 " + path)
                big[at:at + n].copy_(p[:n], non_blocking=True); busy[i % 2] = line.record_event()
            line.synchronize()
    with ThreadPoolExecutor(hands) as ex:
        list(ex.map(hand, range(hands)))
    few2 = few.to(dev); sd = {}
    for k, v in head.items():
        a, b = v["data_offsets"]; x = (few if k.endswith("comfy_quant") else few2)[small[k]:small[k] + b - a] if k in small else big[a:b]
        sd[k] = x.view(comfy.utils._TYPES[v["dtype"]]).reshape(v["shape"])
    return sd, meta


def load(ckpt, safe_load=False, device=None, return_metadata=False):
    p = os.path.realpath(ckpt); job = PRE.pop(p, None)
    if job or p.endswith(".safetensors") and os.path.getsize(p) > 2e9:  # 미리 올리지 않은 큰 것(글 모델 8GB, 그림 모델 12GB)도 부를 때 여러 갈래로: 한 줄로 읽으면 첫 그림이 14초 늦음
        try:
            import comfy.storage
            sd, meta = (job or LOAD.submit(fetch, p)).result(); comfy.storage.annotate_state_dict(sd, ckpt); return (sd, meta) if return_metadata else sd
        except Exception as e:
            print("dobj_boot", type(e).__name__, str(e)[:200], flush=True)
    return load.old(ckpt, safe_load=safe_load, device=device, return_metadata=return_metadata)


def early():
    """EARLY 의 불러오기 노드들을 뒤에서 미리 돌려 두고, 작업이 같은 값으로 처음 부를 때 건넴 (한 번만). 다른 값이거나 실패하면 노드가 하던 대로 읽음.
    기다리는 노드(async)로 바꾸므로 ComfyUI 가 걸어 두고 다른 노드를 먼저 돌린다. 기다리다 작업이 중단되면 남겨 두었다가 다음 작업에 건넴"""
    import torch, nodes
    box = []

    def fix(kind):
        c = nodes.NODE_CLASS_MAPPINGS[kind]; v3 = hasattr(c, "define_schema"); name = "execute" if v3 else c.FUNCTION; old = getattr(c, name)

        def run(v):
            with torch.inference_mode():  # ComfyUI 실행기와 같게
                return old(**v) if v3 else old(c(), **v)

        async def hand(self, *a, **k):
            for x in [x for x in box if not a and x[:2] == (kind, k)]:
                try:
                    return await asyncio.shield(asyncio.wrap_future(x[2]))
                except Exception as e:
                    print("dobj_boot", kind, type(e).__name__, str(e)[:200], flush=True)
                finally:
                    if x[2].done() and x in box:
                        box.remove(x)
            return old(*a, **k) if v3 else old(self, *a, **k)
        setattr(c, name, classmethod(hand) if v3 else hand); return run
    run = {k: fix(k) for k in dict(EARLY)}; box += [(k, v, EX.submit(run[k], v)) for k, v in EARLY]


def on_gpu(mm):
    """GPU 가 준비됨: 큰 모델부터 올리기 시작"""
    import comfy.utils, folder_paths
    if mm.get_torch_device().type == "cuda" and mm.get_total_memory(mm.get_torch_device()) > 70e9:
        mm.text_encoder_initial_device = lambda *a: mm.get_torch_device()  # 글 모델도 GPU 에 바로 만듦: 컴퓨터 메모리에 만들었다 옮기지 않게
    if mm.get_torch_device().type == "cuda" and mm.get_total_memory(mm.get_torch_device()) > 70e9 and mm.vram_state == mm.VRAMState.HIGH_VRAM:
        load.old, comfy.utils.load_torch_file = comfy.utils.load_torch_file, load
        for n in BIG:
            p = folder_paths.get_full_path("diffusion_models", n)
            if p:
                PRE[os.path.realpath(p)] = LOAD.submit(fetch, p)


def on_nodes(m):
    """노드 틀이 준비됨: 안 쓰는 노드 파일은 건너뛰고, 다 켜지면 불러오기 노드들을 뒤에서 돌림"""
    one, all_ = m.load_custom_node, m.init_extra_nodes

    async def some(path, *a, **k):
        return k.get("module_parent") == "comfy_extras" and os.path.basename(path) not in KEEP or await one(path, *a, **k)

    async def init(*a, **k):
        r = await all_(*a, **k)
        try:
            PRE and early()
        except Exception as e:
            print("dobj_boot early", type(e).__name__, str(e)[:200], flush=True)
        EX.submit(sys.setswitchinterval, 5e-3); return r
    m.load_custom_node, m.init_extra_nodes = some, init


class After(importlib.abc.MetaPathFinder):
    """이름의 파이썬 모듈이 다 읽힌 바로 뒤에 할 일을 끼움. LATER 는 처음 쓸 때 읽게"""
    todo = {"comfy.model_management": on_gpu, "nodes": on_nodes}

    def find_spec(self, name, path=None, target=None):
        f = self.todo.pop(name, None); lazy = name in LATER; LATER.discard(name); s = importlib.util.find_spec(name) if f or lazy else None
        if s and lazy:
            s.loader = importlib.util.LazyLoader(s.loader)
        elif s:
            old = s.loader.exec_module

            def exec_module(m):
                old(m)
                try:
                    f(m)
                except Exception as e:
                    print("dobj_boot", name, type(e).__name__, str(e)[:200], flush=True)
            s.loader.exec_module = exec_module
        return s


if __name__ == "__main__":
    sys.setswitchinterval(5e-4)  # 켜지는 동안: 파이썬을 놓았다 다시 잡을 때 5밀리초씩 기다리지 않게
    sys.modules.update(dict.fromkeys(OFF)); sys.modules["app.assets.services.media_metadata"] = types.SimpleNamespace(extract_media_metadata=lambda *a, **k: None)  # 결과 파일마다 크기 정보를 붙이는 일: 안 씀
    sys.meta_path.insert(0, After()); sys.path[0] = os.getcwd(); sys.argv[0] = os.path.join(os.getcwd(), "main.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
