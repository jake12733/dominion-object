# Dominion Object: 3D 모델의 한 걸음을 가볍게 (2026-12-31)
# 뼈대 · 대강의 모양 단계는 GPU 가 할 일(40~70ms)보다 파이썬이 층마다 하는 준비(110ms)가 길어 GPU 가 놀았고, 큰 단계들도 걸음마다 똑같은 것을 다시 셈했다.
# 같은 계산(같은 커널 · 같은 값 · 같은 순서)을 준비 없이 바로 부르고, 걸음마다 같은 것(사진 쪽 열쇠와 값, 자리마다 비춘 사진 특징)은 첫 걸음에 한 번만 셈한다. 결과는 한 비트도 다르지 않다.
# 모르는 꼴(작은 GPU, LoRA, 다른 양자화 ...)이면 하던 길로 가고, 이 파일을 못 읽어도 하던 대로 돈다.
# 주의(attention) 계산은 H100 이면 FlashAttention-3(BSD-3, PyTorch 가 나눠 주는 flash-attn-3 3.0.1 의 _C.abi3.so)로: 어림이 아닌 같은 셈이고, 곧이곧대로 셈한 값과의 차이가 하던 FlashAttention-2 와 같으며(1.7e-3) 큰 단계가 22% 빠름
import math, os
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel
import comfy.ldm.lumina.model as Z, comfy.ldm.modules.attention as A, comfy.ldm.trellis2.model as M, comfy.model_management as mm, comfy.ops, comfy.samplers
from comfy_kitchen.registry import registry

KEEP = {}  # (모델, 사진 조건들, 묶음 크기) -> 걸음마다 같은 것. 한 단계(KSampler)가 끝나면 비움
I8, ROPE = (registry.get_implementation(n) for n in ("int8_linear", "apply_rope"))
_norm = lambda m, x: F.rms_norm(x, x.shape[-1:]) * m.gamma
_inner = lambda b: getattr(b.cross_attn, "cross_attn_block", b.cross_attn)
FA3, _so = None, os.environ.get("DOBJ_DIR", "/runpod-volume/dobj") + "/bin/fa3.so"
try:
    if os.path.exists(_so) and torch.cuda.get_device_capability(mm.get_torch_device())[0] == 9:
        torch.ops.load_library(_so); FA3 = torch.ops.flash_attn_3.fwd
except Exception as e:
    print("dobj_step fa3", type(e).__name__, str(e)[:200], flush=True)


def _see(q, k, v):
    """(묶음, 자리, 머리, 폭) 끼리의 주의 계산"""
    if FA3:
        return FA3(q.contiguous(), k.contiguous(), v.contiguous(), softmax_scale=1 / math.sqrt(q.shape[-1]), num_splits=1)[0]
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def _draw(q, k, v, heads, mask=None, **kw):
    """그림 모델(Z-Image)의 주의 계산도 같은 것으로"""
    p, o = kw.get("preferred_attention"), kw.get("transformer_options") or {}
    if FA3 and mask is None and kw.get("skip_reshape") and q.peek().dtype == torch.bfloat16 and not (p and p.function or o.get("torus") or "optimized_attention_override" in o):
        return _see(*(x.take().transpose(1, 2) for x in (q, k, v))).flatten(2)
    return _draw.old(q, k, v, heads, mask, **kw)


def _lin(m, x):
    w = m.weight; p = w._params
    return I8(x, w._qdata, p.scale, m.bias, x.dtype, p.convrot, p.convrot_groupsize)


def _plain(m, dev):
    """바로 불러도 되는 층인가: 이 모델 파일에 든 그대로의 int8"""
    w, p = m.weight, getattr(m.weight, "_params", None)
    return getattr(m, "quant_format", "") == "int8_tensorwise" and p is not None and not (p.tiled or p.transposed or m._full_precision_mm or m.weight_function or m.bias_function or hasattr(m, "pre_quant_scale")) \
        and w._qdata.device == p.scale.device == m.bias.device == dev and w._qdata.is_contiguous() and m.bias.dtype == torch.bfloat16


def _keep(net, n, x, cond, opt):
    """걸음마다 같은 것: 회전표, 층마다 (사진 열쇠, 사진 값, 비춘 사진 특징). 모르는 꼴이면 None"""
    key = id(net), tuple(opt.get("uuids") or ()), n
    if key not in KEEP:
        KEEP[key] = None; ctx, proj = M._split_proj_context(cond); dev = net.input_layer.weight.device; s = net.blocks[0].self_attn
        if key[1] and dev.type == "cuda" and mm.get_total_memory(dev) > float(os.environ.get("DOBJ_STEP_GB", 70)) * 1e9 and net.share_mod and net.qk_rms_norm and net.qk_rms_norm_cross and M.optimized_attention is A.attention_pytorch \
                and not (opt.get("torus") or "optimized_attention_override" in opt) and torch.is_tensor(ctx) and ctx.ndim == 3 and len(ctx) == n and ctx.dtype == torch.bfloat16 and (proj is None or torch.is_tensor(proj)) \
                and all(_plain(m, dev) for b in net.blocks for m in (b.self_attn.to_qkv, b.self_attn.to_out, _inner(b).to_q, _inner(b).to_out, b.mlp.mlp[0], b.mlp.mlp[2])) and all(a.comfy_attention.function is None for b in net.blocks for a in (b.self_attn, _inner(b))):
            if x is None:
                f = net.rope_phases
            else:
                c = x.coords; L = len(c) // n
                if len(c) % n or not torch.equal(c, torch.cat([torch.arange(n, device=dev, dtype=c.dtype).repeat_interleave(L)[:, None], c[:L, 1:].repeat(n, 1)], 1)):  # 묶음마다 자리가 같을 때만 (물건 하나)
                    return None
                f = s.rope._get_freqs_cis(c[:L, 1:].float())
            kv = []
            for b in net.blocks:
                i = _inner(b); k, v = i.to_kv(ctx).reshape(n, ctx.shape[1], 2, net.num_heads, -1).unbind(2)
                kv.append((_norm(i.k_rms_norm, k), v, None if proj is None else b.cross_attn.proj_linear(proj).to(ctx.dtype).reshape(n, -1, net.model_channels)))
            KEEP[key] = f[None, :, None], kv
    return KEEP[key]


def _blocks(net, h, t, keep):
    n, C, H = len(t), h.shape[-1], net.num_heads; mod = net.adaLN_modulation(net.t_embedder(t, out_dtype=t.dtype)); x = h.reshape(n, -1, C)
    heads = lambda y, *k: y.view(n, -1, *k, H, C // H); see = lambda q, k, v: _see(q, k, v).reshape(n, -1, C)
    with sdpa_kernel(comfy.ops.SDPA_BACKEND_PRIORITY, set_priority=True):
        for b, (pk, pv, seen) in zip(net.blocks, keep[1]):
            s, i = b.self_attn, _inner(b); at1, by1, on1, at2, by2, on2 = (b.modulation + mod)[:, None].chunk(6, -1)
            q, k, v = heads(_lin(s.to_qkv, torch.addcmul(at1, F.layer_norm(x, (C,), None, None, 1e-6), 1 + by1)), 3).unbind(2)
            q, k = ROPE(_norm(s.q_rms_norm, q), _norm(s.k_rms_norm, k), keep[0])
            x = torch.addcmul(x, _lin(s.to_out, see(q, k, v)), on1)
            y = _lin(i.to_out, see(_norm(i.q_rms_norm, heads(_lin(i.to_q, F.layer_norm(x, (C,), b.norm2.weight, b.norm2.bias, 1e-6)))), pk, pv))
            x = x + (y if seen is None else y + seen)
            x = torch.addcmul(x, _lin(b.mlp.mlp[2], F.gelu(_lin(b.mlp.mlp[0], torch.addcmul(at2, F.layer_norm(x, (C,), None, None, 1e-6), 1 + by2)), approximate="tanh")), on2)
    return x.reshape(h.shape)


def _slat(self, x, t, cond, concat_cond=None, transformer_options=None, **kw):
    k = _keep(self, len(t), x, cond, transformer_options or {}) if concat_cond is None else None
    if not k:
        return _slat.old(self, x, t, cond, concat_cond=concat_cond, transformer_options=transformer_options, **kw)
    h = _blocks(self, self.input_layer(x).feats, t, k); return self.out_layer(x.replace(F.layer_norm(h, h.shape[-1:])))


def _bone(self, x, t, cond, transformer_options=None):
    k = _keep(self, len(t), None, cond, transformer_options or {})
    if not k:
        return _bone.old(self, x, t, cond, transformer_options=transformer_options)
    h = _blocks(self, self.input_layer(x.view(len(x), self.in_channels, -1).permute(0, 2, 1).contiguous()), t, k)
    return self.out_layer(F.layer_norm(h, h.shape[-1:])).permute(0, 2, 1).view(len(x), -1, *[self.resolution] * 3).contiguous()


def _run(self, *a, **k):
    try:
        return _run.old(self, *a, **k)
    finally:
        KEEP.clear()


_slat.old, _bone.old, _run.old = M.SLatFlowModel.forward, M.SparseStructureFlowModel.forward, comfy.samplers.KSampler.sample
M.SLatFlowModel.forward, M.SparseStructureFlowModel.forward, comfy.samplers.KSampler.sample = _slat, _bone, _run
_draw.old, Z.optimized_attention_masked = Z.optimized_attention_masked, _draw
NODE_CLASS_MAPPINGS = {}
