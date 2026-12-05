"""Inference-only append KV cache for MiniMoE; no context extension claims."""
import torch
from torch.nn import functional as F


def rotate(x, offset):
    d = x.size(-1)
    freq = 10000.0 ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angle = torch.arange(offset, offset + x.size(-2), device=x.device, dtype=torch.float32)[:, None] * freq
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    return torch.stack((a*cos-b*sin, a*sin+b*cos), dim=-1).flatten(-2)


@torch.inference_mode()
def forward_cached(model, ids, cache=None):
    """Return (logits, tuple of per-layer (K,V)); reuse only for same model/sequence."""
    if model.training:
        raise ValueError('call eval() before cached inference')
    if ids.ndim != 2 or not ids.size(0) or not ids.size(1):
        raise ValueError('expected nonempty [batch, sequence]')
    if cache is not None and (not isinstance(cache, tuple) or len(cache) != len(model.layers)):
        raise ValueError('invalid cache layer count')
    b, n = ids.shape
    x = model.emb(ids)
    offset = 0
    if cache is not None:
        for layer, pair in zip(model.layers, cache):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError('invalid cache pair')
            k, v = pair
            a = layer.attn
            if k.ndim != 4 or v.shape != k.shape or k.shape[:2] != (b, a.kv) or k.size(-1) != a.d or k.device != x.device or v.device != x.device or k.dtype != v.dtype:
                raise ValueError('invalid cache shape, device or dtype')
            if layer is model.layers[0]:
                offset = k.size(-2)
            elif offset != k.size(-2):
                raise ValueError('inconsistent cache lengths')
    if offset + n > model.context:
        raise ValueError('context limit exceeded')
    updated = []
    mask = torch.arange(offset+n, device=x.device)[None, :] <= torch.arange(offset, offset+n, device=x.device)[:, None]
    for i, layer in enumerate(model.layers):
        a = layer.attn
        h = layer.n1(x)
        q = rotate(a.q(h).view(b,n,a.h,a.d).transpose(1,2), offset)
        k = rotate(a.k(h).view(b,n,a.kv,a.d).transpose(1,2), offset)
        v = a.v(h).view(b,n,a.kv,a.d).transpose(1,2)
        if cache is not None:
            old_k, old_v = cache[i]
            if old_k.dtype != k.dtype or old_v.dtype != v.dtype:
                raise ValueError('cache dtype mismatch')
            k = torch.cat((old_k,k), dim=-2)
            v = torch.cat((old_v,v), dim=-2)
        updated.append((k,v))
        z = F.scaled_dot_product_attention(q, k.repeat_interleave(a.h//a.kv,dim=1), v.repeat_interleave(a.h//a.kv,dim=1), attn_mask=mask)
        x = x + a.o(z.transpose(1,2).reshape(b,n,-1))
        z, _, _ = layer.moe(layer.n2(x))
        x = x + z
    return model.head(model.norm(x)), tuple(updated)


def cache_bytes(cache):
    return sum(t.numel()*t.element_size() for pair in cache for t in pair)
