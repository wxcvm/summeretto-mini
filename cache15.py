"""Reference INT8 KV storage; full dequantization, not a fused attention kernel."""
import torch
from cache14 import forward_cached


def quantize(x):
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError('expected finite floating-point KV tensor')
    scale = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127
    return (x.float().div(scale).round().clamp(-127,127).to(torch.int8), scale)


def dequantize(pair, dtype):
    q, s = pair
    return (q.float()*s).to(dtype)


@torch.inference_mode()
def forward_int8(model, ids, cache=None):
    dtype = model.emb.weight.dtype
    if cache is None:
        old = None
        offset = 0
    else:
        old = tuple(tuple(dequantize(x,dtype) for x in layer) for layer in cache)
        offset = old[0][0].size(-2)
    logits, updated = forward_cached(model, ids, old)
    result = []
    for i, layer in enumerate(updated):
        parts = []
        for j, x in enumerate(layer):
            q, s = quantize(x[...,offset:,:])
            if cache is not None:
                a,b = cache[i][j]
                q,s = torch.cat((a,q),-2),torch.cat((b,s),-2)
            parts.append((q,s))
        result.append(tuple(parts))
    return logits, tuple(result)


def storage_bytes(cache):
    return sum(x.numel()*x.element_size() for layer in cache for pair in layer for x in pair)
