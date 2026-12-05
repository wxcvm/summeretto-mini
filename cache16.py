"""Experimental mixed-precision KV storage. Full materialization for attention."""
from dataclasses import dataclass
import torch
from cache14 import forward_cached
from cache15 import quantize, dequantize

MODES = ('int8', 'fp16', 'fp32')

@dataclass(frozen=True)
class MixedCache:
    modes: tuple
    layers: tuple


def pack(x, mode):
    if mode == 'int8':
        return quantize(x)
    return (x.to(torch.float16 if mode == 'fp16' else torch.float32),)


def unpack(part, dtype):
    return dequantize(part, dtype) if len(part) == 2 else part[0].to(dtype)


@torch.inference_mode()
def forward_mixed(model, ids, cache=None, modes=('int8', 'fp16')):
    modes = tuple(modes)
    if len(modes) != 2 or any(m not in MODES for m in modes):
        raise ValueError('expected two valid storage modes')
    if cache is not None and (not isinstance(cache, MixedCache) or cache.modes != modes):
        raise ValueError('cache modes must match')
    old = None if cache is None else tuple(tuple(unpack(p, model.emb.weight.dtype) for p in l) for l in cache.layers)
    offset = 0 if old is None else old[0][0].size(-2)
    logits, updated = forward_cached(model, ids, old)
    result = []
    for i, layer in enumerate(updated):
        parts = []
        for j, x in enumerate(layer):
            p = pack(x[..., offset:, :], modes[j])
            if cache is not None:
                p = tuple(torch.cat((a,b), dim=-2) for a,b in zip(cache.layers[i][j],p))
            parts.append(p)
        result.append(tuple(parts))
    return logits, MixedCache(modes, tuple(result))


def storage_bytes(cache):
    return sum(x.numel()*x.element_size() for layer in cache.layers for part in layer for x in part)
